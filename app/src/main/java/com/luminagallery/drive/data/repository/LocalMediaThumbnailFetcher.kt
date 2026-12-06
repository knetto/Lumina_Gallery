package com.luminagallery.drive.data.repository

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.media.ThumbnailUtils
import android.net.Uri
import android.os.Build
import android.os.CancellationSignal
import android.os.OperationCanceledException
import android.util.Size
import androidx.compose.runtime.Immutable
import androidx.exifinterface.media.ExifInterface
import coil3.ImageLoader
import coil3.asImage
import coil3.decode.DataSource
import coil3.decode.ImageSource
import coil3.fetch.FetchResult
import coil3.fetch.Fetcher
import coil3.fetch.ImageFetchResult
import coil3.fetch.SourceFetchResult
import coil3.key.Keyer
import coil3.request.Options
import coil3.size.Dimension
import coil3.size.Scale
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import okio.buffer
import okio.source
import java.io.File
import java.io.IOException
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Marker model for local on-device MediaStore thumbnails (grids, album covers, filmstrip).
 * Full-screen viewer requests intentionally pass raw URI strings so they always decode full-res.
 */
@Immutable
data class LocalThumbnailRequest(
    val contentUri: String,
    val isVideo: Boolean = false,
    val retryAttempt: Int = 0,
    val isTrashed: Boolean = false,
    val expectedWidth: Int = 0,
    val expectedHeight: Int = 0
)

class LocalMediaThumbnailKeyer : Keyer<LocalThumbnailRequest> {
    override fun key(data: LocalThumbnailRequest, options: Options): String =
        if (data.retryAttempt == 0) {
            "local_thumb:${data.contentUri}:${options.size}"
        } else {
            "local_thumb:${data.contentUri}:${options.size}:r${data.retryAttempt}"
        }
}

/**
 * Concurrency-bounded, multi-stage Coil 3 Fetcher for local device thumbnails.
 *
 * Eliminates permanently gray tiles during fast 120Hz scrolling:
 *  1. Bounds concurrent MediaStore/ImageDecoder IPC calls via a shared `Semaphore(6)` and checks
 *     `coroutineContext.ensureActive()` before & after acquiring so off-screen scrolled tiles
 *     abort in <0.1 ms without flooding Android/HyperOS `MediaProvider`.
 *  2. Never swallows coroutine cancellation into heavy fallback streams.
 *  3. Falls back cleanly across `ContentResolver.loadThumbnail()` -> scaled `ImageDecoder` ->
 *     two-pass `BitmapFactory` (+ EXIF orientation) / `MediaMetadataRetriever` -> `SourceFetchResult`
 *     (for proprietary RAW files via `RawImageDecoder`). On retry attempts (`retryAttempt > 0`),
 *     bypasses a failed OS thumbnail cache and decodes directly from the file stream.
 */
class LocalMediaThumbnailFetcher(
    private val context: Context,
    private val data: LocalThumbnailRequest,
    private val options: Options,
    private val imageLoader: ImageLoader
) : Fetcher {

    override suspend fun fetch(): FetchResult {
        coroutineContext.ensureActive()
        val uri = Uri.parse(data.contentUri)
        val targetSize = resolveTargetSize(options)
        val persistentDiskKey = if (data.isVideo) {
            "local_vid_thumb_v3:${data.contentUri}"
        } else {
            "local_img_thumb_v3:${data.contentUri}"
        }

        // Step 0: Instant <1ms Coil DiskCache fast path for grid/card thumbnails (<= 512px) already
        // persisted on disk — avoids MediaProvider IPC stalls completely while allowing larger
        // hero / slideshow requests (720–1080px) to decode crisp full-resolution frames.
        val isGridThumbTier = max(targetSize.width, targetSize.height) <= 512
        if (data.retryAttempt == 0 && isGridThumbTier && options.diskCachePolicy.readEnabled) {
            readValidThumbDiskSnapshot(persistentDiskKey)?.let { return it }
        }

        // Direct file:// thumbnails (hidden locked .folders bypassed by MediaStore)
        if (uri.scheme == "file") {
            val file = uri.path?.let { File(it) }
                ?: throw IOException("Invalid file URI: ${data.contentUri}")
            if (!file.exists()) {
                throw IOException("Local file no longer exists: ${file.name}")
            }

            val skipOs = data.retryAttempt > 0 || (!data.isVideo && !isGridThumbTier)
            val (decoded, wasCorrected) = decodeLocalFileThumbnail(file, targetSize, skipOsCache = skipOs)
            if (decoded.isValidThumbnail()) {
                if (isGridThumbTier && (data.isVideo || data.isTrashed || wasCorrected) && options.diskCachePolicy.writeEnabled) {
                    persistThumbToDisk(decoded!!, persistentDiskKey)
                }
                return ImageFetchResult(
                    image = decoded!!.asImage(),
                    isSampled = true,
                    dataSource = DataSource.DISK
                )
            }

            coroutineContext.ensureActive()
            val stream = runCatching { file.inputStream() }.getOrNull()
                ?: throw IOException("Unable to open stream for ${file.name}")
            return SourceFetchResult(
                source = ImageSource(
                    source = stream.source().buffer(),
                    fileSystem = options.fileSystem
                ),
                mimeType = null,
                dataSource = DataSource.DISK
            )
        }

        // Standard content:// MediaStore thumbnails
        val skipOs = data.retryAttempt > 0 || data.isTrashed || (!data.isVideo && !isGridThumbTier)
        val (decodedBitmap, usedFallbackDecode) = decodeContentUriThumbnail(
            uri = uri,
            targetSize = targetSize,
            skipOsCache = skipOs
        )
        if (decodedBitmap.isValidThumbnail()) {
            // Persist videos, trashed items, and slow-path fallback decodes (HEIC/RAW/OS cache miss)
            // to Coil DiskCache so reopening Trash, Favorites, Videos, or Albums paints in <1ms!
            if (isGridThumbTier && (data.isVideo || data.isTrashed || usedFallbackDecode) && options.diskCachePolicy.writeEnabled) {
                persistThumbToDisk(decodedBitmap!!, persistentDiskKey)
            }
            return ImageFetchResult(
                image = decodedBitmap!!.asImage(),
                isSampled = true,
                dataSource = DataSource.DISK
            )
        }

        coroutineContext.ensureActive()

        // Final stream fallback (lets RawImageDecoder handle CR3/ARW/NEF/RAF or VideoFrameDecoder handle edge codecs)
        val inputStream = runCatching { context.contentResolver.openInputStream(uri) }.getOrNull()
            ?: throw IOException("Unable to open local thumbnail stream for ${data.contentUri}")
        val mimeType = runCatching { context.contentResolver.getType(uri) }.getOrNull()
        return SourceFetchResult(
            source = ImageSource(
                source = inputStream.source().buffer(),
                fileSystem = options.fileSystem
            ),
            mimeType = mimeType,
            dataSource = DataSource.DISK
        )
    }

    private fun readValidThumbDiskSnapshot(diskKey: String): SourceFetchResult? {
        val snapshot = runCatching { imageLoader.diskCache?.openSnapshot(diskKey) }.getOrNull()
            ?: return null
        val sizeBytes = runCatching {
            options.fileSystem.metadataOrNull(snapshot.data)?.size ?: 0L
        }.getOrDefault(0L)
        if (sizeBytes < MIN_VALID_THUMB_BYTES) {
            runCatching { snapshot.close() }
            return null
        }
        return SourceFetchResult(
            source = ImageSource(
                file = snapshot.data,
                fileSystem = options.fileSystem,
                diskCacheKey = diskKey,
                closeable = snapshot
            ),
            mimeType = null,
            dataSource = DataSource.DISK
        )
    }

    private fun persistThumbToDisk(bitmap: Bitmap, diskKey: String) {
        val diskCache = imageLoader.diskCache ?: return
        val editor = runCatching { diskCache.openEditor(diskKey) }.getOrNull() ?: return
        var committed = false
        try {
            options.fileSystem.write(editor.data) {
                val baos = java.io.ByteArrayOutputStream(16_384)
                val keepAlpha = bitmap.hasAlpha() && bitmap.config != Bitmap.Config.RGB_565
                if (keepAlpha) {
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, baos)
                } else {
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 85, baos)
                }
                val bytes = baos.toByteArray()
                if (bytes.size >= MIN_VALID_THUMB_BYTES) {
                    write(bytes)
                    committed = true
                }
            }
            if (committed) {
                editor.commit()
            } else {
                editor.abort()
            }
        } catch (_: Throwable) {
            runCatching { editor.abort() }
        }
    }

    private suspend fun decodeLocalFileThumbnail(
        file: File,
        targetSize: Size,
        skipOsCache: Boolean
    ): Pair<Bitmap?, Boolean> {
        if (!skipOsCache && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val osBmp = decodeSemaphore.withPermit {
                coroutineContext.ensureActive()
                val signal = CancellationSignal()
                val handle = coroutineContext[Job]?.invokeOnCompletion { cause ->
                    if (cause != null) signal.cancel()
                }
                try {
                    val bmp = if (data.isVideo) {
                        ThumbnailUtils.createVideoThumbnail(file, targetSize, signal)
                    } else {
                        ThumbnailUtils.createImageThumbnail(file, targetSize, signal)
                    }
                    if (bmp.isValidThumbnail()) bmp else null
                } catch (ce: CancellationException) {
                    throw ce
                } catch (canceled: OperationCanceledException) {
                    throw CancellationException("File thumbnail canceled", canceled)
                } catch (_: Throwable) {
                    coroutineContext.ensureActive()
                    null
                } finally {
                    handle?.dispose()
                }
            }
            if (osBmp.isValidThumbnail()) {
                val rawBmp = osBmp!!
                val hasBlackBars = ThumbnailLetterboxTrimmer.detectBlackBars(rawBmp) != null
                val aspectMismatch = !data.isVideo && hasAspectRatioMismatch(
                    thumbW = rawBmp.width,
                    thumbH = rawBmp.height,
                    expectedW = data.expectedWidth,
                    expectedH = data.expectedHeight
                )
                if (!hasBlackBars && !aspectMismatch) {
                    return rawBmp to false
                }
                if (data.isVideo) {
                    val trimmed = ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(rawBmp)
                    return trimmed to (trimmed !== rawBmp)
                }
                // OS photo thumbnail came from a letterboxed EXIF preview or aspect-padded cache:
                // prefer decoding the real source image cleanly below.
                val cleanDirect = decodeSemaphore.withPermit {
                    coroutineContext.ensureActive()
                    decodeImageFromFile(file, targetSize)
                }
                if (cleanDirect.isValidThumbnail()) {
                    rawBmp.recycle()
                    return ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(cleanDirect!!) to true
                }
                return ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(rawBmp) to true
            }
        }

        coroutineContext.ensureActive()
        val fallback = if (data.isVideo) {
            videoFallbackSemaphore.withPermit {
                coroutineContext.ensureActive()
                decodeVideoFrameFromFile(file, targetSize)
            }
        } else {
            decodeSemaphore.withPermit {
                coroutineContext.ensureActive()
                decodeImageFromFile(file, targetSize)
            }
        }
        return fallback?.let { ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(it) } to true
    }

    private suspend fun decodeContentUriThumbnail(
        uri: Uri,
        targetSize: Size,
        skipOsCache: Boolean
    ): Pair<Bitmap?, Boolean> {
        val isGenericFileUri = data.contentUri.contains("/file/", ignoreCase = true)

        // Stage 1: Hardware-cached Android 10+ MediaStore thumbnail store (~1-4 ms).
        // Skipped for trashed URIs where OEM MediaProviders often stall or fail loadThumbnail!
        if (!skipOsCache && !isGenericFileUri && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val osBmp = decodeSemaphore.withPermit {
                coroutineContext.ensureActive()
                val signal = CancellationSignal()
                val handle = coroutineContext[Job]?.invokeOnCompletion { cause ->
                    if (cause != null) signal.cancel()
                }
                try {
                    val bitmap = context.contentResolver.loadThumbnail(uri, targetSize, signal)
                    if (bitmap.isValidThumbnail()) bitmap else null
                } catch (ce: CancellationException) {
                    throw ce
                } catch (canceled: OperationCanceledException) {
                    throw CancellationException("Thumbnail load canceled", canceled)
                } catch (_: Throwable) {
                    coroutineContext.ensureActive()
                    null
                } finally {
                    handle?.dispose()
                }
            }
            if (osBmp.isValidThumbnail()) {
                val rawBmp = osBmp!!
                val hasBlackBars = ThumbnailLetterboxTrimmer.detectBlackBars(rawBmp) != null
                val aspectMismatch = !data.isVideo && hasAspectRatioMismatch(
                    thumbW = rawBmp.width,
                    thumbH = rawBmp.height,
                    expectedW = data.expectedWidth,
                    expectedH = data.expectedHeight
                )
                if (!hasBlackBars && !aspectMismatch) {
                    return rawBmp to false
                }
                if (data.isVideo) {
                    val trimmed = ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(rawBmp)
                    return trimmed to (trimmed !== rawBmp)
                }
                // OS MediaProvider returned a black-barred EXIF / aspect-padded thumbnail:
                // decode directly from the real image via ImageDecoder so the full un-barred
                // image fills the grid tile cleanly, and cache it so future opens take < 1 ms!
                val cleanDirect = decodeSemaphore.withPermit {
                    coroutineContext.ensureActive()
                    decodeImageFromUri(uri, targetSize)
                }
                if (cleanDirect.isValidThumbnail()) {
                    rawBmp.recycle()
                    return ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(cleanDirect!!) to true
                }
                return ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(rawBmp) to true
            }
        }

        coroutineContext.ensureActive()

        // Stage 2: Direct scaled decode (separate semaphore for heavy video fallback so fast thumbs never stall!)
        val fallback = if (data.isVideo) {
            videoFallbackSemaphore.withPermit {
                coroutineContext.ensureActive()
                decodeVideoFrameFromUri(uri, targetSize)
            }
        } else {
            decodeSemaphore.withPermit {
                coroutineContext.ensureActive()
                decodeImageFromUri(uri, targetSize)
            }
        }
        return fallback?.let { ThumbnailLetterboxTrimmer.trimBlackBarsIfNeeded(it) } to true
    }

    private fun decodeImageFromUri(uri: Uri, targetSize: Size): Bitmap? {
        val targetSide = max(targetSize.width, targetSize.height)
        val fillCrop = options.scale == Scale.FILL

        // Stage 2A: Native Android 9+ ImageDecoder (handles JPEG, HEIC, WebP, AVIF, PNG, DNG + auto-EXIF)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val decoded = runCatching {
                val src = ImageDecoder.createSource(context.contentResolver, uri)
                ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.memorySizePolicy = ImageDecoder.MEMORY_POLICY_LOW_RAM
                    decoder.isMutableRequired = false
                    val (dstW, dstH) = computeDecodeDimensions(
                        srcW = info.size.width,
                        srcH = info.size.height,
                        targetSide = targetSide,
                        fillCrop = fillCrop
                    )
                    if (dstW > 0 && dstH > 0) {
                        decoder.setTargetSize(dstW, dstH)
                    }
                }
            }.getOrNull()
            if (decoded.isValidThumbnail()) return decoded
        }

        // Stage 2B: Two-pass downsampled BitmapFactory + EXIF orientation
        return runCatching {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return@runCatching null

            val sampleSize = computeInSampleSize(bounds.outWidth, bounds.outHeight, targetSide)
            val mime = bounds.outMimeType?.lowercase().orEmpty()
            val supportsAlpha = mime.contains("png") || mime.contains("webp") || mime.contains("gif")
            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = if (supportsAlpha) Bitmap.Config.ARGB_8888 else Bitmap.Config.RGB_565
            }
            val rawBmp = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: return@runCatching null

            val rotation = runCatching {
                context.contentResolver.openInputStream(uri)?.use { exifStream ->
                    ExifInterface(exifStream).rotationDegrees
                } ?: 0
            }.getOrDefault(0)
            applyExifRotation(rawBmp, rotation)
        }.getOrNull()
    }

    private fun decodeImageFromFile(file: File, targetSize: Size): Bitmap? {
        val targetSide = max(targetSize.width, targetSize.height)
        val fillCrop = options.scale == Scale.FILL

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val decoded = runCatching {
                val src = ImageDecoder.createSource(file)
                ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.memorySizePolicy = ImageDecoder.MEMORY_POLICY_LOW_RAM
                    decoder.isMutableRequired = false
                    val (dstW, dstH) = computeDecodeDimensions(
                        srcW = info.size.width,
                        srcH = info.size.height,
                        targetSide = targetSide,
                        fillCrop = fillCrop
                    )
                    if (dstW > 0 && dstH > 0) {
                        decoder.setTargetSize(dstW, dstH)
                    }
                }
            }.getOrNull()
            if (decoded.isValidThumbnail()) return decoded
        }

        return runCatching {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.absolutePath, bounds)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return@runCatching null

            val mime = bounds.outMimeType?.lowercase().orEmpty()
            val supportsAlpha = mime.contains("png") || mime.contains("webp") || mime.contains("gif")
            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = computeInSampleSize(bounds.outWidth, bounds.outHeight, targetSide)
                inPreferredConfig = if (supportsAlpha) Bitmap.Config.ARGB_8888 else Bitmap.Config.RGB_565
            }
            val rawBmp = BitmapFactory.decodeFile(file.absolutePath, decodeOpts)
                ?: return@runCatching null
            val rotation = runCatching { ExifInterface(file).rotationDegrees }.getOrDefault(0)
            applyExifRotation(rawBmp, rotation)
        }.getOrNull()
    }

    private fun decodeVideoFrameFromUri(uri: Uri, targetSize: Size): Bitmap? = runCatching {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            extractBestVideoFrame(retriever, targetSize)
        } finally {
            runCatching { retriever.release() }
        }
    }.getOrNull()

    private fun decodeVideoFrameFromFile(file: File, targetSize: Size): Bitmap? = runCatching {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(file.absolutePath)
            extractBestVideoFrame(retriever, targetSize)
        } finally {
            runCatching { retriever.release() }
        }
    }.getOrNull()

    private fun extractBestVideoFrame(retriever: MediaMetadataRetriever, targetSize: Size): Bitmap? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
            for (timeUs in VIDEO_FRAME_TIMES_US) {
                val frame = runCatching {
                    retriever.getScaledFrameAtTime(
                        timeUs,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                        targetSize.width,
                        targetSize.height
                    )
                }.getOrNull()
                if (frame.isValidThumbnail()) return frame
            }
            val closest = runCatching {
                retriever.getScaledFrameAtTime(
                    0L,
                    MediaMetadataRetriever.OPTION_CLOSEST,
                    targetSize.width,
                    targetSize.height
                )
            }.getOrNull()
            if (closest.isValidThumbnail()) return closest
        }
        return runCatching { retriever.frameAtTime }.getOrNull()
    }

    private fun applyExifRotation(bitmap: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    private fun Bitmap?.isValidThumbnail(): Boolean =
        this != null && !isRecycled && width > 0 && height > 0

    private fun resolveTargetSize(options: Options): Size {
        val w = (options.size.width as? Dimension.Pixels)?.px ?: DEFAULT_THUMB_PX
        val h = (options.size.height as? Dimension.Pixels)?.px ?: DEFAULT_THUMB_PX
        return Size(
            w.coerceIn(MIN_THUMB_PX, MAX_THUMB_PX),
            h.coerceIn(MIN_THUMB_PX, MAX_THUMB_PX)
        )
    }

    class Factory(private val context: Context) : Fetcher.Factory<LocalThumbnailRequest> {
        override fun create(
            data: LocalThumbnailRequest,
            options: Options,
            imageLoader: ImageLoader
        ): Fetcher = LocalMediaThumbnailFetcher(
            context = context.applicationContext,
            data = data,
            options = options,
            imageLoader = imageLoader
        )
    }

    internal companion object {
        private const val MIN_THUMB_PX = 160
        private const val DEFAULT_THUMB_PX = 384
        private const val MAX_THUMB_PX = 1080
        private const val MAX_FILL_LONG_SIDE_PX = 1080
        private const val MIN_VALID_THUMB_BYTES = 128L
        private const val MAX_CONCURRENT_LOCAL_DECODES = 10
        private const val MAX_CONCURRENT_VIDEO_FALLBACK_DECODES = 3
        private val VIDEO_FRAME_TIMES_US = longArrayOf(500_000L, -1L, 0L)

        // Shared bounded semaphore prevents 30-60 simultaneous MediaProvider IPC calls during 120Hz flings
        private val decodeSemaphore = Semaphore(MAX_CONCURRENT_LOCAL_DECODES)
        // Separate semaphore for heavy MediaMetadataRetriever fallback so slow videos never starve fast thumbnails
        private val videoFallbackSemaphore = Semaphore(MAX_CONCURRENT_VIDEO_FALLBACK_DECODES)

        /**
         * Detects when Android's OS `MediaProvider.loadThumbnail()` returns an EXIF 4:3 or
         * square-padded thumbnail whose aspect ratio disagrees materially with the real photo's
         * dimensions (`> 11%` drift, orientation-invariant). That catches baked-in OEM/EXIF
         * letterbox & pillarbox padding regardless of bar color or compression noise!
         */
        internal fun hasAspectRatioMismatch(
            thumbW: Int,
            thumbH: Int,
            expectedW: Int,
            expectedH: Int
        ): Boolean {
            if (thumbW <= 0 || thumbH <= 0 || expectedW <= 0 || expectedH <= 0) return false
            val thumbLongOverShort = max(thumbW, thumbH).toFloat() / min(thumbW, thumbH).toFloat()
            val expectedLongOverShort = max(expectedW, expectedH).toFloat() / min(expectedW, expectedH).toFloat()
            val drift = max(
                thumbLongOverShort / expectedLongOverShort,
                expectedLongOverShort / thumbLongOverShort
            )
            return drift > 1.11f
        }

        /**
         * Computes aspect-preserving target decode dimensions. In [fillCrop] mode (grid squares),
         * targets the shorter side >= [targetSide] (capped by [MAX_FILL_LONG_SIDE_PX]) so tall
         * portraits and wide landscapes remain razor-sharp when center-cropped to 1:1.
         */
        internal fun computeDecodeDimensions(
            srcW: Int,
            srcH: Int,
            targetSide: Int,
            fillCrop: Boolean
        ): Pair<Int, Int> {
            if (srcW <= 0 || srcH <= 0 || targetSide <= 0) return 0 to 0
            val largest = max(srcW, srcH)
            val smallest = min(srcW, srcH)
            if (!fillCrop) {
                if (largest <= targetSide) return 0 to 0
                val scale = targetSide.toFloat() / largest.toFloat()
                return (srcW * scale).roundToInt().coerceAtLeast(1) to
                    (srcH * scale).roundToInt().coerceAtLeast(1)
            }
            val fillScale = if (smallest > targetSide) targetSide.toFloat() / smallest.toFloat() else 1f
            val capScale = if (largest * fillScale > MAX_FILL_LONG_SIDE_PX) {
                MAX_FILL_LONG_SIDE_PX.toFloat() / largest.toFloat()
            } else {
                fillScale
            }
            if (capScale >= 0.99f) return 0 to 0
            return (srcW * capScale).roundToInt().coerceAtLeast(1) to
                (srcH * capScale).roundToInt().coerceAtLeast(1)
        }

        internal fun computeInSampleSize(srcWidth: Int, srcHeight: Int, targetMaxSide: Int): Int {
            val largest = max(srcWidth, srcHeight)
            if (largest <= targetMaxSide || targetMaxSide <= 0) return 1
            var sampleSize = 1
            while ((largest / (sampleSize * 2)) >= targetMaxSide) {
                sampleSize *= 2
            }
            return sampleSize.coerceAtLeast(1)
        }
    }
}
