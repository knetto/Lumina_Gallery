package com.luminagallery.drive.data.repository

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import android.util.LruCache
import androidx.compose.runtime.Immutable
import androidx.exifinterface.media.ExifInterface
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.local.entity.PhotoOcrEntity
import com.luminagallery.drive.data.remote.DriveApiService
import com.luminagallery.drive.domain.model.MediaItem
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.TimeUnit

@Immutable
data class OcrIndexProgress(
    val isIndexing: Boolean = false,
    val indexedCount: Int = 0,
    val totalCount: Int = 0,
    val textPhotoCount: Int = 0
)

@Immutable
data class ExtractedPhotoText(
    val fullText: String,
    val blocks: List<String>
)

@Immutable
data class LiveTextWord(
    val globalIndex: Int,
    val blockIndex: Int,
    val lineIndex: Int,
    val wordIndexInLine: Int,
    val text: String,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val angleDeg: Float = 0f
) {
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
}

@Immutable
data class LiveTextLine(
    val blockIndex: Int,
    val lineIndex: Int,
    val text: String,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val angleDeg: Float = 0f,
    val firstWordIndex: Int,
    val lastWordIndex: Int
)

@Immutable
data class LiveTextResult(
    val itemId: String,
    val fullText: String,
    val words: List<LiveTextWord>,
    val lines: List<LiveTextLine>
) {
    val hasText: Boolean get() = words.isNotEmpty() && fullText.isNotBlank()
}

/**
 * 100% offline, zero-server On-Device OCR engine powered by Google ML Kit Text Recognition:
 *  - Indexes text inside Screenshots, Documents, Downloads, WhatsApp, and Photos into Room
 *    `photo_ocr_cache` so users can search receipts, Wi-Fi passwords, notes, and screenshots.
 *  - Provides instant single-photo Live Text extraction in the Viewer for 1-tap text copying.
 */
class OcrIndexerManager(
    private val context: Context,
    database: GalleryDatabase,
    private val driveApi: DriveApiService,
    private val offlineMediaManager: OfflineMediaManager
) {
    private val extrasDao = database.galleryExtrasDao()
    private val indexMutex = Mutex()
    private val recognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    private val _progress = MutableStateFlow(OcrIndexProgress())
    val progress: StateFlow<OcrIndexProgress> = _progress.asStateFlow()

    private val liveTextCache = LruCache<String, LiveTextResult>(16)

    private fun liveTextCacheKey(item: MediaItem): String = "${item.id}:${item.createdTimeEpochMs}"

    fun getCachedLiveText(item: MediaItem): LiveTextResult? =
        liveTextCache.get(liveTextCacheKey(item))

    /**
     * Progressively scans unindexed local images (prioritizing Screenshots & Documents first)
     * and persists extracted text in Room so each photo is only scanned once.
     */
    suspend fun syncOcrIndex(
        items: List<MediaItem>,
        maxNewItemsPerRun: Int = 220
    ) = withContext(Dispatchers.IO) {
        if (!indexMutex.tryLock()) return@withContext
        try {
            val localPhotos = items.filter { it.isLocal && !it.isVideo && !it.isRaw && !it.localContentUri.isNullOrBlank() }
            if (localPhotos.isEmpty()) {
                _progress.value = OcrIndexProgress()
                return@withContext
            }

            val existing = extrasDao.getAllOcrEntries().associateByTo(HashMap()) { it.itemId }
            var textHits = existing.values.count { it.hasText }

            val uncached = localPhotos.filter { item ->
                val prev = existing[item.id]
                prev == null || prev.dateModifiedMs != item.createdTimeEpochMs
            }.sortedWith(
                compareBy<MediaItem> { ocrPriority(it) }
                    .thenByDescending { it.createdTimeEpochMs }
            ).take(maxNewItemsPerRun)

            if (uncached.isEmpty()) {
                _progress.value = OcrIndexProgress(
                    isIndexing = false,
                    indexedCount = existing.size,
                    totalCount = localPhotos.size,
                    textPhotoCount = textHits
                )
                return@withContext
            }

            val totalToScan = uncached.size
            var done = 0
            _progress.value = OcrIndexProgress(
                isIndexing = true,
                indexedCount = 0,
                totalCount = totalToScan,
                textPhotoCount = textHits
            )

            // Small 2-way parallel batches keep CPU cool and memory flat on 120Hz phones
            for (batch in uncached.chunked(12)) {
                val results = coroutineScope {
                    batch.chunked(6).map { slice ->
                        async(Dispatchers.IO) {
                            slice.mapNotNull { item -> scanSingleLocalItem(item) }
                        }
                    }.awaitAll().flatten()
                }
                if (results.isNotEmpty()) {
                    extrasDao.upsertOcrEntries(results)
                    textHits += results.count { it.hasText }
                }
                done += batch.size
                _progress.value = OcrIndexProgress(
                    isIndexing = done < totalToScan,
                    indexedCount = done,
                    totalCount = totalToScan,
                    textPhotoCount = textHits
                )
            }
        } finally {
            indexMutex.unlock()
        }
    }

    /**
     * Instant spatial on-demand OCR for Samsung Gallery / Google Lens-style in-image Live Text:
     * returns normalized `(0..1)` bounding boxes & tilt angles for every detected word and line,
     * caches results in memory (`0ms` repeat opens) and persists searchable text in Room.
     */
    suspend fun extractLiveTextForViewer(item: MediaItem): Result<LiveTextResult> =
        withContext(Dispatchers.IO) {
            runCatching {
                require(!item.isVideo) { "Text recognition is available for photos only" }
                val cacheKey = liveTextCacheKey(item)
                liveTextCache.get(cacheKey)?.let { return@runCatching it }

                val bitmap = decodeOcrBitmap(item, maxDimPx = MAX_VIEWER_LIVE_TEXT_DIM_PX)
                    ?: throw IllegalStateException("Could not decode image for text recognition")
                try {
                    val imgW = bitmap.width.toFloat().coerceAtLeast(1f)
                    val imgH = bitmap.height.toFloat().coerceAtLeast(1f)
                    val result = Tasks.await(
                        recognizer.process(InputImage.fromBitmap(bitmap, 0)),
                        OCR_TIMEOUT_SEC,
                        TimeUnit.SECONDS
                    )
                    val words = ArrayList<LiveTextWord>(64)
                    val lines = ArrayList<LiveTextLine>(24)
                    val blockTexts = ArrayList<String>(result.textBlocks.size)

                    val sortedBlocks = result.textBlocks.sortedWith(
                        compareBy<com.google.mlkit.vision.text.Text.TextBlock> {
                            it.boundingBox?.top ?: Int.MAX_VALUE
                        }.thenBy {
                            it.boundingBox?.left ?: Int.MAX_VALUE
                        }
                    )

                    var globalLineIdx = 0
                    for ((blockIdx, block) in sortedBlocks.withIndex()) {
                        val sortedLines = block.lines.sortedWith(
                            compareBy<com.google.mlkit.vision.text.Text.Line> {
                                it.boundingBox?.top ?: Int.MAX_VALUE
                            }.thenBy {
                                it.boundingBox?.left ?: Int.MAX_VALUE
                            }
                        )
                        val lineStrings = ArrayList<String>(sortedLines.size)
                        for (line in sortedLines) {
                            val lineBox = line.boundingBox ?: continue
                            val lineText = line.text.trim()
                            if (lineText.isEmpty()) continue
                            val lineAngle = line.angle.takeIf { it.isFinite() }?.coerceIn(-45f, 45f) ?: 0f

                            val firstWordIndex = words.size
                            val sortedElements = line.elements.sortedBy { it.boundingBox?.left ?: Int.MAX_VALUE }
                            var wordIdxInLine = 0
                            for (elem in sortedElements) {
                                val elemText = elem.text.trim()
                                val eb = elem.boundingBox ?: continue
                                if (elemText.isEmpty()) continue
                                val l = (eb.left / imgW).coerceIn(0f, 1f)
                                val t = (eb.top / imgH).coerceIn(0f, 1f)
                                val r = (eb.right / imgW).coerceIn(l, 1f)
                                val b = (eb.bottom / imgH).coerceIn(t, 1f)
                                if (r - l < 0.002f || b - t < 0.002f) continue
                                words.add(
                                    LiveTextWord(
                                        globalIndex = words.size,
                                        blockIndex = blockIdx,
                                        lineIndex = globalLineIdx,
                                        wordIndexInLine = wordIdxInLine++,
                                        text = elemText,
                                        left = l,
                                        top = t,
                                        right = r,
                                        bottom = b,
                                        angleDeg = elem.angle.takeIf { it.isFinite() }?.coerceIn(-45f, 45f) ?: lineAngle
                                    )
                                )
                            }

                            // Fallback if ML Kit returned a line with no element boxes
                            if (words.size == firstWordIndex) {
                                val l = (lineBox.left / imgW).coerceIn(0f, 1f)
                                val t = (lineBox.top / imgH).coerceIn(0f, 1f)
                                val r = (lineBox.right / imgW).coerceIn(l, 1f)
                                val b = (lineBox.bottom / imgH).coerceIn(t, 1f)
                                if (r - l >= 0.002f && b - t >= 0.002f) {
                                    words.add(
                                        LiveTextWord(
                                            globalIndex = words.size,
                                            blockIndex = blockIdx,
                                            lineIndex = globalLineIdx,
                                            wordIndexInLine = 0,
                                            text = lineText,
                                            left = l,
                                            top = t,
                                            right = r,
                                            bottom = b,
                                            angleDeg = lineAngle
                                        )
                                    )
                                }
                            }

                            if (words.size > firstWordIndex) {
                                val lastWordIndex = words.size - 1
                                val ll = (lineBox.left / imgW).coerceIn(0f, 1f)
                                val lt = (lineBox.top / imgH).coerceIn(0f, 1f)
                                val lr = (lineBox.right / imgW).coerceIn(ll, 1f)
                                val lb = (lineBox.bottom / imgH).coerceIn(lt, 1f)
                                lines.add(
                                    LiveTextLine(
                                        blockIndex = blockIdx,
                                        lineIndex = globalLineIdx,
                                        text = lineText,
                                        left = ll,
                                        top = lt,
                                        right = lr,
                                        bottom = lb,
                                        angleDeg = lineAngle,
                                        firstWordIndex = firstWordIndex,
                                        lastWordIndex = lastWordIndex
                                    )
                                )
                                lineStrings.add(lineText)
                                globalLineIdx++
                            }
                        }
                        if (lineStrings.isNotEmpty()) {
                            blockTexts.add(lineStrings.joinToString("\n"))
                        }
                    }

                    val fullText = blockTexts.joinToString("\n\n")
                    extrasDao.upsertOcrEntry(
                        PhotoOcrEntity(
                            itemId = item.id,
                            dateModifiedMs = item.createdTimeEpochMs,
                            extractedText = normalizeSearchText(fullText),
                            hasText = fullText.isNotBlank()
                        )
                    )
                    LiveTextResult(
                        itemId = item.id,
                        fullText = fullText,
                        words = words,
                        lines = lines
                    ).also { liveTextCache.put(cacheKey, it) }
                } finally {
                    bitmap.recycle()
                }
            }
        }

    /**
     * Instant on-demand OCR for the Viewer's "Scan text (T)" Live Text feature.
     * Supports both local MediaStore photos and Google Drive photos, caching results to Room.
     */
    suspend fun extractTextForViewer(item: MediaItem): Result<ExtractedPhotoText> =
        extractLiveTextForViewer(item).map { live ->
            ExtractedPhotoText(
                fullText = live.fullText,
                blocks = live.lines.groupBy { it.blockIndex }.values.map { blockLines ->
                    blockLines.joinToString("\n") { it.text }
                }.filter { it.isNotBlank() }
            )
        }

    private fun scanSingleLocalItem(item: MediaItem): PhotoOcrEntity? {
        // Return null on transient decode/timeout errors instead of permanently caching `hasText = false`
        val text = runCatching {
            val bitmap = decodeLocalOcrBitmap(Uri.parse(item.localContentUri ?: return@runCatching null))
                ?: return@runCatching null
            try {
                val result = Tasks.await(
                    recognizer.process(InputImage.fromBitmap(bitmap, 0)),
                    OCR_TIMEOUT_SEC,
                    TimeUnit.SECONDS
                )
                normalizeSearchText(result.text)
            } finally {
                bitmap.recycle()
            }
        }.getOrNull() ?: return null

        return PhotoOcrEntity(
            itemId = item.id,
            dateModifiedMs = item.createdTimeEpochMs,
            extractedText = text,
            hasText = text.isNotBlank()
        )
    }

    private suspend fun decodeOcrBitmap(item: MediaItem, maxDimPx: Int = MAX_OCR_DIMENSION_PX): Bitmap? {
        if (item.isLocal && !item.localContentUri.isNullOrBlank()) {
            return decodeLocalOcrBitmap(Uri.parse(item.localContentUri), maxDimPx)
        }
        val offlinePath = offlineMediaManager.getOfflineFilePath(item.id)
        if (!offlinePath.isNullOrBlank()) {
            val f = File(offlinePath)
            if (f.exists()) return decodeFileScaled(f, maxDimPx)
        }
        val tmp = File(context.cacheDir, "ocr_tmp_${item.id.take(10)}_${System.currentTimeMillis()}.jpg")
        return try {
            driveApi.downloadFile(item.id).use { body ->
                tmp.outputStream().use { out -> body.byteStream().copyTo(out) }
            }
            decodeFileScaled(tmp, maxDimPx)
        } finally {
            runCatching { tmp.delete() }
        }
    }

    private fun decodeLocalOcrBitmap(uri: Uri, maxDimPx: Int = MAX_OCR_DIMENSION_PX): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val src = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val maxDim = maxOf(info.size.width, info.size.height)
                if (maxDim > maxDimPx) {
                    val scale = maxDimPx.toFloat() / maxDim
                    decoder.setTargetSize(
                        (info.size.width * scale).toInt().coerceAtLeast(1),
                        (info.size.height * scale).toInt().coerceAtLeast(1)
                    )
                }
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, bounds)
            }
            val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxDimPx)
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            val raw = context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, opts)
            } ?: return@runCatching null
            val degrees = runCatching {
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    ExifInterface(stream).rotationDegrees
                } ?: 0
            }.getOrDefault(0)
            if (degrees != 0) {
                val m = Matrix().apply { postRotate(degrees.toFloat()) }
                val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
                if (rotated !== raw) raw.recycle()
                rotated
            } else {
                raw
            }
        }
    }.getOrNull()

    private fun decodeFileScaled(file: File, maxDimPx: Int = MAX_OCR_DIMENSION_PX): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val src = ImageDecoder.createSource(file)
            ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val maxDim = maxOf(info.size.width, info.size.height)
                if (maxDim > maxDimPx) {
                    val scale = maxDimPx.toFloat() / maxDim
                    decoder.setTargetSize(
                        (info.size.width * scale).toInt().coerceAtLeast(1),
                        (info.size.height * scale).toInt().coerceAtLeast(1)
                    )
                }
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.absolutePath, bounds)
            val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxDimPx)
            BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
        }
    }.getOrNull()

    private fun computeInSampleSize(w: Int, h: Int, maxDim: Int): Int {
        var sample = 1
        var curMax = maxOf(w, h)
        while (curMax / 2 >= maxDim) {
            sample *= 2
            curMax /= 2
        }
        return sample
    }

    private fun ocrPriority(item: MediaItem): Int {
        val path = (item.storagePath ?: item.relativePath).orEmpty()
        return when {
            path.contains("screenshot", ignoreCase = true) ||
                item.name.contains("screenshot", ignoreCase = true) -> 0
            path.contains("document", ignoreCase = true) ||
                path.contains("scan", ignoreCase = true) -> 1
            path.contains("download", ignoreCase = true) ||
                path.contains("whatsapp", ignoreCase = true) -> 2
            else -> 3
        }
    }

    companion object {
        private const val MAX_OCR_DIMENSION_PX = 1280
        private const val MAX_VIEWER_LIVE_TEXT_DIM_PX = 1920
        private const val OCR_TIMEOUT_SEC = 10L
        private const val MAX_STORED_CHARS = 2400

        internal fun normalizeSearchText(raw: String): String =
            raw.replace(Regex("\\s+"), " ").trim().take(MAX_STORED_CHARS)
    }
}
