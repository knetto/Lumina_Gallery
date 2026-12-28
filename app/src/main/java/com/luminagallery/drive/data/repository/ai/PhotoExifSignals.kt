package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.util.Base64
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.io.InputStream
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Fast, header-only EXIF & hardware Portrait-depth (`GDepth` XMP) extractor for local photos.
 *
 * Supplies real photographer-intent signals to bystander/subject classification and saves
 * `~146 ms` of `Depth Anything V2` neural compute + battery whenever a Portrait photo already
 * carries an embedded hardware dual-pixel/stereo depth map!
 */
internal data class PhotoExifSignals(
    val hasCameraExif: Boolean = false,
    val isFrontCameraSelfie: Boolean = false,
    val fNumber: Float = -1f,
    val focalLength35mm: Int = -1,
    val isoSpeed: Int = -1,
    val exposureTimeSec: Float = -1f,
    val subjectDistanceMeters: Float = -1f,
    val subjectDistanceRange: Int = -1,
    val exposureProgram: Int = -1,
    val meteringMode: Int = -1,
    val whiteBalance: Int = -1,
    val lightSource: Int = -1,
    val sceneCaptureType: Int = -1,
    val flashFired: Boolean = false,
    val digitalZoomRatio: Float = -1f,
    val subSecTimeOriginal: String? = null,
    val software: String? = null,
    val isHardwarePortraitMode: Boolean = false,
    val ownerPackageName: String? = null,
    val subjectAreaBox: PersonMemoryEngine.FaceBox? = null,
    val hardwareDepthMap: DepthSubjectEngine.DepthMap? = null,
    val brightnessValueApex: Float = Float.NaN,
    val exposureBiasEv: Float = 0f,
    val jpegDqtLumaSum: Int = -1,
    val isEditedCameraPhoto: Boolean = false,
    val hasUltraHdrGainMap: Boolean = false
) {
    /**
     * Effective 35mm focal length accounting for true digital crop only (fixes multi-lens phones
     * where `TAG_DIGITAL_ZOOM_RATIO` encodes total UI zoom relative to 1× ~24mm rather than crop
     * relative to the active telephoto lens, e.g. Samsung 3× `f35=69, dz=3.0` -> `69mm` and
     * 10×+2.3× `f35=230, dz=23.05` -> `~553mm` instead of `5,301mm`!).
     */
    val effectiveFocal35mm: Float
        get() {
            if (focalLength35mm <= 0) return -1f
            if (digitalZoomRatio <= 1f) return focalLength35mm.toFloat()
            if (focalLength35mm >= 35) {
                val estOpticalZoom = focalLength35mm / 24f
                return if (digitalZoomRatio <= estOpticalZoom * 1.25f) {
                    focalLength35mm.toFloat()
                } else {
                    24f * digitalZoomRatio
                }
            }
            return focalLength35mm.toFloat() * digitalZoomRatio
        }

    /** True digital crop factor relative to the active optical lens (`1.0f` when pure optical). */
    val trueDigitalCropFactor: Float
        get() {
            if (digitalZoomRatio <= 1.05f) return 1f
            if (focalLength35mm >= 35) {
                val estOpticalZoom = focalLength35mm / 24f
                return (digitalZoomRatio / estOpticalZoom).coerceAtLeast(1f)
            }
            return digitalZoomRatio.coerceAtLeast(1f)
        }

    /** Physical scene illuminance EV100 (independent of HDR tone-mapping). */
    val ev100: Float
        get() {
            if (brightnessValueApex.isFinite()) return brightnessValueApex + 5f
            if (fNumber > 0.4f && exposureTimeSec > 0f && isoSpeed > 0) {
                val evAtIso = ln((fNumber * fNumber / exposureTimeSec).toDouble()) / ln(2.0)
                val isoShift = ln((isoSpeed / 100.0)) / ln(2.0)
                val res = (evAtIso - isoShift).toFloat()
                if (res.isFinite()) return res
            }
            return Float.NaN
        }

    val isPhysicallyDarkScene: Boolean
        get() = (ev100.isFinite() && ev100 <= 4.0f) || exposureBiasEv <= -1.5f

    val isPhysicallyBrightDaylight: Boolean
        get() = ev100.isFinite() && ev100 >= 11.0f

    val isUltrawideLens: Boolean
        get() = effectiveFocal35mm in 8f..19.5f

    val isHeavilyRecompressedJpeg: Boolean
        get() = jpegDqtLumaSum >= 850

    /**
     * Smooth physical attenuation factor in `[0.55f..1.0f]` estimating expected in-focus face
     * sharpness ceiling from slow shutter / focal-length handshake, high-ISO denoising, true
     * digital crop, and heavy JPEG DQT quantization (works even with stripped EXIF!).
     */
    val physicalSoftnessFactor: Float
        get() {
            var factor = 1.0f
            if (exposureTimeSec > 0f) {
                val effFocal = if (effectiveFocal35mm > 0f) effectiveFocal35mm else 28f
                val handshakeRisk = exposureTimeSec * (effFocal / 35f)
                if (handshakeRisk > 1f / 40f) {
                    val excess = ((handshakeRisk - 1f / 40f) / (1f / 12f)).coerceIn(0f, 1f)
                    factor *= (1f - 0.22f * excess)
                }
            }
            if (isoSpeed >= 1200) {
                val isoSteps = (ln(isoSpeed / 1200.0) / ln(2.0)).toFloat().coerceIn(0f, 3f)
                factor *= (1f - 0.06f * isoSteps)
            }
            if (trueDigitalCropFactor > 1.8f) {
                val cropPenalty = ((trueDigitalCropFactor - 1.8f) / 3.0f).coerceIn(0f, 1f)
                factor *= (1f - 0.14f * cropPenalty)
            }
            if (jpegDqtLumaSum >= 850) {
                val dqtPenalty = ((jpegDqtLumaSum - 850f) / 600f).coerceIn(0f, 1f)
                factor *= (1f - 0.20f * dqtPenalty)
            } else if (jpegDqtLumaSum >= 400) {
                val mildDqt = ((jpegDqtLumaSum - 400f) / 450f).coerceIn(0f, 1f)
                factor *= (1f - 0.08f * mildDqt)
            }
            return factor.coerceIn(0.55f, 1.0f)
        }

    /** Wide-aperture or telephoto optical setup where real background blur is physically expected. */
    val expectsOpticalBokeh: Boolean
        get() = (fNumber in 0.7f..2.2f && focalLength35mm >= 45) ||
            (fNumber in 0.7f..1.85f && focalLength35mm in 24..44) ||
            hardwareDepthMap != null ||
            isHardwarePortraitMode ||
            sceneCaptureType == 2 // ExifInterface.SCENE_TYPE / SCENE_CAPTURE_TYPE PORTRAIT

    /** Low-light / slow-shutter capture where genuine foreground subjects may show mild softness. */
    val isLowLightOrSlowShutter: Boolean
        get() = (isoSpeed >= 1200) || (exposureTimeSec >= 1f / 25f) || isPhysicallyDarkScene

    companion object {
        val EMPTY = PhotoExifSignals()

        /** Cloud/Drive fallback extracting camera intent signals from persisted [MediaItem.exif]. */
        fun fromDriveExif(item: com.luminagallery.drive.domain.model.MediaItem): PhotoExifSignals {
            val e = item.exif
            val fNum = e.aperture ?: -1f
            val focal35 = e.focalLength35mm ?: e.focalLength?.toInt() ?: -1
            val iso = e.isoSpeed ?: -1
            val expSec = e.exposureTime ?: -1f
            val digitalZoom = e.digitalZoomRatio ?: -1f
            val swLower = e.software?.lowercase(Locale.ROOT).orEmpty()
            val isPortraitSw = swLower.contains("portrait") || swLower.contains("bokeh") || swLower.contains("livefocus")
            val isFront = PhotoExifSignalExtractor.isFrontCameraLens(e.lens.orEmpty(), e.cameraMake.orEmpty())
            val hasCam = !e.cameraMake.isNullOrBlank() || !e.cameraModel.isNullOrBlank() || fNum > 0f || focal35 > 0 || iso > 0
            return PhotoExifSignals(
                hasCameraExif = hasCam,
                isFrontCameraSelfie = isFront,
                fNumber = fNum,
                focalLength35mm = focal35,
                isoSpeed = iso,
                exposureTimeSec = expSec,
                digitalZoomRatio = digitalZoom,
                software = e.software,
                isHardwarePortraitMode = isPortraitSw,
                ownerPackageName = item.ownerPackageName
            )
        }
    }
}

internal object PhotoExifSignalExtractor {

    private const val FAST_EXIF_HEADER_BYTES = 64 * 1024
    private const val MAX_XMP_SCAN_BYTES = 512 * 1024
    private const val MAX_TAIL_SCAN_BYTES = 512 * 1024
    private const val MAX_GDEPTH_DECODE_DIM = 192

    private val fastHeaderPool = java.util.concurrent.ArrayBlockingQueue<ByteArray>(2)
    private val xmpHeaderPool = java.util.concurrent.ArrayBlockingQueue<ByteArray>(2)

    private inline fun <T> withPooledBuffer(
        pool: java.util.concurrent.ArrayBlockingQueue<ByteArray>,
        size: Int,
        block: (ByteArray) -> T
    ): T {
        val buf = pool.poll() ?: ByteArray(size)
        return try {
            block(buf)
        } finally {
            pool.offer(buf)
        }
    }

    fun extractFromLocalUri(context: Context, uri: Uri, extractGDepth: Boolean = true): PhotoExifSignals =
        runCatching {
            val baseResult = context.contentResolver.openInputStream(uri)?.use { input ->
                extractFromStreamSinglePassWithRotation(input, extractGDepth)
            } ?: return@runCatching PhotoExifSignals()
            var signals = baseResult.first
            val rot = baseResult.second
            val flipped = baseResult.third
            // Strictly bounded <= 512 KB pooled tail scan on local camera URIs via AssetFileDescriptor
            // FileChannel so Samsung SEFT and Android DDF depth trailers are read with zero GC churn.
            if (extractGDepth &&
                signals.hasCameraExif &&
                (signals.hardwareDepthMap == null || !signals.isFrontCameraSelfie || !signals.isEditedCameraPhoto)
            ) {
                runCatching {
                    context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { afd ->
                        val len = afd.length
                        if (len > 64L && len > FAST_EXIF_HEADER_BYTES.toLong()) {
                            val readSize = minOf(len, MAX_TAIL_SCAN_BYTES.toLong()).toInt()
                            withPooledBuffer(xmpHeaderPool, MAX_TAIL_SCAN_BYTES) { tail ->
                                java.io.FileInputStream(afd.fileDescriptor).use { fis ->
                                    val ch = fis.channel
                                    val baseOff = afd.startOffset.coerceAtLeast(0L)
                                    ch.position(baseOff + len - readSize)
                                    val bb = java.nio.ByteBuffer.wrap(tail, 0, readSize)
                                    var got = 0
                                    while (got < readSize) {
                                        val n = ch.read(bb)
                                        if (n <= 0) break
                                        got += n
                                    }
                                    if (got >= 32) {
                                        signals = parseTailMetadata(tail, got, signals, rot, flipped)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            signals
        }.getOrNull() ?: PhotoExifSignals()

    fun extractFromFile(file: File, extractGDepth: Boolean = true): PhotoExifSignals {
        if (!file.isFile) return PhotoExifSignals()
        return runCatching {
            val baseResult = file.inputStream().use { input ->
                extractFromStreamSinglePassWithRotation(input, extractGDepth)
            }
            val signals = baseResult.first
            if (file.length() > FAST_EXIF_HEADER_BYTES.toLong() &&
                (signals.hardwareDepthMap == null || !signals.isFrontCameraSelfie || !signals.isEditedCameraPhoto)
            ) {
                scanTailForDepthAndPortrait(file, signals, baseResult.second, baseResult.third)
            } else signals
        }.getOrNull() ?: PhotoExifSignals()
    }

    /**
     * Strictly bounded tail scan (`<= 512 KB`) detecting & decoding Android Dynamic Depth Format
     * (DDF), Samsung SEFT `DepthMap_Data`, `Front_Cam_Selfie_Info`, `PhotoEditor_Re_Edit_Data`,
     * or Xiaomi `DepthMap` embedded grayscale JPEG/PNG trailers without ever reading the whole file.
     */
    private fun scanTailForDepthAndPortrait(
        file: File,
        base: PhotoExifSignals,
        rotationDegrees: Int = 0,
        isFlipped: Boolean = false
    ): PhotoExifSignals {
        val len = file.length()
        if (len < 32L) return base
        val readSize = minOf(len, MAX_TAIL_SCAN_BYTES.toLong()).toInt()
        return runCatching {
            withPooledBuffer(xmpHeaderPool, MAX_TAIL_SCAN_BYTES) { buf ->
                java.io.RandomAccessFile(file, "r").use { raf ->
                    raf.seek(len - readSize)
                    raf.readFully(buf, 0, readSize)
                }
                parseTailMetadata(buf, readSize, base, rotationDegrees, isFlipped)
            }
        }.getOrDefault(base)
    }

    internal fun parseTailMetadata(
        buf: ByteArray,
        length: Int,
        base: PhotoExifSignals,
        rotationDegrees: Int = 0,
        isFlipped: Boolean = false
    ): PhotoExifSignals {
        val bounded = length.coerceIn(0, buf.size)
        if (bounded < 16) return base
        val hasSeftSelfie = containsAsciiBytes(buf, bounded, SAMSUNG_FRONT_SELFIE_MARKER)
        val hasSeftEdited = containsAsciiBytes(buf, bounded, SAMSUNG_PHOTO_EDITOR_MARKER)
        val hasGainMap = containsAsciiBytes(buf, bounded, ULTRA_HDR_HDRGM_MARKER) ||
            containsAsciiBytes(buf, bounded, ULTRA_HDR_GAINMAP_MARKER)
        val hasMarker = containsDynamicDepthOrPortraitMarker(buf, bounded)
        val trailerDepth = if (base.hardwareDepthMap == null && hasMarker) {
            extractTrailerDepthMapFromBytes(buf, bounded, rotationDegrees, isFlipped)
        } else null
        var updated = base
        if (hasSeftSelfie && !updated.isFrontCameraSelfie) {
            updated = updated.copy(isFrontCameraSelfie = true)
        }
        if (hasSeftEdited && !updated.isEditedCameraPhoto) {
            updated = updated.copy(isEditedCameraPhoto = true)
        }
        if (hasGainMap && !updated.hasUltraHdrGainMap) {
            updated = updated.copy(hasUltraHdrGainMap = true)
        }
        if (trailerDepth != null) {
            updated = updated.copy(hardwareDepthMap = trailerDepth, isHardwarePortraitMode = true)
        } else if (hasMarker && !updated.isHardwarePortraitMode) {
            updated = updated.copy(isHardwarePortraitMode = true)
        }
        return updated
    }

    /**
     * Pure, unit-testable bounded byte-slice finder for embedded trailer depth maps
     * (Android DDF secondary JPEG/PNG after marker, Samsung SEFT `DepthMap_Data`, Xiaomi `DepthMap`).
     * Returns byte offset `(start, length)` of the embedded depth image, or `null` if absent.
     */
    internal fun findEmbeddedTrailerDepthImageRange(tail: ByteArray, length: Int): IntRange? {
        val bounded = length.coerceIn(0, tail.size)
        if (bounded < 64) return null
        val markerPos = listOf(
            indexOfAsciiBytes(tail, bounded, DDF_DEPTH_SEMANTIC_MARKER, 0),
            indexOfAsciiBytes(tail, bounded, SAMSUNG_DEPTHMAP_DATA_MARKER, 0),
            indexOfAsciiBytes(tail, bounded, DEPTHMAP_MARKER, 0),
            indexOfAsciiBytes(tail, bounded, OEM_PORTRAIT_MARKER, 0)
        ).filter { it >= 0 }.minOrNull() ?: return null

        // Scan forward from the depth marker for an embedded JPEG (FF D8 FF) or PNG (89 50 4E 47) payload
        var i = markerPos
        while (i < bounded - 16) {
            // Embedded JPEG SOI (FF D8 FF) .. EOI (FF D9) skipping nested EXIF thumbnails before SOS (FF DA)
            if ((tail[i].toInt() and 0xFF) == 0xFF &&
                (tail[i + 1].toInt() and 0xFF) == 0xD8 &&
                (tail[i + 2].toInt() and 0xFF) == 0xFF
            ) {
                var j = i + 2
                var seenSos = false
                var foundEnd = -1
                while (j < bounded - 1) {
                    if ((tail[j].toInt() and 0xFF) == 0xFF) {
                        val marker = tail[j + 1].toInt() and 0xFF
                        if (!seenSos) {
                            if (marker == 0xDA) {
                                seenSos = true
                                j += 2
                                continue
                            } else if (marker == 0xD9) {
                                foundEnd = j + 2
                                break
                            } else if (marker != 0x00 && marker != 0xFF && marker !in 0xD0..0xD8 && j + 3 < bounded) {
                                val segLen = ((tail[j + 2].toInt() and 0xFF) shl 8) or (tail[j + 3].toInt() and 0xFF)
                                if (segLen >= 2 && j + 2 + segLen <= bounded) {
                                    j += 2 + segLen
                                    continue
                                }
                            }
                        } else if (marker == 0xD9) {
                            foundEnd = j + 2
                            break
                        }
                    }
                    j++
                }
                if (foundEnd > 0 && foundEnd - i >= 64) {
                    // Guard against misreading an Ultra HDR GainMap JPEG as a hardware depth map
                    // when both GainMap and depth markers coexist in the trailer.
                    val isGainMapJpeg = containsAsciiBytes(tail, minOf(foundEnd, i + 2048), ULTRA_HDR_HDRGM_MARKER) &&
                        !containsAsciiBytes(tail, minOf(foundEnd, i + 2048), DDF_DEPTH_SEMANTIC_MARKER) &&
                        !containsAsciiBytes(tail, minOf(foundEnd, i + 2048), SAMSUNG_DEPTHMAP_DATA_MARKER)
                    if (!isGainMapJpeg) return i until foundEnd
                    i = foundEnd
                    continue
                }
            }
            // Embedded PNG signature .. IEND (49 45 4E 44 AE 42 60 82)
            if ((tail[i].toInt() and 0xFF) == 0x89 &&
                tail[i + 1] == 0x50.toByte() &&
                tail[i + 2] == 0x4E.toByte() &&
                tail[i + 3] == 0x47.toByte()
            ) {
                val iendPos = indexOfAsciiBytes(tail, bounded, PNG_IEND_BYTES, i + 8)
                if (iendPos > i && iendPos + 8 <= bounded) {
                    val end = iendPos + 8
                    if (end - i >= 64) return i until end
                }
            }
            i++
        }
        return null
    }

    internal fun extractTrailerDepthMapFromBytes(
        tail: ByteArray,
        length: Int,
        rotationDegrees: Int = 0,
        isFlipped: Boolean = false
    ): DepthSubjectEngine.DepthMap? {
        val range = findEmbeddedTrailerDepthImageRange(tail, length) ?: return null
        val subLen = range.last - range.first + 1
        if (subLen < 64) return null
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(tail, range.first, subLen, bounds)
        if (bounds.outWidth < 16 || bounds.outHeight < 16) return null
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= MAX_GDEPTH_DECODE_DIM) {
            sample *= 2
        }
        val decoded = BitmapFactory.decodeByteArray(
            tail,
            range.first,
            subLen,
            BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
        ) ?: return null
        val bmp = if (rotationDegrees != 0 || isFlipped) {
            val m = Matrix().apply {
                if (isFlipped) postScale(-1f, 1f)
                if (rotationDegrees != 0) postRotate(rotationDegrees.toFloat())
            }
            val oriented = runCatching {
                Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, m, true)
            }.getOrNull()
            if (oriented != null && oriented !== decoded) {
                decoded.recycle()
                oriented
            } else decoded
        } else decoded
        return try {
            val boundedTail = length.coerceIn(0, tail.size)
            val isLinearRange = containsAsciiBytes(tail, boundedTail, RANGE_LINEAR_MARKER)
            val w = bmp.width
            val h = bmp.height
            val pixels = IntArray(w * h)
            bmp.getPixels(pixels, 0, w, 0, 0, w, h)
            val depth = FloatArray(w * h) { idx ->
                val lum = ((pixels[idx] shr 16) and 0xFF) / 255f
                if (isLinearRange) 1f - lum else lum
            }
            if (!DepthSubjectScorer.normalizeDepthMapInPlace(depth)) return null
            DepthSubjectEngine.DepthMap(values = depth, width = w, height = h, isHardwareDepth = true)
        } finally {
            bmp.recycle()
        }
    }

    internal fun detectPortraitMarkerInFileTail(file: File): Boolean {
        val len = file.length()
        if (len < 32L) return false
        val readSize = minOf(len, MAX_TAIL_SCAN_BYTES.toLong()).toInt()
        val buf = ByteArray(readSize)
        return runCatching {
            java.io.RandomAccessFile(file, "r").use { raf ->
                raf.seek(len - readSize)
                raf.readFully(buf)
            }
            containsDynamicDepthOrPortraitMarker(buf, readSize)
        }.getOrDefault(false)
    }

    internal fun containsDynamicDepthOrPortraitMarker(bytes: ByteArray, length: Int): Boolean {
        val bounded = length.coerceIn(0, bytes.size)
        if (bounded < 8) return false
        return containsAsciiBytes(bytes, bounded, DDF_DEPTH_SEMANTIC_MARKER) ||
            containsAsciiBytes(bytes, bounded, GDEPTH_SHORT_MARKER) ||
            containsAsciiBytes(bytes, bounded, DEPTHMAP_MARKER) ||
            containsAsciiBytes(bytes, bounded, OEM_PORTRAIT_MARKER) ||
            containsAsciiBytes(bytes, bounded, SAMSUNG_LIVEFOCUS_MARKER) ||
            containsAsciiBytes(bytes, bounded, SAMSUNG_BOKEH_MARKER)
    }

    /**
     * Header-only JPEG luminance DQT (`0xFF 0xDB`) quantization table sum (`< 0.1 ms`).
     * Works on 100% of JPEGs even when EXIF is stripped (e.g. Snapchat `~1109`, Vogel Rok `~441`,
     * native camera `~264-318`). Returns `-1` for non-JPEG or missing DQT.
     */
    internal fun parseJpegDqtLumaSum(bytes: ByteArray, length: Int): Int {
        val bounded = length.coerceIn(0, bytes.size)
        if (bounded < 16 || (bytes[0].toInt() and 0xFF) != 0xFF || (bytes[1].toInt() and 0xFF) != 0xD8) {
            return -1
        }
        var pos = 2
        while (pos + 4 <= bounded) {
            if ((bytes[pos].toInt() and 0xFF) != 0xFF) {
                pos++
                continue
            }
            while (pos < bounded && (bytes[pos].toInt() and 0xFF) == 0xFF) pos++
            if (pos >= bounded) break
            val marker = bytes[pos].toInt() and 0xFF
            pos++
            if (marker == 0xDA || marker == 0xD9) break // Start of Scan / EOI
            if (marker == 0x01 || marker in 0xD0..0xD7) continue
            if (pos + 2 > bounded) break
            val segLen = ((bytes[pos].toInt() and 0xFF) shl 8) or (bytes[pos + 1].toInt() and 0xFF)
            if (segLen < 2 || pos + segLen > bounded) break
            if (marker == 0xDB) {
                var off = pos + 2
                val end = pos + segLen
                while (off < end) {
                    val pqTq = bytes[off].toInt() and 0xFF
                    off++
                    val precision = pqTq ushr 4
                    val tableId = pqTq and 0x0F
                    val entryBytes = if (precision == 0) 64 else 128
                    if (off + entryBytes > end) break
                    if (tableId == 0) {
                        var sum = 0
                        if (precision == 0) {
                            for (k in 0 until 64) sum += bytes[off + k].toInt() and 0xFF
                        } else {
                            for (k in 0 until 64) {
                                sum += ((bytes[off + k * 2].toInt() and 0xFF) shl 8) or
                                    (bytes[off + k * 2 + 1].toInt() and 0xFF)
                            }
                        }
                        if (sum > 0) return sum
                    }
                    off += entryBytes
                }
            }
            pos += segLen
        }
        return -1
    }

    private fun extractFromStreamSinglePassWithRotation(
        input: InputStream,
        extractGDepth: Boolean
    ): Triple<PhotoExifSignals, Int, Boolean> = withPooledBuffer(fastHeaderPool, FAST_EXIF_HEADER_BYTES) { fastBuf ->
        var firstRead = 0
        while (firstRead < fastBuf.size) {
            val n = input.read(fastBuf, firstRead, fastBuf.size - firstRead)
            if (n <= 0) break
            firstRead += n
        }
        if (firstRead < 16) return@withPooledBuffer Triple(PhotoExifSignals(), 0, false)
        val exif = runCatching {
            ExifInterface(java.io.ByteArrayInputStream(fastBuf, 0, firstRead))
        }.getOrNull() ?: return@withPooledBuffer Triple(PhotoExifSignals(), 0, false)
        val dqtSum = parseJpegDqtLumaSum(fastBuf, firstRead)
        val signals = parseExif(exif).let { s ->
            if (dqtSum > 0) s.copy(jpegDqtLumaSum = dqtSum) else s
        }
        val hasPortraitHeader = containsDynamicDepthOrPortraitMarker(fastBuf, firstRead)
        val hasSeftSelfie = containsAsciiBytes(fastBuf, firstRead, SAMSUNG_FRONT_SELFIE_MARKER)
        val hasSeftEdited = containsAsciiBytes(fastBuf, firstRead, SAMSUNG_PHOTO_EDITOR_MARKER)
        val hasGainMap = containsAsciiBytes(fastBuf, firstRead, ULTRA_HDR_HDRGM_MARKER) ||
            containsAsciiBytes(fastBuf, firstRead, ULTRA_HDR_GAINMAP_MARKER)
        val mergedSignals = signals.copy(
            isHardwarePortraitMode = signals.isHardwarePortraitMode || hasPortraitHeader,
            isFrontCameraSelfie = signals.isFrontCameraSelfie || hasSeftSelfie,
            isEditedCameraPhoto = signals.isEditedCameraPhoto || hasSeftEdited,
            hasUltraHdrGainMap = signals.hasUltraHdrGainMap || hasGainMap
        )
        val rot = exif.rotationDegrees
        val flipped = exif.isFlipped
        if (!extractGDepth || !containsXmpOrDepthMarker(fastBuf, firstRead)) {
            return@withPooledBuffer Triple(mergedSignals, rot, flipped)
        }

        val depthMap = if (firstRead < FAST_EXIF_HEADER_BYTES) {
            extractGDepthMapFromBytes(
                header = fastBuf,
                total = firstRead,
                rotationDegrees = rot,
                isFlipped = flipped
            )
        } else {
            withPooledBuffer(xmpHeaderPool, MAX_XMP_SCAN_BYTES) { fullBuf ->
                System.arraycopy(fastBuf, 0, fullBuf, 0, firstRead)
                var total = firstRead
                while (total < fullBuf.size) {
                    val n = input.read(fullBuf, total, fullBuf.size - total)
                    if (n <= 0) break
                    total += n
                }
                extractGDepthMapFromBytes(
                    header = fullBuf,
                    total = total,
                    rotationDegrees = rot,
                    isFlipped = flipped
                )
            }
        }
        val finalSignals = if (depthMap != null) {
            mergedSignals.copy(hardwareDepthMap = depthMap, isHardwarePortraitMode = true)
        } else mergedSignals
        Triple(finalSignals, rot, flipped)
    }

    internal fun containsXmpOrDepthMarker(bytes: ByteArray, length: Int): Boolean {
        val bounded = length.coerceIn(0, bytes.size)
        if (bounded < 6) return false
        return containsAsciiBytes(bytes, bounded, XMP_NS_MARKER) ||
            containsAsciiBytes(bytes, bounded, GDEPTH_SHORT_MARKER) ||
            containsAsciiBytes(bytes, bounded, DEPTHMAP_MARKER)
    }

    internal fun parseExif(exif: ExifInterface): PhotoExifSignals {
        val make = exif.getAttribute(ExifInterface.TAG_MAKE)?.trim().orEmpty()
        val model = exif.getAttribute(ExifInterface.TAG_MODEL)?.trim().orEmpty()
        val lensModel = exif.getAttribute(ExifInterface.TAG_LENS_MODEL)?.trim().orEmpty()
        val lensMake = exif.getAttribute(ExifInterface.TAG_LENS_MAKE)?.trim().orEmpty()
        val fNumber = exif.getAttributeDouble(ExifInterface.TAG_F_NUMBER, -1.0)
            .takeIf { it > 0.0 }?.toFloat()
            ?: exif.getAttributeDouble(ExifInterface.TAG_APERTURE_VALUE, Double.NaN)
                .takeIf { it.isFinite() && it >= -1.0 }
                ?.let { apex -> 2.0.pow(apex / 2.0).toFloat() }
                ?.takeIf { it in 0.5f..64f }
            ?: -1f
        val brightnessVal = exif.getAttributeDouble(ExifInterface.TAG_BRIGHTNESS_VALUE, Double.NaN)
            .takeIf { it.isFinite() }?.toFloat() ?: Float.NaN
        val exposureBiasEv = exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_BIAS_VALUE, 0.0)
            .takeIf { it.isFinite() }?.toFloat() ?: 0f
        val focal35 = exif.getAttributeInt(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, -1)
        val focalRaw = exif.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH, -1.0).toFloat()
        val iso = exif.getAttributeInt(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, -1)
            .takeIf { it > 0 }
            ?: exif.getAttributeInt(ExifInterface.TAG_ISO_SPEED, -1).takeIf { it > 0 }
            ?: -1
        val exposure = exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, -1.0)
            .takeIf { it > 0.0 }?.toFloat() ?: -1f
        val subjectDist = exif.getAttributeDouble(ExifInterface.TAG_SUBJECT_DISTANCE, -1.0)
            .takeIf { it > 0.0 }?.toFloat() ?: -1f
        val subjectDistRange = exif.getAttributeInt(ExifInterface.TAG_SUBJECT_DISTANCE_RANGE, -1)
        val exposureProgram = exif.getAttributeInt(ExifInterface.TAG_EXPOSURE_PROGRAM, -1)
        val meteringMode = exif.getAttributeInt(ExifInterface.TAG_METERING_MODE, -1)
        val whiteBalance = exif.getAttributeInt(ExifInterface.TAG_WHITE_BALANCE, -1)
        val lightSource = exif.getAttributeInt(ExifInterface.TAG_LIGHT_SOURCE, -1)
        val sceneCaptureType = exif.getAttributeInt(ExifInterface.TAG_SCENE_CAPTURE_TYPE, -1)
        val flashAttr = exif.getAttributeInt(ExifInterface.TAG_FLASH, 0)
        val flashFired = (flashAttr and 1) != 0
        val digitalZoom = exif.getAttributeDouble(ExifInterface.TAG_DIGITAL_ZOOM_RATIO, -1.0)
            .takeIf { it > 0.0 }?.toFloat() ?: -1f
        val subSec = exif.getAttribute(ExifInterface.TAG_SUBSEC_TIME_ORIGINAL)?.trim()?.takeIf { it.isNotEmpty() }
        val software = exif.getAttribute(ExifInterface.TAG_SOFTWARE)?.trim()?.takeIf { it.isNotEmpty() }
        val swLower = software?.lowercase(Locale.ROOT).orEmpty()
        val isSwPortrait = sceneCaptureType == 2 ||
            swLower.contains("portrait") || swLower.contains("bokeh") || swLower.contains("livefocus")

        val hasCameraExif = make.isNotEmpty() || model.isNotEmpty() ||
            fNumber > 0f || focal35 > 0 || focalRaw > 0f || iso > 0 || exposure > 0f

        val isFront = isFrontCameraLens(lensModel = lensModel, lensMake = lensMake)

        val imgW = exif.getAttributeInt(ExifInterface.TAG_PIXEL_X_DIMENSION, 0)
            .takeIf { it > 0 } ?: exif.getAttributeInt(ExifInterface.TAG_IMAGE_WIDTH, 0)
        val imgH = exif.getAttributeInt(ExifInterface.TAG_PIXEL_Y_DIMENSION, 0)
            .takeIf { it > 0 } ?: exif.getAttributeInt(ExifInterface.TAG_IMAGE_LENGTH, 0)
        val subjectAreaRaw = exif.getAttribute(ExifInterface.TAG_SUBJECT_AREA)
            ?: exif.getAttribute(ExifInterface.TAG_SUBJECT_LOCATION)
        val subjectBox = parseSubjectAreaBox(
            raw = subjectAreaRaw,
            sensorW = imgW,
            sensorH = imgH,
            rotationDegrees = exif.rotationDegrees,
            isFlipped = exif.isFlipped
        )

        return PhotoExifSignals(
            hasCameraExif = hasCameraExif,
            isFrontCameraSelfie = isFront,
            fNumber = fNumber,
            focalLength35mm = focal35,
            isoSpeed = iso,
            exposureTimeSec = exposure,
            subjectDistanceMeters = subjectDist,
            subjectDistanceRange = subjectDistRange,
            exposureProgram = exposureProgram,
            meteringMode = meteringMode,
            whiteBalance = whiteBalance,
            lightSource = lightSource,
            sceneCaptureType = sceneCaptureType,
            flashFired = flashFired,
            digitalZoomRatio = digitalZoom,
            subSecTimeOriginal = subSec,
            software = software,
            isHardwarePortraitMode = isSwPortrait,
            subjectAreaBox = subjectBox,
            hardwareDepthMap = null,
            brightnessValueApex = brightnessVal,
            exposureBiasEv = exposureBiasEv
        )
    }

    internal fun isFrontCameraLens(lensModel: String, lensMake: String = ""): Boolean {
        val combined = "$lensMake $lensModel".lowercase(Locale.ROOT)
        if (combined.isBlank()) return false
        return combined.contains("front") ||
            combined.contains("selfie") ||
            combined.contains("truedepth") ||
            combined.contains("facetime") ||
            combined.contains("inner camera") ||
            combined.contains("sub camera")
    }

    /**
     * Parses EXIF `SubjectArea` (2, 3, or 4 integers: point, circle, or center-rect in raw sensor
     * pixels) and maps it cleanly into upright normalized `[0..1]` photo coordinates.
     */
    internal fun parseSubjectAreaBox(
        raw: String?,
        sensorW: Int,
        sensorH: Int,
        rotationDegrees: Int = 0,
        isFlipped: Boolean = false
    ): PersonMemoryEngine.FaceBox? {
        if (raw.isNullOrBlank() || sensorW < 32 || sensorH < 32) return null
        val nums = raw.split(',', ' ', ';')
            .mapNotNull { it.trim().toFloatOrNull() }
        if (nums.size < 2) return null
        val cx = nums[0] / sensorW.toFloat()
        val cy = nums[1] / sensorH.toFloat()
        if (cx !in 0f..1f || cy !in 0f..1f) return null
        val (halfW, halfH) = when (nums.size) {
            2 -> 0.08f to 0.08f
            3 -> {
                val r = (nums[2] * 0.5f).coerceAtLeast(16f)
                (r / sensorW.toFloat()).coerceIn(0.03f, 0.45f) to (r / sensorH.toFloat()).coerceIn(0.03f, 0.45f)
            }
            else -> {
                val hw = (nums[2] * 0.5f).coerceAtLeast(16f)
                val hh = (nums[3] * 0.5f).coerceAtLeast(16f)
                (hw / sensorW.toFloat()).coerceIn(0.03f, 0.45f) to (hh / sensorH.toFloat()).coerceIn(0.03f, 0.45f)
            }
        }
        val l0 = (cx - halfW).coerceIn(0f, 1f)
        val t0 = (cy - halfH).coerceIn(0f, 1f)
        val r0 = (cx + halfW).coerceIn(0f, 1f)
        val b0 = (cy + halfH).coerceIn(0f, 1f)
        val corners = arrayOf(l0 to t0, r0 to t0, l0 to b0, r0 to b0)
        var minX = 1f; var minY = 1f; var maxX = 0f; var maxY = 0f
        val rot = ((rotationDegrees % 360) + 360) % 360
        for ((uxRaw, uyRaw) in corners) {
            val ux = if (isFlipped) 1f - uxRaw else uxRaw
            val uy = uyRaw
            val (rx, ry) = when (rot) {
                90 -> (1f - uy) to ux
                180 -> (1f - ux) to (1f - uy)
                270 -> uy to (1f - ux)
                else -> ux to uy
            }
            minX = min(minX, rx)
            minY = min(minY, ry)
            maxX = max(maxX, rx)
            maxY = max(maxY, ry)
        }
        val box = PersonMemoryEngine.FaceBox(
            left = minX.coerceIn(0f, 1f),
            top = minY.coerceIn(0f, 1f),
            right = maxX.coerceIn(0f, 1f),
            bottom = maxY.coerceIn(0f, 1f)
        )
        return box.takeIf { it.isValidBox && it.area < 0.72f }
    }

    /**
     * Bounded scan for Google Camera / Android Portrait `GDepth:Data` XMP payload.
     * Never reads unbounded streams; caps metadata read at [MAX_XMP_SCAN_BYTES].
     */
    internal fun extractGDepthMapFromBytes(
        header: ByteArray,
        total: Int,
        rotationDegrees: Int = 0,
        isFlipped: Boolean = false
    ): DepthSubjectEngine.DepthMap? {
        if (total < 64) return null
        // Quick ASCII check before allocating a String: only pay XMP parse cost on Portrait JPEGs
        if (!containsAsciiBytes(header, total, GDEPTH_MARKER)) return null
        val text = String(header, 0, total, Charsets.ISO_8859_1)
        val match = GDEPTH_DATA_REGEX.find(text) ?: return null
        val b64 = match.groupValues.getOrNull(1)?.trim()?.takeIf { it.length >= 64 } ?: return null
        val isLinearRange = text.contains("GDepth:Format=\"RangeLinear\"", ignoreCase = true)
        val rawBytes = runCatching { Base64.decode(b64, Base64.DEFAULT) }.getOrNull() ?: return null
        if (rawBytes.size < 32) return null
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        if (bounds.outWidth < 16 || bounds.outHeight < 16) return null
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= MAX_GDEPTH_DECODE_DIM) {
            sample *= 2
        }
        val decoded = BitmapFactory.decodeByteArray(
            rawBytes,
            0,
            rawBytes.size,
            BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
        ) ?: return null
        val bmp = if (rotationDegrees != 0 || isFlipped) {
            val m = Matrix().apply {
                if (isFlipped) postScale(-1f, 1f)
                if (rotationDegrees != 0) postRotate(rotationDegrees.toFloat())
            }
            val oriented = runCatching {
                Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, m, true)
            }.getOrNull()
            if (oriented != null && oriented !== decoded) {
                decoded.recycle()
                oriented
            } else decoded
        } else decoded
        return try {
            val w = bmp.width
            val h = bmp.height
            val pixels = IntArray(w * h)
            bmp.getPixels(pixels, 0, w, 0, 0, w, h)
            // Convention: DepthSubjectEngine expects larger values = physically CLOSER to camera.
            // In GDepth RangeInverse, white (255) = near, black (0) = far -> keep direct.
            // In GDepth RangeLinear, smaller distance = near, larger = far -> invert (1 - v).
            val depth = FloatArray(w * h) { i ->
                val lum = ((pixels[i] shr 16) and 0xFF) / 255f
                if (isLinearRange) 1f - lum else lum
            }
            if (!DepthSubjectScorer.normalizeDepthMapInPlace(depth)) return null
            DepthSubjectEngine.DepthMap(values = depth, width = w, height = h, isHardwareDepth = true)
        } finally {
            bmp.recycle()
        }
    }

    private fun indexOfAsciiBytes(buf: ByteArray, len: Int, needle: ByteArray, startIdx: Int): Int {
        if (needle.isEmpty() || len < needle.size || startIdx >= len) return -1
        val limit = len - needle.size
        val first = needle[0]
        var i = startIdx.coerceAtLeast(0)
        while (i <= limit) {
            if (buf[i] == first) {
                var j = 1
                while (j < needle.size && buf[i + j] == needle[j]) j++
                if (j == needle.size) return i
            }
            i++
        }
        return -1
    }

    private fun containsAsciiBytes(buf: ByteArray, len: Int, needle: ByteArray): Boolean =
        indexOfAsciiBytes(buf, len, needle, 0) >= 0

    private val XMP_NS_MARKER = "http://ns.adobe.com/xap/".toByteArray(Charsets.US_ASCII)
    private val RANGE_LINEAR_MARKER = "RangeLinear".toByteArray(Charsets.US_ASCII)
    private val GDEPTH_SHORT_MARKER = "GDepth".toByteArray(Charsets.US_ASCII)
    private val DEPTHMAP_MARKER = "DepthMap".toByteArray(Charsets.US_ASCII)
    private val SAMSUNG_DEPTHMAP_DATA_MARKER = "DepthMap_Data".toByteArray(Charsets.US_ASCII)
    private val DDF_DEPTH_SEMANTIC_MARKER = "Semantic=\"Depth\"".toByteArray(Charsets.US_ASCII)
    private val OEM_PORTRAIT_MARKER = "PortraitDepth".toByteArray(Charsets.US_ASCII)
    private val SAMSUNG_LIVEFOCUS_MARKER = "LiveFocus".toByteArray(Charsets.US_ASCII)
    private val SAMSUNG_BOKEH_MARKER = "BokehCapture".toByteArray(Charsets.US_ASCII)
    private val SAMSUNG_FRONT_SELFIE_MARKER = "Front_Cam_Selfie_Info".toByteArray(Charsets.US_ASCII)
    private val SAMSUNG_PHOTO_EDITOR_MARKER = "PhotoEditor_Re_Edit_Data".toByteArray(Charsets.US_ASCII)
    private val ULTRA_HDR_HDRGM_MARKER = "hdrgm:Version".toByteArray(Charsets.US_ASCII)
    private val ULTRA_HDR_GAINMAP_MARKER = "GainMap".toByteArray(Charsets.US_ASCII)
    private val PNG_IEND_BYTES = byteArrayOf(0x49, 0x45, 0x4E, 0x44, 0xAE.toByte(), 0x42, 0x60, 0x82.toByte())
    private val GDEPTH_MARKER = "GDepth:Data".toByteArray(Charsets.US_ASCII)
    private val GDEPTH_DATA_REGEX = Regex("""GDepth:Data\s*=\s*"([A-Za-z0-9+/=\s]+)""")
}
