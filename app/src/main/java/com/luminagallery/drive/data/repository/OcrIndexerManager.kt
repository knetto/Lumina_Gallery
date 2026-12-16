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
import com.luminagallery.drive.data.local.HiddenLockedFolderManager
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
enum class LiveTextFontFamily {
    SANS,
    SERIF,
    MONO
}

@Immutable
data class LiveTextQuad(
    val tlX: Float,
    val tlY: Float,
    val trX: Float,
    val trY: Float,
    val brX: Float,
    val brY: Float,
    val blX: Float,
    val blY: Float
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
    val angleDeg: Float = 0f,
    val quad: LiveTextQuad? = null,
    val bgColorArgb: Int = 0,
    val fgColorArgb: Int = 0,
    val isBoldLike: Boolean = false,
    val fontFamily: LiveTextFontFamily = LiveTextFontFamily.SANS
) {
    val centerX: Float get() = quad?.let { (it.tlX + it.trX + it.brX + it.blX) * 0.25f } ?: ((left + right) * 0.5f)
    val centerY: Float get() = quad?.let { (it.tlY + it.trY + it.brY + it.blY) * 0.25f } ?: ((top + bottom) * 0.5f)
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
    val lastWordIndex: Int,
    val quad: LiveTextQuad? = null,
    val bgColorArgb: Int = 0,
    val fgColorArgb: Int = 0,
    val isBoldLike: Boolean = false,
    val fontFamily: LiveTextFontFamily = LiveTextFontFamily.SANS
)

/**
 * Pure-Kotlin geometry, pixel color sampling, WCAG contrast safety, and font-style heuristics
 * for Google Lens-style in-photo Live Text overlays (Android-view-free for JVM unit testing).
 */
object LiveTextStyleAnalyzer {

    data class ExtractedQuad(
        val quad: LiveTextQuad,
        val angleDeg: Float,
        val orientedWidthPx: Float,
        val orientedHeightPx: Float
    )

    data class SampledTextColors(
        val bgArgb: Int,
        val fgArgb: Int,
        val inkCoverage: Float
    )

    /**
     * Extracts exact oriented quad + true reading-direction angle from ML Kit's 4-point
     * `cornerPoints` (`[TL, TR, BR, BL]`), preventing axis-aligned height inflation on tilted text.
     */
    fun extractQuadAndAngle(
        cornerPoints: List<Pair<Float, Float>>?,
        leftPx: Float,
        topPx: Float,
        rightPx: Float,
        bottomPx: Float,
        fallbackAngleDeg: Float,
        imgW: Float,
        imgH: Float
    ): ExtractedQuad {
        val safeW = imgW.coerceAtLeast(1f)
        val safeH = imgH.coerceAtLeast(1f)
        if (cornerPoints != null && cornerPoints.size >= 4) {
            var p0x = cornerPoints[0].first
            var p0y = cornerPoints[0].second
            var p1x = cornerPoints[1].first
            var p1y = cornerPoints[1].second
            var p2x = cornerPoints[2].first
            var p2y = cornerPoints[2].second
            var p3x = cornerPoints[3].first
            var p3y = cornerPoints[3].second

            val allFinite = p0x.isFinite() && p0y.isFinite() &&
                p1x.isFinite() && p1y.isFinite() &&
                p2x.isFinite() && p2y.isFinite() &&
                p3x.isFinite() && p3y.isFinite()
            if (allFinite) {
                var vx = ((p1x - p0x) + (p2x - p3x)) * 0.5f
                var vy = ((p1y - p0y) + (p2y - p3y)) * 0.5f
                var hx = ((p3x - p0x) + (p2x - p1x)) * 0.5f
                var hy = ((p3y - p0y) + (p2y - p1y)) * 0.5f

                // Ensure clockwise orientation (TL -> TR -> BR -> BL has positive cross in screen space)
                if (vx * hy - vy * hx < 0f) {
                    val tx0 = p0x; val ty0 = p0y
                    p0x = p3x; p0y = p3y
                    p3x = tx0; p3y = ty0
                    val tx1 = p1x; val ty1 = p1y
                    p1x = p2x; p1y = p2y
                    p2x = tx1; p2y = ty1
                    vx = ((p1x - p0x) + (p2x - p3x)) * 0.5f
                    vy = ((p1y - p0y) + (p2y - p3y)) * 0.5f
                    hx = ((p3x - p0x) + (p2x - p1x)) * 0.5f
                    hy = ((p3y - p0y) + (p2y - p1y)) * 0.5f
                }

                val wPx = kotlin.math.hypot(vx.toDouble(), vy.toDouble()).toFloat()
                val hPx = kotlin.math.hypot(hx.toDouble(), hy.toDouble()).toFloat()
                if (wPx >= 2f && hPx >= 2f) {
                    val angle = Math.toDegrees(kotlin.math.atan2(vy.toDouble(), vx.toDouble())).toFloat()
                    return ExtractedQuad(
                        quad = LiveTextQuad(
                            tlX = (p0x / safeW).coerceIn(-0.05f, 1.05f),
                            tlY = (p0y / safeH).coerceIn(-0.05f, 1.05f),
                            trX = (p1x / safeW).coerceIn(-0.05f, 1.05f),
                            trY = (p1y / safeH).coerceIn(-0.05f, 1.05f),
                            brX = (p2x / safeW).coerceIn(-0.05f, 1.05f),
                            brY = (p2y / safeH).coerceIn(-0.05f, 1.05f),
                            blX = (p3x / safeW).coerceIn(-0.05f, 1.05f),
                            blY = (p3y / safeH).coerceIn(-0.05f, 1.05f)
                        ),
                        angleDeg = if (angle.isFinite()) angle else 0f,
                        orientedWidthPx = wPx,
                        orientedHeightPx = hPx
                    )
                }
            }
        }

        // Clean fallback from axis-aligned bounding box + angle
        val l = leftPx.coerceIn(0f, safeW)
        val t = topPx.coerceIn(0f, safeH)
        val r = rightPx.coerceIn(l, safeW)
        val b = bottomPx.coerceIn(t, safeH)
        val safeAngle = fallbackAngleDeg.takeIf { it.isFinite() }?.coerceIn(-180f, 180f) ?: 0f
        return ExtractedQuad(
            quad = LiveTextQuad(
                tlX = l / safeW,
                tlY = t / safeH,
                trX = r / safeW,
                trY = t / safeH,
                brX = r / safeW,
                brY = b / safeH,
                blX = l / safeW,
                blY = b / safeH
            ),
            angleDeg = safeAngle,
            orientedWidthPx = (r - l).coerceAtLeast(1f),
            orientedHeightPx = (b - t).coerceAtLeast(1f)
        )
    }

    fun relativeLuminance(argb: Int): Double {
        fun linear(channel: Int): Double {
            val s = channel / 255.0
            return if (s <= 0.03928) s / 12.92 else Math.pow((s + 0.055) / 1.055, 2.4)
        }
        val r = linear((argb ushr 16) and 0xFF)
        val g = linear((argb ushr 8) and 0xFF)
        val b = linear(argb and 0xFF)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    fun contrastRatio(argb1: Int, argb2: Int): Float {
        val l1 = relativeLuminance(argb1)
        val l2 = relativeLuminance(argb2)
        val hi = maxOf(l1, l2)
        val lo = minOf(l1, l2)
        return ((hi + 0.05) / (lo + 0.05)).toFloat()
    }

    fun colorDistanceSq(argb1: Int, argb2: Int): Int {
        val dr = ((argb1 ushr 16) and 0xFF) - ((argb2 ushr 16) and 0xFF)
        val dg = ((argb1 ushr 8) and 0xFF) - ((argb2 ushr 8) and 0xFF)
        val db = (argb1 and 0xFF) - (argb2 and 0xFF)
        return 2 * dr * dr + 4 * dg * dg + 3 * db * db
    }

    fun argb(r: Int, g: Int, b: Int, a: Int = 0xFF): Int =
        ((a and 0xFF) shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

    fun blendArgb(fromArgb: Int, toArgb: Int, t: Float): Int {
        val clamped = t.coerceIn(0f, 1f)
        val r1 = (fromArgb ushr 16) and 0xFF
        val g1 = (fromArgb ushr 8) and 0xFF
        val b1 = fromArgb and 0xFF
        val r2 = (toArgb ushr 16) and 0xFF
        val g2 = (toArgb ushr 8) and 0xFF
        val b2 = toArgb and 0xFF
        return argb(
            r = (r1 + (r2 - r1) * clamped).toInt().coerceIn(0, 255),
            g = (g1 + (g2 - g1) * clamped).toInt().coerceIn(0, 255),
            b = (b1 + (b2 - b1) * clamped).toInt().coerceIn(0, 255)
        )
    }

    /**
     * Preserves true sampled text color (e.g. red sale sign, blue hyperlink, gold label) when
     * legible, and smoothly boosts contrast toward dark charcoal or crisp white when glare or
     * low-contrast imagery would make overlaid text hard to read.
     */
    fun ensureReadableForeground(
        fgArgb: Int,
        bgArgb: Int,
        minContrast: Float = 5.2f
    ): Int {
        if (contrastRatio(fgArgb, bgArgb) >= minContrast) {
            return fgArgb or (0xFF shl 24)
        }
        val bgLum = relativeLuminance(bgArgb)
        val darkInk = argb(18, 21, 27)
        val lightInk = argb(248, 250, 252)
        val target = if (bgLum > 0.34) darkInk else lightInk
        // Smoothly pull foreground toward high-contrast target while preserving hue where possible
        var lo = 0f
        var hi = 1f
        repeat(7) {
            val mid = (lo + hi) * 0.5f
            val candidate = blendArgb(fgArgb, target, mid)
            if (contrastRatio(candidate, bgArgb) >= minContrast) {
                hi = mid
            } else {
                lo = mid
            }
        }
        val adjusted = blendArgb(fgArgb, target, hi)
        return if (contrastRatio(adjusted, bgArgb) >= minContrast) adjusted else target
    }

    fun medianRgb(pixels: IntArray, count: Int): Int {
        if (count <= 0) return argb(28, 32, 38)
        val rs = IntArray(count)
        val gs = IntArray(count)
        val bs = IntArray(count)
        for (i in 0 until count) {
            val c = pixels[i]
            rs[i] = (c ushr 16) and 0xFF
            gs[i] = (c ushr 8) and 0xFF
            bs[i] = c and 0xFF
        }
        rs.sort()
        gs.sort()
        bs.sort()
        val mid = count / 2
        return argb(rs[mid], gs[mid], bs[mid])
    }

    fun analyzeColorsFromSamples(
        borderPixels: IntArray,
        borderCount: Int,
        interiorPixels: IntArray,
        interiorCount: Int
    ): SampledTextColors {
        val bg = medianRgb(borderPixels, borderCount)
        if (interiorCount <= 0) {
            val fallbackFg = ensureReadableForeground(argb(248, 250, 252), bg)
            return SampledTextColors(bgArgb = bg, fgArgb = fallbackFg, inkCoverage = 0.2f)
        }

        val dists = IntArray(interiorCount)
        val order = IntArray(interiorCount) { it }
        var contrastingCount = 0
        for (i in 0 until interiorCount) {
            val d = colorDistanceSq(interiorPixels[i], bg)
            dists[i] = d
            if (d >= 2600) contrastingCount++
        }

        // Insertion/selection sort on small sample array (<= 96 pixels) by descending contrast
        for (i in 1 until interiorCount) {
            val keyIdx = order[i]
            val keyDist = dists[keyIdx]
            var j = i - 1
            while (j >= 0 && dists[order[j]] < keyDist) {
                order[j + 1] = order[j]
                j--
            }
            order[j + 1] = keyIdx
        }

        val topK = (interiorCount * 0.28f).toInt().coerceIn(3, interiorCount)
        val inkPixels = IntArray(topK)
        var validInk = 0
        for (i in 0 until topK) {
            val idx = order[i]
            if (dists[idx] >= 1200 || validInk < 3) {
                inkPixels[validInk++] = interiorPixels[idx]
            }
        }
        val rawFg = if (validInk > 0) medianRgb(inkPixels, validInk) else bg
        val safeFg = ensureReadableForeground(rawFg, bg, minContrast = 5.2f)
        val inkCoverage = (contrastingCount.toFloat() / interiorCount.toFloat()).coerceIn(0f, 1f)
        return SampledTextColors(bgArgb = bg, fgArgb = safeFg, inkCoverage = inkCoverage)
    }

    /**
     * Infers font family (Sans / Serif / Monospace) and bold weight hint from text structure,
     * relative line height, ink stroke fill density, and paper-vs-screen background tone.
     */
    fun inferFontStyle(
        text: String,
        lineHeightPx: Float,
        medianLineHeightPx: Float,
        inkCoverage: Float,
        bgArgb: Int
    ): Pair<Boolean, LiveTextFontFamily> {
        val trimmed = text.trim()
        val nonSpace = trimmed.filter { !it.isWhitespace() }
        val nonSpaceLen = nonSpace.length.coerceAtLeast(1)

        var letters = 0
        var upperLetters = 0
        var lowerLetters = 0
        var digits = 0
        var codeSymbols = 0
        for (ch in nonSpace) {
            when {
                ch.isDigit() -> digits++
                ch.isLetter() -> {
                    letters++
                    if (ch.isUpperCase()) upperLetters++ else lowerLetters++
                }
                ch in "-_:/.$€£@#%+*=()[]" -> codeSymbols++
            }
        }

        val digitOrCodeRatio = (digits + codeSymbols).toFloat() / nonSpaceLen.toFloat()
        val looksLikeUrlOrEmail = trimmed.contains("://") ||
            trimmed.contains("@") ||
            trimmed.startsWith("www.", ignoreCase = true)
        val looksLikeShortCode = nonSpaceLen in 4..20 &&
            digits >= 2 &&
            letters >= 1 &&
            lowerLetters == 0 &&
            !trimmed.contains(' ')
        val isMono = nonSpaceLen >= 3 && (digitOrCodeRatio >= 0.48f || looksLikeUrlOrEmail || looksLikeShortCode)

        val bgR = (bgArgb ushr 16) and 0xFF
        val bgG = (bgArgb ushr 8) and 0xFF
        val bgB = bgArgb and 0xFF
        val bgLum = relativeLuminance(bgArgb)
        val bgSat = (maxOf(bgR, bgG, bgB) - minOf(bgR, bgG, bgB))
        val isWarmPaper = bgLum >= 0.55 && bgR >= bgB + 4 && bgSat in 6..58
        val wordCount = trimmed.split(Regex("\\s+")).count { it.isNotBlank() }
        val isProseLine = wordCount >= 4 && lowerLetters >= 10 && upperLetters <= lowerLetters
        val isSerif = !isMono && isWarmPaper && isProseLine &&
            (medianLineHeightPx <= 0f || lineHeightPx <= medianLineHeightPx * 1.22f)

        val fontFamily = when {
            isMono -> LiveTextFontFamily.MONO
            isSerif -> LiveTextFontFamily.SERIF
            else -> LiveTextFontFamily.SANS
        }

        val heightRatio = if (medianLineHeightPx > 1f) lineHeightPx / medianLineHeightPx else 1f
        val isAllCapsHeading = letters >= 3 && lowerLetters == 0 && trimmed.length <= 32
        val isBold = inkCoverage >= 0.34f ||
            (heightRatio >= 1.26f && inkCoverage >= 0.21f) ||
            (isAllCapsHeading && inkCoverage >= 0.23f)

        return isBold to fontFamily
    }
}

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
            val blockedAlbums = (extrasDao.getAllHiddenAlbumIds() + extrasDao.getAllLockedAlbumIds()).toHashSet()
            val blockedItemIds = if (blockedAlbums.isEmpty()) {
                items.filter { HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri) }.map { it.id }
            } else {
                items.filter {
                    it.parentId in blockedAlbums || HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri)
                }.map { it.id }
            }
            if (blockedItemIds.isNotEmpty()) {
                for (chunk in blockedItemIds.chunked(400)) {
                    extrasDao.deleteOcrEntries(chunk)
                }
            }

            val localPhotos = items.filter {
                it.isLocal && !it.isVideo && !it.isRaw && !it.localContentUri.isNullOrBlank() &&
                    it.parentId !in blockedAlbums &&
                    !HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri)
            }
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

                    // Pass 1: estimate median oriented line height across the photo for headline/body weight hints
                    val rawLineHeights = ArrayList<Float>(32)
                    for (block in sortedBlocks) {
                        for (line in block.lines) {
                            val lb = line.boundingBox ?: continue
                            if (line.text.isBlank()) continue
                            val corners = line.cornerPoints?.map { it.x.toFloat() to it.y.toFloat() }
                            val q = LiveTextStyleAnalyzer.extractQuadAndAngle(
                                cornerPoints = corners,
                                leftPx = lb.left.toFloat(),
                                topPx = lb.top.toFloat(),
                                rightPx = lb.right.toFloat(),
                                bottomPx = lb.bottom.toFloat(),
                                fallbackAngleDeg = line.angle,
                                imgW = imgW,
                                imgH = imgH
                            )
                            if (q.orientedHeightPx >= 4f) rawLineHeights.add(q.orientedHeightPx)
                        }
                    }
                    rawLineHeights.sort()
                    val medianLineHeightPx = if (rawLineHeights.isNotEmpty()) {
                        rawLineHeights[rawLineHeights.size / 2]
                    } else {
                        0f
                    }

                    // Reusable pixel sampling buffers (zero per-line heap churn)
                    val borderBuf = IntArray(20)
                    val interiorBuf = IntArray(70)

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

                            val lineCorners = line.cornerPoints?.map { it.x.toFloat() to it.y.toFloat() }
                            val lineExtracted = LiveTextStyleAnalyzer.extractQuadAndAngle(
                                cornerPoints = lineCorners,
                                leftPx = lineBox.left.toFloat(),
                                topPx = lineBox.top.toFloat(),
                                rightPx = lineBox.right.toFloat(),
                                bottomPx = lineBox.bottom.toFloat(),
                                fallbackAngleDeg = line.angle,
                                imgW = imgW,
                                imgH = imgH
                            )
                            val lineAngle = lineExtracted.angleDeg
                            val lineColors = sampleQuadColorsFromBitmap(
                                bitmap = bitmap,
                                quad = lineExtracted.quad,
                                borderBuf = borderBuf,
                                interiorBuf = interiorBuf
                            )
                            val (lineBold, lineFont) = LiveTextStyleAnalyzer.inferFontStyle(
                                text = lineText,
                                lineHeightPx = lineExtracted.orientedHeightPx,
                                medianLineHeightPx = medianLineHeightPx,
                                inkCoverage = lineColors.inkCoverage,
                                bgArgb = lineColors.bgArgb
                            )

                            // Sort elements along the line's actual reading direction vector (works for horizontal, tilted, AND vertical text!)
                            val lineRad = Math.toRadians(lineAngle.toDouble())
                            val dirX = kotlin.math.cos(lineRad).toFloat()
                            val dirY = kotlin.math.sin(lineRad).toFloat()
                            val sortedElements = line.elements.sortedBy { elem ->
                                val eb = elem.boundingBox
                                if (eb != null) {
                                    eb.exactCenterX() * dirX + eb.exactCenterY() * dirY
                                } else {
                                    Float.MAX_VALUE
                                }
                            }

                            val firstWordIndex = words.size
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

                                val elemCorners = elem.cornerPoints?.map { it.x.toFloat() to it.y.toFloat() }
                                val elemExtracted = LiveTextStyleAnalyzer.extractQuadAndAngle(
                                    cornerPoints = elemCorners,
                                    leftPx = eb.left.toFloat(),
                                    topPx = eb.top.toFloat(),
                                    rightPx = eb.right.toFloat(),
                                    bottomPx = eb.bottom.toFloat(),
                                    fallbackAngleDeg = elem.angle.takeIf { it.isFinite() } ?: lineAngle,
                                    imgW = imgW,
                                    imgH = imgH
                                )

                                // Keep smooth cohesive palette across the line, but automatically adapt if
                                // an individual word sits on a distinct colored badge/highlight pill!
                                var wordBg = lineColors.bgArgb
                                var wordFg = lineColors.fgArgb
                                var wordBold = lineBold
                                if (sortedElements.size > 1 && elemExtracted.orientedWidthPx >= 24f && elemExtracted.orientedHeightPx >= 12f) {
                                    val localColors = sampleQuadColorsFromBitmap(
                                        bitmap = bitmap,
                                        quad = elemExtracted.quad,
                                        borderBuf = borderBuf,
                                        interiorBuf = interiorBuf
                                    )
                                    if (LiveTextStyleAnalyzer.colorDistanceSq(localColors.bgArgb, lineColors.bgArgb) > 13500) {
                                        wordBg = localColors.bgArgb
                                        wordFg = localColors.fgArgb
                                    }
                                    if (localColors.inkCoverage >= 0.42f) {
                                        wordBold = true
                                    }
                                }
                                val (_, wordFontCandidate) = LiveTextStyleAnalyzer.inferFontStyle(
                                    text = elemText,
                                    lineHeightPx = elemExtracted.orientedHeightPx,
                                    medianLineHeightPx = medianLineHeightPx,
                                    inkCoverage = lineColors.inkCoverage,
                                    bgArgb = wordBg
                                )
                                val resolvedWordFont = if (wordFontCandidate == LiveTextFontFamily.MONO) {
                                    LiveTextFontFamily.MONO
                                } else {
                                    lineFont
                                }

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
                                        angleDeg = elemExtracted.angleDeg,
                                        quad = elemExtracted.quad,
                                        bgColorArgb = wordBg,
                                        fgColorArgb = wordFg,
                                        isBoldLike = wordBold,
                                        fontFamily = resolvedWordFont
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
                                            angleDeg = lineAngle,
                                            quad = lineExtracted.quad,
                                            bgColorArgb = lineColors.bgArgb,
                                            fgColorArgb = lineColors.fgArgb,
                                            isBoldLike = lineBold,
                                            fontFamily = lineFont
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
                                        lastWordIndex = lastWordIndex,
                                        quad = lineExtracted.quad,
                                        bgColorArgb = lineColors.bgArgb,
                                        fgColorArgb = lineColors.fgArgb,
                                        isBoldLike = lineBold,
                                        fontFamily = lineFont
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
                    val isBlocked = isBlockedForOcrPersistence(item)
                    if (!isBlocked) {
                        extrasDao.upsertOcrEntry(
                            PhotoOcrEntity(
                                itemId = item.id,
                                dateModifiedMs = item.createdTimeEpochMs,
                                extractedText = normalizeSearchText(fullText),
                                hasText = fullText.isNotBlank()
                            )
                        )
                    }
                    LiveTextResult(
                        itemId = item.id,
                        fullText = fullText,
                        words = words,
                        lines = lines
                    ).also { if (!isBlocked) liveTextCache.put(cacheKey, it) }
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

    private fun sampleQuadColorsFromBitmap(
        bitmap: Bitmap,
        quad: LiveTextQuad,
        borderBuf: IntArray,
        interiorBuf: IntArray
    ): LiveTextStyleAnalyzer.SampledTextColors {
        val maxX = (bitmap.width - 1).coerceAtLeast(0)
        val maxY = (bitmap.height - 1).coerceAtLeast(0)
        val wF = bitmap.width.toFloat()
        val hF = bitmap.height.toFloat()

        fun sampleAt(u: Float, v: Float): Int {
            val topX = quad.tlX + (quad.trX - quad.tlX) * u
            val topY = quad.tlY + (quad.trY - quad.tlY) * u
            val botX = quad.blX + (quad.brX - quad.blX) * u
            val botY = quad.blY + (quad.brY - quad.blY) * u
            val nx = topX + (botX - topX) * v
            val ny = topY + (botY - topY) * v
            val px = (nx * wF).toInt().coerceIn(0, maxX)
            val py = (ny * hF).toInt().coerceIn(0, maxY)
            return bitmap.getPixel(px, py)
        }

        // Sample border ring just outside the oriented quad for accurate local background estimation
        var bCount = 0
        for (i in 0 until 7) {
            val u = i / 6f
            borderBuf[bCount++] = sampleAt(u, -0.22f)
            borderBuf[bCount++] = sampleAt(u, 1.22f)
        }
        borderBuf[bCount++] = sampleAt(-0.08f, 0.25f)
        borderBuf[bCount++] = sampleAt(-0.08f, 0.75f)
        borderBuf[bCount++] = sampleAt(1.08f, 0.25f)
        borderBuf[bCount++] = sampleAt(1.08f, 0.75f)

        // Sample interior 14x5 bilinear grid inside the oriented quad for ink color & stroke density
        var iCount = 0
        for (row in 0 until 5) {
            val v = 0.14f + row * 0.18f
            for (col in 0 until 14) {
                val u = 0.05f + col * (0.90f / 13f)
                interiorBuf[iCount++] = sampleAt(u, v)
            }
        }
        return LiveTextStyleAnalyzer.analyzeColorsFromSamples(borderBuf, bCount, interiorBuf, iCount)
    }

    companion object {
        private const val MAX_OCR_DIMENSION_PX = 1280
        private const val MAX_VIEWER_LIVE_TEXT_DIM_PX = 2400
        private const val OCR_TIMEOUT_SEC = 10L
        private const val MAX_STORED_CHARS = 2400

        internal fun normalizeSearchText(raw: String): String =
            raw.replace(Regex("\\s+"), " ").trim().take(MAX_STORED_CHARS)
    }

    private suspend fun isBlockedForOcrPersistence(item: MediaItem): Boolean {
        if (HiddenLockedFolderManager.isHiddenFileUri(item.localContentUri)) return true
        val parent = item.parentId?.takeIf { it.isNotBlank() } ?: return false
        val blockedAlbums = (extrasDao.getAllHiddenAlbumIds() + extrasDao.getAllLockedAlbumIds()).toHashSet()
        return parent in blockedAlbums
    }

    suspend fun purgeBlockedOcrEntries(allItems: List<MediaItem>) = withContext(Dispatchers.IO) {
        liveTextCache.evictAll()
        if (allItems.isEmpty()) return@withContext
        val blockedAlbums = (extrasDao.getAllHiddenAlbumIds() + extrasDao.getAllLockedAlbumIds()).toHashSet()
        val blockedIds = allItems.filter {
            it.parentId in blockedAlbums || HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri)
        }.map { it.id }
        if (blockedIds.isNotEmpty()) {
            for (chunk in blockedIds.chunked(400)) {
                extrasDao.deleteOcrEntries(chunk)
            }
        }
    }
}
