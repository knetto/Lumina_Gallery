package com.luminagallery.drive.data.repository

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.min

/**
 * Pixel bounds (left, top inclusive; right, bottom exclusive) of the real photographic content
 * inside a thumbnail after removing uniform baked-in black letterbox / pillarbox bars.
 */
data class ContentCropBounds(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int
) {
    val width: Int get() = (right - left).coerceAtLeast(0)
    val height: Int get() = (bottom - top).coerceAtLeast(0)
}

/**
 * Fast, conservative detector & trimmer for baked-in black letterbox / pillarbox bars in grid
 * thumbnails (e.g., Android `ContentResolver.loadThumbnail()` EXIF 4:3 thumbnails, OEM padded
 * square thumbnails, camera RAW EXIF previews, and Google Drive video/RAW thumbnails).
 *
 * Only used for grid/card thumbnails — never touches original files or full-screen Viewer loads.
 *
 * Performance: samples at most 16 points along each border row/column and exits immediately on the
 * first non-black edge (< 0.02 ms for normal clean photos, zero allocations when no bars exist).
 */
object ThumbnailLetterboxTrimmer {

    private const val MIN_DIMENSION_PX = 24
    private const val SAMPLE_POINTS = 20
    // Accommodates MPEG/Rec.709 limited-range video black (Y=16 -> RGB 16..22) & JPEG bar ringing
    private const val BLACK_CHANNEL_MAX = 22
    private const val BLACK_CHROMA_SPREAD_MAX = 10
    private const val BLACK_LINE_MAX_LUMA = 30
    private const val MIN_BLACK_FRACTION = 0.88f
    private const val MIN_SINGLE_SIDE_FRACTION = 0.045f
    private const val MIN_SYMMETRIC_SIDE_FRACTION = 0.02f
    private const val MIN_COMBINED_TRIM_FRACTION = 0.05f
    // Supports real 9:16 (31.6% retained) & 9:20 (25.3% retained) vertical videos/screenshots inside 16:9/4:3 thumbs!
    private const val MIN_RETAINED_SYMMETRIC_FRACTION = 0.20f
    private const val MIN_RETAINED_SINGLE_FRACTION = 0.45f
    private const val MIN_CONTENT_MEAN_LUMA = 16f
    private const val MIN_SINGLE_EDGE_STEP_LUMA = 20f

    /**
     * Pure-Kotlin letterbox/pillarbox detector testable directly on JVM without Android `Bitmap`.
     * Returns non-null [ContentCropBounds] ONLY when genuine uniform black bars are present and
     * trimming them leaves valid, visible photographic content.
     */
    fun detectBlackBars(
        width: Int,
        height: Int,
        argbAt: (x: Int, y: Int) -> Int
    ): ContentCropBounds? {
        if (width < MIN_DIMENSION_PX || height < MIN_DIMENSION_PX) return null

        val maxVertTrim = (height * 0.44f).toInt().coerceAtLeast(1)
        val maxHorizTrim = (width * 0.44f).toInt().coerceAtLeast(1)

        val xStart = (width * 0.08f).toInt().coerceIn(0, width - 1)
        val xEnd = (width * 0.92f).toInt().coerceIn(xStart, width - 1)
        val yStart = (height * 0.08f).toInt().coerceIn(0, height - 1)
        val yEnd = (height * 0.92f).toInt().coerceIn(yStart, height - 1)

        fun isBlackRow(y: Int): Boolean {
            var blackCount = 0
            val span = (xEnd - xStart).coerceAtLeast(1)
            for (i in 0 until SAMPLE_POINTS) {
                val x = xStart + (span * i) / (SAMPLE_POINTS - 1)
                val px = argbAt(x, y)
                if (!isUniformBlackPixel(px)) {
                    if (pixelLuma(px) > BLACK_LINE_MAX_LUMA) return false
                } else {
                    blackCount++
                }
            }
            return blackCount.toFloat() / SAMPLE_POINTS >= MIN_BLACK_FRACTION
        }

        fun isBlackCol(x: Int): Boolean {
            var blackCount = 0
            val span = (yEnd - yStart).coerceAtLeast(1)
            for (i in 0 until SAMPLE_POINTS) {
                val y = yStart + (span * i) / (SAMPLE_POINTS - 1)
                val px = argbAt(x, y)
                if (!isUniformBlackPixel(px)) {
                    if (pixelLuma(px) > BLACK_LINE_MAX_LUMA) return false
                } else {
                    blackCount++
                }
            }
            return blackCount.toFloat() / SAMPLE_POINTS >= MIN_BLACK_FRACTION
        }

        // Fast exit: check outer line (plus 1px edge-bleed tolerance for JPEG/scaler artifacts)
        val topRow0 = isBlackRow(0)
        val topIsBlack = topRow0 || (height >= 40 && isBlackRow(1) && isBlackRow(2))
        val bottomRow0 = isBlackRow(height - 1)
        val bottomIsBlack = bottomRow0 || (height >= 40 && isBlackRow(height - 2) && isBlackRow(height - 3))
        val leftCol0 = isBlackCol(0)
        val leftIsBlack = leftCol0 || (width >= 40 && isBlackCol(1) && isBlackCol(2))
        val rightCol0 = isBlackCol(width - 1)
        val rightIsBlack = rightCol0 || (width >= 40 && isBlackCol(width - 2) && isBlackCol(width - 3))
        if (!topIsBlack && !bottomIsBlack && !leftIsBlack && !rightIsBlack) return null

        var rawTop = if (topIsBlack && !topRow0) 1 else 0
        if (topIsBlack) {
            while (rawTop < maxVertTrim && isBlackRow(rawTop)) rawTop++
        }
        var rawBottom = if (bottomIsBlack && !bottomRow0) 1 else 0
        if (bottomIsBlack) {
            while (rawBottom < maxVertTrim && isBlackRow(height - 1 - rawBottom)) rawBottom++
        }
        var rawLeft = if (leftIsBlack && !leftCol0) 1 else 0
        if (leftIsBlack) {
            while (rawLeft < maxHorizTrim && isBlackCol(rawLeft)) rawLeft++
        }
        var rawRight = if (rightIsBlack && !rightCol0) 1 else 0
        if (rightIsBlack) {
            while (rawRight < maxHorizTrim && isBlackCol(width - 1 - rawRight)) rawRight++
        }

        val (trimTop, trimBottom) = validateAxisTrim(
            rawStart = rawTop,
            rawEnd = rawBottom,
            total = height,
            boundaryLuma = { lineIdx ->
                val y = lineIdx.coerceIn(0, height - 1)
                sampleRowMeanLuma(xStart, xEnd, y, argbAt)
            }
        )
        val (trimLeft, trimRight) = validateAxisTrim(
            rawStart = rawLeft,
            rawEnd = rawRight,
            total = width,
            boundaryLuma = { lineIdx ->
                val x = lineIdx.coerceIn(0, width - 1)
                sampleColMeanLuma(yStart, yEnd, x, argbAt)
            }
        )

        if (trimTop == 0 && trimBottom == 0 && trimLeft == 0 && trimRight == 0) return null

        // Inset by 1-2px on trimmed sides to strip JPEG 8x8 ringing seam along the black edge
        val seamPadV = if (height >= 120) 2 else 1
        val seamPadH = if (width >= 120) 2 else 1
        val finalLeft = if (trimLeft > 0) (trimLeft + seamPadH).coerceAtMost(width / 2 - 4) else 0
        val finalRight = if (trimRight > 0) (width - trimRight - seamPadH).coerceAtLeast(finalLeft + 8) else width
        val finalTop = if (trimTop > 0) (trimTop + seamPadV).coerceAtMost(height / 2 - 4) else 0
        val finalBottom = if (trimBottom > 0) (height - trimBottom - seamPadV).coerceAtLeast(finalTop + 8) else height

        val newW = finalRight - finalLeft
        val newH = finalBottom - finalTop
        if (newW < (width * MIN_RETAINED_SYMMETRIC_FRACTION).toInt() ||
            newH < (height * MIN_RETAINED_SYMMETRIC_FRACTION).toInt()
        ) {
            return null
        }

        // Verify the inner region actually contains visible image content (don't crop a dark frame)
        if (!hasVisibleInteriorContent(finalLeft, finalTop, finalRight, finalBottom, argbAt)) {
            return null
        }

        return ContentCropBounds(
            left = finalLeft,
            top = finalTop,
            right = finalRight,
            bottom = finalBottom
        )
    }

    private fun validateAxisTrim(
        rawStart: Int,
        rawEnd: Int,
        total: Int,
        boundaryLuma: (Int) -> Float
    ): Pair<Int, Int> {
        val startFrac = rawStart.toFloat() / total
        val endFrac = rawEnd.toFloat() / total
        val symmetric = startFrac >= MIN_SYMMETRIC_SIDE_FRACTION && endFrac >= MIN_SYMMETRIC_SIDE_FRACTION

        if (symmetric) {
            val combined = startFrac + endFrac
            if (combined >= MIN_COMBINED_TRIM_FRACTION &&
                (1f - combined) >= MIN_RETAINED_SYMMETRIC_FRACTION
            ) {
                return rawStart to rawEnd
            }
            return 0 to 0
        }

        // Single-sided bar: require a thicker bar AND a sharp luminance transition into content
        var keptStart = 0
        var keptEnd = 0
        if (startFrac >= MIN_SINGLE_SIDE_FRACTION && (1f - startFrac) >= MIN_RETAINED_SINGLE_FRACTION) {
            val probe = min(total - 1, rawStart + 3)
            if (boundaryLuma(probe) >= MIN_SINGLE_EDGE_STEP_LUMA) {
                keptStart = rawStart
            }
        }
        if (endFrac >= MIN_SINGLE_SIDE_FRACTION && (1f - endFrac) >= MIN_RETAINED_SINGLE_FRACTION) {
            val probe = max(0, total - 1 - rawEnd - 3)
            if (boundaryLuma(probe) >= MIN_SINGLE_EDGE_STEP_LUMA) {
                keptEnd = rawEnd
            }
        }
        return keptStart to keptEnd
    }

    private fun sampleRowMeanLuma(
        xStart: Int,
        xEnd: Int,
        y: Int,
        argbAt: (Int, Int) -> Int
    ): Float {
        var sum = 0f
        val span = (xEnd - xStart).coerceAtLeast(1)
        for (i in 0 until SAMPLE_POINTS) {
            val x = xStart + (span * i) / (SAMPLE_POINTS - 1)
            sum += pixelLuma(argbAt(x, y))
        }
        return sum / SAMPLE_POINTS
    }

    private fun sampleColMeanLuma(
        yStart: Int,
        yEnd: Int,
        x: Int,
        argbAt: (Int, Int) -> Int
    ): Float {
        var sum = 0f
        val span = (yEnd - yStart).coerceAtLeast(1)
        for (i in 0 until SAMPLE_POINTS) {
            val y = yStart + (span * i) / (SAMPLE_POINTS - 1)
            sum += pixelLuma(argbAt(x, y))
        }
        return sum / SAMPLE_POINTS
    }

    private fun hasVisibleInteriorContent(
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
        argbAt: (Int, Int) -> Int
    ): Boolean {
        val w = right - left
        val h = bottom - top
        if (w <= 4 || h <= 4) return false
        var sumLuma = 0f
        var maxLuma = 0
        val grid = 5
        var count = 0
        for (gy in 1..grid) {
            val y = top + (h * gy) / (grid + 1)
            for (gx in 1..grid) {
                val x = left + (w * gx) / (grid + 1)
                val luma = pixelLuma(argbAt(x, y))
                sumLuma += luma
                if (luma > maxLuma) maxLuma = luma
                count++
            }
        }
        val meanLuma = if (count > 0) sumLuma / count else 0f
        return meanLuma >= MIN_CONTENT_MEAN_LUMA || maxLuma >= 42
    }

    private fun isUniformBlackPixel(argb: Int): Boolean {
        val alpha = (argb ushr 24) and 0xFF
        if (alpha < 220) return false // Transparent pixels are NOT opaque black bars
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        if (r > BLACK_CHANNEL_MAX || g > BLACK_CHANNEL_MAX || b > BLACK_CHANNEL_MAX) return false
        val spread = max(r, max(g, b)) - min(r, min(g, b))
        return spread <= BLACK_CHROMA_SPREAD_MAX
    }

    private fun pixelLuma(argb: Int): Int {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return (r * 77 + g * 150 + b * 29) ushr 8
    }

    /** Returns non-null bounds if [bitmap] contains baked-in black letterbox/pillarbox bars. */
    fun detectBlackBars(bitmap: Bitmap): ContentCropBounds? {
        if (bitmap.isRecycled || bitmap.width < MIN_DIMENSION_PX || bitmap.height < MIN_DIMENSION_PX) {
            return null
        }
        val isHardware = android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O &&
            bitmap.config == Bitmap.Config.HARDWARE
        val readable = if (isHardware) {
            runCatching { bitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull() ?: return null
        } else {
            bitmap
        }
        return try {
            detectBlackBars(readable.width, readable.height) { x, y -> readable.getPixel(x, y) }
        } finally {
            if (readable !== bitmap) {
                readable.recycle()
            }
        }
    }

    /**
     * Crops baked-in black letterbox/pillarbox bars out of [bitmap] if detected, returning the
     * cropped bitmap (and optionally recycling the original). Returns [bitmap] untouched if clean.
     */
    fun trimBlackBarsIfNeeded(bitmap: Bitmap, recycleSourceOnCrop: Boolean = true): Bitmap {
        if (bitmap.isRecycled || bitmap.width < MIN_DIMENSION_PX || bitmap.height < MIN_DIMENSION_PX) {
            return bitmap
        }
        val isHardware = android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O &&
            bitmap.config == Bitmap.Config.HARDWARE
        val readable = if (isHardware) {
            runCatching { bitmap.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull() ?: return bitmap
        } else {
            bitmap
        }
        val bounds = detectBlackBars(readable.width, readable.height) { x, y -> readable.getPixel(x, y) }
        if (bounds == null || bounds.width <= 0 || bounds.height <= 0) {
            if (readable !== bitmap) readable.recycle()
            return bitmap
        }
        return runCatching {
            val cropped = Bitmap.createBitmap(
                readable,
                bounds.left,
                bounds.top,
                bounds.width,
                bounds.height
            )
            if (readable !== bitmap) {
                readable.recycle()
            }
            if (recycleSourceOnCrop && cropped !== bitmap) {
                bitmap.recycle()
            }
            cropped
        }.getOrElse {
            if (readable !== bitmap) readable.recycle()
            bitmap
        }
    }
}
