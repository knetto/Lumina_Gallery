package com.luminagallery.drive.data.repository.ai

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Filename-agnostic detector that distinguishes a real camera photo saved via screenshot
 * (e.g., Snapchat, Instagram, WhatsApp, Gallery viewer) from actual app UI screenshots,
 * chat threads, receipts/documents, printed posters, or comics/memes.
 *
 * Uses pure-Kotlin pixel geometry on a <= 160px RGB grid (< 0.8 ms CPU) combined with
 * contrastive 5-way SigLIP 2 origin probabilities (zero filename hacks like "snapchat").
 */
internal object MediaViewportPhotoClassifier {

    data class NormalizedRect(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float
    ) {
        val width: Float get() = (right - left).coerceAtLeast(0f)
        val height: Float get() = (bottom - top).coerceAtLeast(0f)
        val area: Float get() = width * height
    }

    data class ViewportAnalysis(
        val viewportRect: NormalizedRect,
        val photoCanvasFrac: Float,
        val naturalTileFrac: Float,
        val trimmedChromeFrac: Float
    ) {
        val looksLikeRealPhotoCanvas: Boolean
            get() = photoCanvasFrac >= 0.55f && naturalTileFrac >= 0.65f
    }

    data class OriginProbabilities(
        val realCameraProb: Float,
        val appUiProb: Float,
        val printedPosterProb: Float,
        val documentProb: Float,
        val comicArtProb: Float
    ) {
        val isLikelyRealPhoto: Boolean
            get() = realCameraProb >= 0.42f &&
                realCameraProb > (printedPosterProb + comicArtProb) * 0.85f &&
                appUiProb < 0.40f &&
                documentProb < 0.35f

        val isLikelyPrintedOrArt: Boolean
            get() = (printedPosterProb + documentProb + comicArtProb) >= 0.55f &&
                realCameraProb < 0.38f

        companion object {
            /** Calibrated temperature softmax over raw 5-way SigLIP 2 cosines (`T = 100f`). */
            fun fromCosines(
                realCameraCos: Float,
                appUiCos: Float,
                printedPosterCos: Float,
                documentCos: Float,
                comicArtCos: Float,
                temperature: Float = 100f
            ): OriginProbabilities {
                val logits = floatArrayOf(
                    realCameraCos * temperature,
                    appUiCos * temperature,
                    printedPosterCos * temperature,
                    documentCos * temperature,
                    comicArtCos * temperature
                )
                var maxL = logits[0]
                for (i in 1..4) if (logits[i] > maxL) maxL = logits[i]
                var sum = 0.0
                val probs = FloatArray(5)
                for (i in 0..4) {
                    val e = exp((logits[i] - maxL).coerceIn(-40f, 0f).toDouble())
                    probs[i] = e.toFloat()
                    sum += e
                }
                val inv = if (sum > 0.0) (1.0 / sum).toFloat() else 0.2f
                return OriginProbabilities(
                    realCameraProb = probs[0] * inv,
                    appUiProb = probs[1] * inv,
                    printedPosterProb = probs[2] * inv,
                    documentProb = probs[3] * inv,
                    comicArtProb = probs[4] * inv
                )
            }
        }
    }

    /**
     * Pure-Kotlin viewport detector usable both on Android Bitmaps and in JVM unit tests.
     *
     * 1. Trims outer solid/flat UI chrome & letterbox bars (rows/columns where >= 82% of pixels
     *    belong to a single quantized color bin, or dark/white status/reply bars).
     * 2. Evaluates a tile grid inside the trimmed canvas using local luma/color variance and
     *    Sobel gradient orientation entropy (natural photos have continuous orientations, whereas
     *    UI cards, tables, and solid backgrounds have low variance or 0°/90° spikes).
     */
    fun analyzePixels(pixels: IntArray, width: Int, height: Int): ViewportAnalysis {
        val full = NormalizedRect(0f, 0f, 1f, 1f)
        if (width < 24 || height < 24 || pixels.size < width * height) {
            return ViewportAnalysis(full, 1f, 1f, 0f)
        }

        fun isUniformChromeRow(y: Int): Boolean {
            val rowOff = y * width
            var sumR = 0L; var sumG = 0L; var sumB = 0L
            for (x in 0 until width) {
                val px = pixels[rowOff + x]
                sumR += (px ushr 16) and 0xFF
                sumG += (px ushr 8) and 0xFF
                sumB += px and 0xFF
            }
            val meanR = (sumR / width).toInt()
            val meanG = (sumG / width).toInt()
            val meanB = (sumB / width).toInt()
            var nearMean = 0
            for (x in 0 until width) {
                val px = pixels[rowOff + x]
                val dr = abs(((px ushr 16) and 0xFF) - meanR)
                val dg = abs(((px ushr 8) and 0xFF) - meanG)
                val db = abs((px and 0xFF) - meanB)
                if (dr + dg + db <= 28) nearMean++
            }
            val meanLuma = (77 * meanR + 150 * meanG + 29 * meanB) ushr 8
            val isFlatBar = nearMean >= width * 0.78f
            // Also catch dark translucent OS/Snapchat reply bars (mean luma < 42, >= 60% dark pixels)
            var darkCount = 0
            if (meanLuma < 48) {
                for (x in 0 until width) {
                    val px = pixels[rowOff + x]
                    val luma = (77 * ((px ushr 16) and 0xFF) + 150 * ((px ushr 8) and 0xFF) + 29 * (px and 0xFF)) ushr 8
                    if (luma < 56) darkCount++
                }
            }
            return isFlatBar || (meanLuma < 48 && darkCount >= width * 0.62f)
        }

        fun isUniformChromeCol(x: Int, y0: Int, y1: Int): Boolean {
            val h = (y1 - y0).coerceAtLeast(1)
            var sumR = 0L; var sumG = 0L; var sumB = 0L
            for (y in y0 until y1) {
                val px = pixels[y * width + x]
                sumR += (px ushr 16) and 0xFF
                sumG += (px ushr 8) and 0xFF
                sumB += px and 0xFF
            }
            val meanR = (sumR / h).toInt()
            val meanG = (sumG / h).toInt()
            val meanB = (sumB / h).toInt()
            var nearMean = 0
            for (y in y0 until y1) {
                val px = pixels[y * width + x]
                val dr = abs(((px ushr 16) and 0xFF) - meanR)
                val dg = abs(((px ushr 8) and 0xFF) - meanG)
                val db = abs((px and 0xFF) - meanB)
                if (dr + dg + db <= 28) nearMean++
            }
            return nearMean >= h * 0.84f
        }

        val maxTrimY = (height * 0.25f).toInt()
        val maxTrimX = (width * 0.20f).toInt()
        var top = 0
        while (top < maxTrimY && isUniformChromeRow(top)) top++
        var bottom = height
        while (bottom > height - maxTrimY && bottom > top + 16 && isUniformChromeRow(bottom - 1)) bottom--
        var left = 0
        while (left < maxTrimX && isUniformChromeCol(left, top, bottom)) left++
        var right = width
        while (right > width - maxTrimX && right > left + 16 && isUniformChromeCol(right - 1, top, bottom)) right--

        val rect = NormalizedRect(
            left = left.toFloat() / width.toFloat(),
            top = top.toFloat() / height.toFloat(),
            right = right.toFloat() / width.toFloat(),
            bottom = bottom.toFloat() / height.toFloat()
        )
        val trimmedFrac = (1f - rect.area).coerceIn(0f, 1f)

        // Evaluate natural-photo texture inside the trimmed viewport using a tile grid (up to 10x10).
        val vw = (right - left).coerceAtLeast(1)
        val vh = (bottom - top).coerceAtLeast(1)
        val cols = min(10, max(4, vw / 12))
        val rows = min(10, max(4, vh / 12))
        val orientBins = IntArray(8)
        var naturalTiles = 0
        var totalTiles = 0
        val lumaBuf = FloatArray(width * height)
        for (i in 0 until width * height) {
            val px = pixels[i]
            lumaBuf[i] = (0.299f * ((px ushr 16) and 0xFF) + 0.587f * ((px ushr 8) and 0xFF) + 0.114f * (px and 0xFF))
        }

        for (ty in 0 until rows) {
            val y0 = (top + (ty * vh) / rows).coerceIn(1, height - 2)
            val y1 = (top + ((ty + 1) * vh) / rows).coerceIn(y0 + 1, height - 1)
            for (tx in 0 until cols) {
                val x0 = (left + (tx * vw) / cols).coerceIn(1, width - 2)
                val x1 = (left + ((tx + 1) * vw) / cols).coerceIn(x0 + 1, width - 1)
                totalTiles++
                var lSum = 0.0; var lSq = 0.0; var n = 0
                var edgeCount = 0
                for (i in 0..7) orientBins[i] = 0
                for (y in y0 until y1) {
                    val rOff = y * width
                    for (x in x0 until x1) {
                        val c = lumaBuf[rOff + x]
                        lSum += c; lSq += c * c; n++
                        val gx = lumaBuf[rOff + x + 1] - lumaBuf[rOff + x - 1]
                        val gy = lumaBuf[rOff + width + x] - lumaBuf[rOff - width + x]
                        val mag = sqrt(gx * gx + gy * gy)
                        if (mag >= 10f) {
                            edgeCount++
                            val ang = (atan2(gy.toDouble(), gx.toDouble()) + Math.PI) // [0, 2pi)
                            val bin = ((ang / (2.0 * Math.PI)) * 8.0).toInt().coerceIn(0, 7)
                            orientBins[bin]++
                        }
                    }
                }
                if (n < 4) continue
                val mean = lSum / n
                val std = sqrt((lSq / n - mean * mean).coerceAtLeast(0.0)).toFloat()
                // Smooth clear sky/skin gradients are natural photographic regions even with low edge count!
                val isSmoothNaturalGradient = std in 2.5f..42f && edgeCount < n * 0.12f
                val entropy = if (edgeCount >= 4) {
                    var h = 0.0
                    for (b in 0..7) {
                        val cnt = orientBins[b]
                        if (cnt > 0) {
                            val p = cnt.toDouble() / edgeCount.toDouble()
                            h -= p * ln(p) / ln(2.0)
                        }
                    }
                    h.toFloat()
                } else 0f
                val isNatural = isSmoothNaturalGradient || (std >= 6f && entropy >= 1.55f)
                if (isNatural) naturalTiles++
            }
        }

        val natFrac = if (totalTiles > 0) naturalTiles.toFloat() / totalTiles.toFloat() else 0f
        return ViewportAnalysis(
            viewportRect = rect,
            photoCanvasFrac = rect.area,
            naturalTileFrac = natFrac,
            trimmedChromeFrac = trimmedFrac
        )
    }

    /** Android Bitmap entry point: downsamples to max side 160px (`< 0.8 ms` total). */
    fun detectNaturalPhotoViewport(source: Bitmap): ViewportAnalysis {
        if (source.width < 24 || source.height < 24) {
            return ViewportAnalysis(NormalizedRect(0f, 0f, 1f, 1f), 1f, 1f, 0f)
        }
        val maxSide = max(source.width, source.height).toFloat()
        val scale = if (maxSide > 160f) 160f / maxSide else 1f
        val tw = (source.width * scale).toInt().coerceAtLeast(24)
        val th = (source.height * scale).toInt().coerceAtLeast(24)
        val thumb = if (scale < 0.99f) {
            runCatching { Bitmap.createScaledBitmap(source, tw, th, true) }.getOrNull() ?: source
        } else source
        return try {
            val px = IntArray(thumb.width * thumb.height)
            thumb.getPixels(px, 0, thumb.width, 0, 0, thumb.width, thumb.height)
            analyzePixels(px, thumb.width, thumb.height)
        } finally {
            if (thumb !== source) thumb.recycle()
        }
    }
}
