package com.luminagallery.drive.data.repository.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Pure-Kotlin pixel math for AI Creative Studio features (Subject Cutout / Sticker Maker powered
 * by U2-Net-P, and Depth Portrait Blur / Tap-to-Refocus / Color Pop powered by Depth Anything V2).
 * Android-free so every optical curve, dilation, and bounds calculation is JVM unit-tested.
 */
internal object AiCreativeMath {

    fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        if (edge1 <= edge0) return if (x >= edge1) 1f else 0f
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    /** Bilinear upsampling of a normalized `[0..1]` float map at continuous `(u, v)` in `[0..1]`. */
    fun bilinearSample(
        map: FloatArray,
        mw: Int,
        mh: Int,
        u: Float,
        v: Float
    ): Float {
        if (mw <= 0 || mh <= 0 || map.size < mw * mh) return 0f
        val fx = (u.coerceIn(0f, 1f) * (mw - 1))
        val fy = (v.coerceIn(0f, 1f) * (mh - 1))
        val x0 = fx.toInt().coerceIn(0, mw - 1)
        val y0 = fy.toInt().coerceIn(0, mh - 1)
        val x1 = (x0 + 1).coerceAtMost(mw - 1)
        val y1 = (y0 + 1).coerceAtMost(mh - 1)
        val tx = fx - x0
        val ty = fy - y0
        val v00 = map[y0 * mw + x0]
        val v10 = map[y0 * mw + x1]
        val v01 = map[y1 * mw + x0]
        val v11 = map[y1 * mw + x1]
        val top = v00 + (v10 - v00) * tx
        val bot = v01 + (v11 - v01) * tx
        return (top + (bot - top) * ty).coerceIn(0f, 1f)
    }

    /** Crisp smoothstep foreground alpha (`0..255`) from a normalized `[0..1]` U2-Net-P saliency value. */
    fun computeCutoutAlpha(saliency: Float): Int =
        (smoothstep(0.24f, 0.58f, saliency) * 255f).roundToInt().coerceIn(0, 255)

    /**
     * Optical circle-of-confusion blur weight (`0f` = razor-sharp in-focus plane, `1f` = full bokeh)
     * given pixel relative depth and user-selected focus plane depth (`[0..1]`).
     */
    fun computeOutOfFocusWeight(
        pixelDepth: Float,
        focusDepth: Float,
        focalBand: Float = 0.14f,
        falloffSpan: Float = 0.34f
    ): Float {
        val dist = abs(pixelDepth - focusDepth)
        return smoothstep(focalBand, focalBand + falloffSpan, dist)
    }

    /**
     * Separable 1D-horizontal + 1D-vertical sliding-window dilation (`O(W*H)` independent of radius!)
     * producing a clean die-cut white sticker border mask (`0..255`) around the lifted subject.
     */
    fun dilateAlphaMask(
        alpha: IntArray,
        width: Int,
        height: Int,
        radius: Int
    ): IntArray {
        if (radius <= 0 || width <= 0 || height <= 0 || alpha.size < width * height) {
            return alpha.copyOf()
        }
        val horiz = IntArray(width * height)
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                var mx = 0
                val x0 = (x - radius).coerceAtLeast(0)
                val x1 = (x + radius).coerceAtMost(width - 1)
                for (k in x0..x1) {
                    val v = alpha[row + k]
                    if (v > mx) {
                        mx = v
                        if (mx == 255) break
                    }
                }
                horiz[row + x] = mx
            }
        }
        val out = IntArray(width * height)
        for (x in 0 until width) {
            for (y in 0 until height) {
                var mx = 0
                val y0 = (y - radius).coerceAtLeast(0)
                val y1 = (y + radius).coerceAtMost(height - 1)
                for (k in y0..y1) {
                    val v = horiz[k * width + x]
                    if (v > mx) {
                        mx = v
                        if (mx == 255) break
                    }
                }
                out[y * width + x] = mx
            }
        }
        return out
    }

    data class PixelBounds(val left: Int, val top: Int, val right: Int, val bottom: Int) {
        val width: Int get() = (right - left).coerceAtLeast(0)
        val height: Int get() = (bottom - top).coerceAtLeast(0)
    }

    /** Tight bounding box around pixels with `alpha >= minAlpha`, expanded safely by [paddingPx]. */
    fun computeNonTransparentBounds(
        alpha: IntArray,
        width: Int,
        height: Int,
        minAlpha: Int = 24,
        paddingPx: Int = 16
    ): PixelBounds? {
        if (width <= 0 || height <= 0 || alpha.size < width * height) return null
        var minX = width
        var minY = height
        var maxX = -1
        var maxY = -1
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                if (alpha[row + x] >= minAlpha) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        if (maxX < minX || maxY < minY) return null
        return PixelBounds(
            left = (minX - paddingPx).coerceAtLeast(0),
            top = (minY - paddingPx).coerceAtLeast(0),
            right = (maxX + 1 + paddingPx).coerceAtMost(width),
            bottom = (maxY + 1 + paddingPx).coerceAtMost(height)
        )
    }
}

/**
 * Android Bitmap renderers for AI Subject Cutout / Sticker Maker (`U2-Net-P`) and
 * AI Depth Portrait Blur / Tap-to-Refocus / Color Pop (`Depth Anything V2`).
 */
internal object AiCreativeBitmapRenderer {

    /**
     * Lifts the foreground subject off its background using a normalized U2-Net-P [saliency] map,
     * returning a tightly cropped transparent `ARGB_8888` PNG-ready bitmap with an optional crisp
     * die-cut white sticker outline. Returns `null` if no clear subject exists in the photo.
     */
    fun renderSubjectCutout(
        source: Bitmap,
        saliency: SubjectSaliencyEngine.SaliencyMap,
        addStickerOutline: Boolean = false
    ): Bitmap? {
        if (saliency.hasNoForegroundSubject || source.width < 16 || source.height < 16) return null
        val w = source.width
        val h = source.height
        val srcPixels = IntArray(w * h)
        source.getPixels(srcPixels, 0, w, 0, 0, w, h)

        val alpha = IntArray(w * h)
        val invW = 1f / (w - 1).coerceAtLeast(1)
        val invH = 1f / (h - 1).coerceAtLeast(1)
        var fgCount = 0
        for (y in 0 until h) {
            val v = y * invH
            val row = y * w
            for (x in 0 until w) {
                val sal = AiCreativeMath.bilinearSample(
                    map = saliency.values,
                    mw = saliency.width,
                    mh = saliency.height,
                    u = x * invW,
                    v = v
                )
                val a = AiCreativeMath.computeCutoutAlpha(sal)
                alpha[row + x] = a
                if (a >= 128) fgCount++
            }
        }
        val fgFrac = fgCount.toFloat() / (w * h).coerceAtLeast(1)
        if (fgFrac < 0.008f || fgFrac > 0.98f) return null

        val outlineRadius = if (addStickerOutline) (minOf(w, h) * 0.016f).roundToInt().coerceIn(5, 18) else 0
        val borderMask = if (outlineRadius > 0) AiCreativeMath.dilateAlphaMask(alpha, w, h, outlineRadius) else null
        val pad = (outlineRadius + 18).coerceAtLeast(18)
        val bounds = AiCreativeMath.computeNonTransparentBounds(
            alpha = borderMask ?: alpha,
            width = w,
            height = h,
            minAlpha = 24,
            paddingPx = pad
        ) ?: return null
        val cw = bounds.width
        val ch = bounds.height
        if (cw < 12 || ch < 12) return null

        val outPixels = IntArray(cw * ch)
        for (dy in 0 until ch) {
            val sy = bounds.top + dy
            val srcRow = sy * w
            val dstRow = dy * cw
            for (dx in 0 until cw) {
                val sx = bounds.left + dx
                val idx = srcRow + sx
                val fgA = alpha[idx]
                val px = srcPixels[idx]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                if (borderMask != null) {
                    val outA = borderMask[idx]
                    if (outA <= 0) {
                        outPixels[dstRow + dx] = 0
                    } else if (fgA >= 250) {
                        outPixels[dstRow + dx] = (255 shl 24) or (r shl 16) or (g shl 8) or b
                    } else {
                        // Porter-Duff source-over: subject RGB over solid crisp white sticker outline
                        val fgFracPx = fgA / 255f
                        val br = (r * fgFracPx + 252f * (1f - fgFracPx)).roundToInt().coerceIn(0, 255)
                        val bg = (g * fgFracPx + 252f * (1f - fgFracPx)).roundToInt().coerceIn(0, 255)
                        val bb = (b * fgFracPx + 252f * (1f - fgFracPx)).roundToInt().coerceIn(0, 255)
                        outPixels[dstRow + dx] = (outA shl 24) or (br shl 16) or (bg shl 8) or bb
                    }
                } else {
                    outPixels[dstRow + dx] = if (fgA <= 0) 0 else (fgA shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }
        return Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, cw, 0, 0, cw, ch)
        }
    }

    /**
     * Applies DSLR-style Depth Portrait Blur (tap-to-refocus bokeh) and/or **Color Pop**
     * (desaturating out-of-focus background while keeping the in-focus subject in vibrant color)
     * powered by Depth Anything V2! Runs cleanly on both live editor previews and full-res exports.
     */
    fun renderDepthPortraitEffect(
        source: Bitmap,
        depth: DepthSubjectEngine.DepthMap,
        focusNormX: Float,
        focusNormY: Float,
        blurStrength: Float,
        colorPopStrength: Float
    ): Bitmap {
        val blurAmt = blurStrength.coerceIn(0f, 1f)
        val popAmt = colorPopStrength.coerceIn(0f, 1f)
        if (blurAmt <= 0.005f && popAmt <= 0.005f) {
            return source.copy(Bitmap.Config.ARGB_8888, false)
        }
        val w = source.width
        val h = source.height
        val srcPixels = IntArray(w * h)
        source.getPixels(srcPixels, 0, w, 0, 0, w, h)

        val focusDepth = AiCreativeMath.bilinearSample(
            map = depth.values,
            mw = depth.width,
            mh = depth.height,
            u = focusNormX,
            v = focusNormY
        )

        // Generate creamy blurred background at 1/2 scale (2-pass separable box blur = smooth Gaussian)
        val blurredPixels: IntArray? = if (blurAmt > 0.005f) {
            val bw = (w / 2).coerceAtLeast(32)
            val bh = (h / 2).coerceAtLeast(32)
            val small = Bitmap.createScaledBitmap(source, bw, bh, true)
            val sPx = IntArray(bw * bh)
            small.getPixels(sPx, 0, bw, 0, 0, bw, bh)
            small.recycle()
            val radius = ((minOf(bw, bh) * 0.036f * blurAmt).roundToInt()).coerceIn(2, 26)
            fastBoxBlurInPlace(sPx, bw, bh, radius)
            fastBoxBlurInPlace(sPx, bw, bh, (radius * 0.75f).roundToInt().coerceAtLeast(2))
            val upSmall = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).apply {
                setPixels(sPx, 0, bw, 0, 0, bw, bh)
            }
            val upFull = Bitmap.createScaledBitmap(upSmall, w, h, true)
            upSmall.recycle()
            val fullBlur = IntArray(w * h)
            upFull.getPixels(fullBlur, 0, w, 0, 0, w, h)
            upFull.recycle()
            fullBlur
        } else null

        val outPixels = IntArray(w * h)
        val invW = 1f / (w - 1).coerceAtLeast(1)
        val invH = 1f / (h - 1).coerceAtLeast(1)
        for (y in 0 until h) {
            val v = y * invH
            val row = y * w
            for (x in 0 until w) {
                val idx = row + x
                val pxDepth = AiCreativeMath.bilinearSample(
                    map = depth.values,
                    mw = depth.width,
                    mh = depth.height,
                    u = x * invW,
                    v = v
                )
                val bgWeight = AiCreativeMath.computeOutOfFocusWeight(
                    pixelDepth = pxDepth,
                    focusDepth = focusDepth
                )
                val sp = srcPixels[idx]
                val a = (sp ushr 24) and 0xFF
                var r = ((sp ushr 16) and 0xFF).toFloat()
                var g = ((sp ushr 8) and 0xFF).toFloat()
                var b = (sp and 0xFF).toFloat()

                if (blurredPixels != null && bgWeight > 0.005f) {
                    val bp = blurredPixels[idx]
                    val br = ((bp ushr 16) and 0xFF).toFloat()
                    val bg = ((bp ushr 8) and 0xFF).toFloat()
                    val bb = (bp and 0xFF).toFloat()
                    val t = bgWeight
                    r += (br - r) * t
                    g += (bg - g) * t
                    b += (bb - b) * t
                }
                if (popAmt > 0.005f && bgWeight > 0.005f) {
                    val luma = 0.299f * r + 0.587f * g + 0.114f * b
                    val desat = (bgWeight * popAmt).coerceIn(0f, 1f)
                    r += (luma - r) * desat
                    g += (luma - g) * desat
                    b += (luma - b) * desat
                }
                outPixels[idx] = (a shl 24) or
                    (r.roundToInt().coerceIn(0, 255) shl 16) or
                    (g.roundToInt().coerceIn(0, 255) shl 8) or
                    b.roundToInt().coerceIn(0, 255)
            }
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, w, 0, 0, w, h)
        }
    }

    /** O(W*H) separable sliding-sum RGB box blur independent of [radius]. */
    private fun fastBoxBlurInPlace(pixels: IntArray, w: Int, h: Int, radius: Int) {
        if (radius <= 0 || w < 2 || h < 2) return
        val temp = IntArray(w * h)
        val span = radius * 2 + 1
        for (y in 0 until h) {
            val row = y * w
            var rSum = 0
            var gSum = 0
            var bSum = 0
            for (k in -radius..radius) {
                val px = pixels[row + k.coerceIn(0, w - 1)]
                rSum += (px ushr 16) and 0xFF
                gSum += (px ushr 8) and 0xFF
                bSum += px and 0xFF
            }
            for (x in 0 until w) {
                temp[row + x] = (0xFF shl 24) or ((rSum / span) shl 16) or ((gSum / span) shl 8) or (bSum / span)
                val outPx = pixels[row + (x - radius).coerceIn(0, w - 1)]
                val inPx = pixels[row + (x + radius + 1).coerceIn(0, w - 1)]
                rSum += ((inPx ushr 16) and 0xFF) - ((outPx ushr 16) and 0xFF)
                gSum += ((inPx ushr 8) and 0xFF) - ((outPx ushr 8) and 0xFF)
                bSum += (inPx and 0xFF) - (outPx and 0xFF)
            }
        }
        for (x in 0 until w) {
            var rSum = 0
            var gSum = 0
            var bSum = 0
            for (k in -radius..radius) {
                val px = temp[k.coerceIn(0, h - 1) * w + x]
                rSum += (px ushr 16) and 0xFF
                gSum += (px ushr 8) and 0xFF
                bSum += px and 0xFF
            }
            for (y in 0 until h) {
                pixels[y * w + x] = (0xFF shl 24) or ((rSum / span) shl 16) or ((gSum / span) shl 8) or (bSum / span)
                val outPx = temp[(y - radius).coerceIn(0, h - 1) * w + x]
                val inPx = temp[(y + radius + 1).coerceIn(0, h - 1) * w + x]
                rSum += ((inPx ushr 16) and 0xFF) - ((outPx ushr 16) and 0xFF)
                gSum += ((inPx ushr 8) and 0xFF) - ((outPx ushr 8) and 0xFF)
                bSum += (inPx and 0xFF) - (outPx and 0xFF)
            }
        }
    }
}
