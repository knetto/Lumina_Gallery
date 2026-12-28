package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal val CURVE_LINEAR: List<CurveNode> = DEFAULT_CURVE_NODES
internal val CURVE_MEDIUM_S: List<CurveNode> = listOf(
    CurveNode(0f, 0f),
    CurveNode(0.25f, 0.21f),
    CurveNode(0.75f, 0.79f),
    CurveNode(1f, 1f)
)
internal val CURVE_STRONG_S: List<CurveNode> = listOf(
    CurveNode(0f, 0f),
    CurveNode(0.22f, 0.15f),
    CurveNode(0.50f, 0.50f),
    CurveNode(0.78f, 0.85f),
    CurveNode(1f, 1f)
)
internal val CURVE_MATTE_FADE: List<CurveNode> = listOf(
    CurveNode(0f, 0.08f),
    CurveNode(0.28f, 0.26f),
    CurveNode(0.75f, 0.77f),
    CurveNode(1f, 0.94f)
)

/**
 * Fritsch-Carlson monotone cubic Hermite spline evaluator.
 * Guarantees smooth tone curves with zero overshoot or midtone inversion.
 */
private class MonotoneCurveSpline(rawNodes: List<CurveNode>) {
    private val xs: FloatArray
    private val ys: FloatArray
    private val tangents: FloatArray

    init {
        val sorted = rawNodes
            .map { CurveNode(it.x.coerceIn(0f, 1f), it.y.coerceIn(0f, 1f)) }
            .sortedBy { it.x }

        val cleaned = ArrayList<CurveNode>(sorted.size + 2)
        for (node in sorted) {
            val prev = cleaned.lastOrNull()
            if (prev == null || node.x - prev.x > 0.01f) {
                cleaned.add(node)
            } else {
                cleaned[cleaned.lastIndex] = node
            }
        }
        if (cleaned.isEmpty()) {
            cleaned.add(CurveNode(0f, 0f))
            cleaned.add(CurveNode(1f, 1f))
        } else {
            if (cleaned.first().x > 0.001f) {
                cleaned.add(0, CurveNode(0f, cleaned.first().y))
            }
            if (cleaned.last().x < 0.999f) {
                cleaned.add(CurveNode(1f, cleaned.last().y))
            }
        }

        val n = cleaned.size
        xs = FloatArray(n) { cleaned[it].x }
        ys = FloatArray(n) { cleaned[it].y }
        tangents = FloatArray(n)

        if (n >= 2) {
            val dx = FloatArray(n - 1)
            val delta = FloatArray(n - 1)
            for (k in 0 until n - 1) {
                dx[k] = (xs[k + 1] - xs[k]).coerceAtLeast(1e-5f)
                delta[k] = (ys[k + 1] - ys[k]) / dx[k]
            }
            tangents[0] = delta[0]
            tangents[n - 1] = delta[n - 2]
            for (k in 1 until n - 1) {
                if (delta[k - 1] * delta[k] <= 0f) {
                    tangents[k] = 0f
                } else {
                    tangents[k] = 0.5f * (delta[k - 1] + delta[k])
                }
            }
            for (k in 0 until n - 1) {
                val d = delta[k]
                if (abs(d) < 1e-6f) {
                    tangents[k] = 0f
                    tangents[k + 1] = 0f
                } else {
                    val alpha = tangents[k] / d
                    val beta = tangents[k + 1] / d
                    val mag = alpha * alpha + beta * beta
                    if (mag > 9f) {
                        val tau = 3f / sqrt(mag)
                        tangents[k] = tau * alpha * d
                        tangents[k + 1] = tau * beta * d
                    }
                }
            }
        }
    }

    fun evaluate(x: Float): Float {
        val xc = x.coerceIn(0f, 1f)
        val n = xs.size
        if (n == 0) return xc
        if (n == 1) return ys[0]
        if (xc <= xs[0]) return ys[0]
        if (xc >= xs[n - 1]) return ys[n - 1]

        var idx = 0
        var lo = 0
        var hi = n - 2
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (xc >= xs[mid] && xc <= xs[mid + 1]) {
                idx = mid
                break
            } else if (xc < xs[mid]) {
                hi = mid - 1
            } else {
                lo = mid + 1
            }
        }

        val h = (xs[idx + 1] - xs[idx]).coerceAtLeast(1e-5f)
        val t = ((xc - xs[idx]) / h).coerceIn(0f, 1f)
        val t2 = t * t
        val t3 = t2 * t
        val h00 = 2f * t3 - 3f * t2 + 1f
        val h10 = t3 - 2f * t2 + t
        val h01 = -2f * t3 + 3f * t2
        val h11 = t3 - t2
        return (h00 * ys[idx] + h10 * h * tangents[idx] + h01 * ys[idx + 1] + h11 * h * tangents[idx + 1])
            .coerceIn(0f, 1f)
    }
}

internal fun sampleCurveValue(nodes: List<CurveNode>, x: Float): Float {
    if (ToneCurveSet.isLinearCurve(nodes)) return x.coerceIn(0f, 1f)
    return MonotoneCurveSpline(nodes).evaluate(x)
}

internal fun buildCurveLut256(nodes: List<CurveNode>): FloatArray {
    if (ToneCurveSet.isLinearCurve(nodes)) {
        return FloatArray(256) { it / 255f }
    }
    val spline = MonotoneCurveSpline(nodes)
    return FloatArray(256) { spline.evaluate(it / 255f) }
}

internal data class ImageHistogram(
    val r: FloatArray,
    val g: FloatArray,
    val b: FloatArray,
    val luma: FloatArray,
    val shadowClipped: Boolean,
    val highlightClipped: Boolean
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ImageHistogram) return false
        return shadowClipped == other.shadowClipped &&
            highlightClipped == other.highlightClipped &&
            luma.contentEquals(other.luma)
    }

    override fun hashCode(): Int {
        var res = luma.contentHashCode()
        res = 31 * res + shadowClipped.hashCode()
        res = 31 * res + highlightClipped.hashCode()
        return res
    }
}

internal fun computeHistogram(pixels: IntArray, width: Int, height: Int): ImageHistogram {
    val bins = 64
    val rRaw = IntArray(bins)
    val gRaw = IntArray(bins)
    val bRaw = IntArray(bins)
    val lRaw = IntArray(bins)
    val total = min(pixels.size, width * height)
    if (total <= 0) {
        val empty = FloatArray(bins)
        return ImageHistogram(empty, empty, empty, empty, shadowClipped = false, highlightClipped = false)
    }
    val stride = max(1, total / 36_000)
    var count = 0
    var shadowClip = 0
    var highlightClip = 0
    var i = 0
    while (i < total) {
        val c = pixels[i]
        if ((c ushr 24) >= 128) {
            val rv = (c ushr 16) and 255
            val gv = (c ushr 8) and 255
            val bv = c and 255
            val lv = ((54 * rv + 183 * gv + 19 * bv + 128) shr 8).coerceIn(0, 255)
            rRaw[rv shr 2]++
            gRaw[gv shr 2]++
            bRaw[bv shr 2]++
            lRaw[lv shr 2]++
            if (rv <= 2 && gv <= 2 && bv <= 2) shadowClip++
            if (rv >= 253 && gv >= 253 && bv >= 253) highlightClip++
            count++
        }
        i += stride
    }
    if (count == 0) {
        val empty = FloatArray(bins)
        return ImageHistogram(empty, empty, empty, empty, shadowClipped = false, highlightClipped = false)
    }

    // Use the 96th-percentile interior bin peak so solid borders/skies don't squash midtones
    val interior = ArrayList<Int>(bins * 4)
    for (bin in 2 until bins - 2) {
        interior.add(rRaw[bin])
        interior.add(gRaw[bin])
        interior.add(bRaw[bin])
        interior.add(lRaw[bin])
    }
    interior.sort()
    val interiorPeak = interior.getOrElse((interior.size * 0.96f).roundToInt().coerceIn(0, interior.lastIndex)) { 1 }
    val absolutePeak = maxOf(rRaw.max(), gRaw.max(), bRaw.max(), lRaw.max(), 1)
    val normPeak = max(interiorPeak, (absolutePeak * 0.35f).roundToInt()).coerceAtLeast(1).toFloat()

    val rNorm = FloatArray(bins) { (rRaw[it] / normPeak).coerceIn(0f, 1f) }
    val gNorm = FloatArray(bins) { (gRaw[it] / normPeak).coerceIn(0f, 1f) }
    val bNorm = FloatArray(bins) { (bRaw[it] / normPeak).coerceIn(0f, 1f) }
    val lNorm = FloatArray(bins) { (lRaw[it] / normPeak).coerceIn(0f, 1f) }

    val clipThreshold = max(1, (count * 0.005f).roundToInt())
    return ImageHistogram(
        r = rNorm,
        g = gNorm,
        b = bNorm,
        luma = lNorm,
        shadowClipped = shadowClip >= clipThreshold,
        highlightClipped = highlightClip >= clipThreshold
    )
}

internal fun suggestProAutoTone(pixels: IntArray): PhotoEditRecipe {
    if (pixels.isEmpty()) return PhotoEditRecipe()
    val hist = IntArray(256)
    val stride = max(1, pixels.size / 40_000)
    var count = 0
    var chromaSum = 0L
    var rSum = 0L
    var gSum = 0L
    var bSum = 0L
    var idx = 0
    while (idx < pixels.size) {
        val c = pixels[idx]
        if ((c ushr 24) >= 128) {
            val rv = (c ushr 16) and 255
            val gv = (c ushr 8) and 255
            val bv = c and 255
            val lv = ((54 * rv + 183 * gv + 19 * bv + 128) shr 8).coerceIn(0, 255)
            hist[lv]++
            chromaSum += maxOf(rv, gv, bv) - minOf(rv, gv, bv)
            rSum += rv
            gSum += gv
            bSum += bv
            count++
        }
        idx += stride
    }
    if (count == 0) return PhotoEditRecipe()

    fun percentile(fraction: Float): Int {
        var target = ((count - 1) * fraction).roundToInt()
        for (i in hist.indices) {
            target -= hist[i]
            if (target < 0) return i
        }
        return 255
    }

    val p05 = percentile(0.05f)
    val p25 = percentile(0.25f)
    val p50 = percentile(0.50f)
    val p95 = percentile(0.95f)
    val range = (p95 - p05).coerceAtLeast(1)

    val exposure = ((118f - p50) / 210f).coerceIn(-0.45f, 0.55f)
    val contrast = ((188f - range) / 480f).coerceIn(-0.08f, 0.24f)
    val shadows = if (p05 < 62 || p25 < 92) ((66f - p05) / 145f).coerceIn(0f, 0.42f) else 0f
    val highlights = if (p95 > 205) ((205f - p95) / 130f).coerceIn(-0.45f, 0f) else 0f
    val blacks = if (p05 > 32) ((24f - p05) / 180f).coerceIn(-0.22f, 0f) else 0f
    val whites = if (p95 < 232) ((236f - p95) / 190f).coerceIn(0f, 0.24f) else 0f
    val meanChroma = chromaSum.toFloat() / count
    val vibrance = if (meanChroma < 4f) 0f else ((52f - meanChroma) / 240f).coerceIn(0f, 0.22f)

    // Gentle white-balance cast check only when color is clearly present
    val avgR = rSum.toFloat() / count
    val avgG = gSum.toFloat() / count
    val avgB = bSum.toFloat() / count
    val avgAll = ((avgR + avgG + avgB) / 3f).coerceAtLeast(1f)
    val tempCorrection = if (meanChroma > 12f) {
        ((avgB - avgR) / avgAll * 0.18f).coerceIn(-0.12f, 0.12f)
    } else 0f
    val tintCorrection = if (meanChroma > 12f) {
        ((avgG - (avgR + avgB) * 0.5f) / avgAll * 0.16f).coerceIn(-0.08f, 0.08f)
    } else 0f

    return PhotoEditRecipe(
        exposure = exposure,
        contrast = contrast,
        highlights = highlights,
        shadows = shadows,
        whites = whites,
        blacks = blacks,
        temperature = tempCorrection,
        tint = tintCorrection,
        vibrance = vibrance
    )
}

internal object PhotoColorEngine {

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        if (edge0 == edge1) return if (x < edge0) 0f else 1f
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun clampByte(v: Float): Int = v.roundToInt().coerceIn(0, 255)

    private fun hueToRgbChannel(p: Float, q: Float, tRaw: Float): Float {
        var t = tRaw
        if (t < 0f) t += 1f
        if (t > 1f) t -= 1f
        return when {
            t < 1f / 6f -> p + (q - p) * 6f * t
            t < 0.5f -> q
            t < 2f / 3f -> p + (q - p) * (2f / 3f - t) * 6f
            else -> p
        }
    }

    fun applyToPixels(
        pixels: IntArray,
        width: Int,
        height: Int,
        recipe: PhotoEditRecipe,
        showClippingOverlay: Boolean = false,
        frame: CropRectNorm = CropRectNorm()
    ) {
        val total = min(pixels.size, width * height)
        if (total <= 0) return

        // Stage A: Optical Dehaze (dark-channel transmission or dreamy negative atmospheric veil)
        if (abs(recipe.dehaze) > 0.005f) {
            applyDehaze(pixels, width, height, recipe.dehaze)
        }

        // Stage B: Fused per-pixel color & tonal LUT core
        val hasCore = recipe.hasLightEdits || recipe.hasColorEdits ||
            recipe.hasHslEdits || recipe.hasCurveEdits ||
            recipe.hasGradeEdits || recipe.fade > 0.002f

        if (hasCore) {
            val temp = recipe.temperature.coerceIn(-1f, 1f)
            val tint = recipe.tint.coerceIn(-1f, 1f)
            var rGain = (1f + temp * 0.22f + tint * 0.08f).coerceAtLeast(0.55f)
            var gGain = (1f + temp * 0.02f - tint * 0.16f).coerceAtLeast(0.55f)
            var bGain = (1f - temp * 0.22f + tint * 0.08f).coerceAtLeast(0.55f)
            val wbLuma = (0.2126f * rGain + 0.7152f * gGain + 0.0722f * bGain).coerceAtLeast(0.1f)
            rGain /= wbLuma
            gGain /= wbLuma
            bGain /= wbLuma

            // Luminance-preserving perceptual Shadows / Highlights gain LUT
            val hasSH = abs(recipe.shadows) > 0.002f || abs(recipe.highlights) > 0.002f
            val shGainLut = if (hasSH) {
                FloatArray(256) { i ->
                    val l = i / 255f
                    val shadowMask = (1f - l) * (1f - l) * smoothstep(0.68f, 0.0f, l)
                    val highMask = l * l * smoothstep(0.32f, 1.0f, l)
                    val exponent = recipe.shadows * 1.15f * shadowMask + recipe.highlights * 1.15f * highMask
                    2f.pow(exponent)
                }
            } else null

            // Combined 1D tonal LUT: Exposure EV + Filmic Shoulder + Blacks/Whites + Contrast S-curve + Curves + Fade
            val masterCurveLut = buildCurveLut256(recipe.curves.master)
            val redCurveLut = buildCurveLut256(recipe.curves.red)
            val greenCurveLut = buildCurveLut256(recipe.curves.green)
            val blueCurveLut = buildCurveLut256(recipe.curves.blue)

            val evGain = 2f.pow(recipe.exposure.coerceIn(-2f, 2f) * 0.85f)
            val contrast = recipe.contrast.coerceIn(-1f, 1f)
            val blacks = recipe.blacks.coerceIn(-1f, 1f)
            val whites = recipe.whites.coerceIn(-1f, 1f)
            val fadeLift = recipe.fade.coerceIn(0f, 1f) * 0.14f

            fun baseToneTransform(i: Int): Float {
                var v = (i / 255f) * evGain
                if (evGain > 1f && v > 0.78f) {
                    // Filmic highlight roll-off prevents harsh digital clipping when boosting exposure
                    val shoulderK = ((evGain - 1f) * 1.4f).coerceAtMost(1.8f)
                    val excess = v - 0.78f
                    v = 0.78f + excess / (1f + shoulderK * excess)
                }
                v = v.coerceIn(0f, 1f)

                if (abs(blacks) > 0.002f) {
                    val wB = (1f - v).pow(2.4f)
                    v = (v + blacks * 0.12f * wB).coerceIn(0f, 1f)
                }
                if (abs(whites) > 0.002f) {
                    val wW = v.pow(2.2f)
                    v = (v + whites * 0.14f * wW).coerceIn(0f, 1f)
                }
                if (abs(contrast) > 0.002f) {
                    val sCurve = v * v * (3f - 2f * v)
                    v = (v + contrast * 0.65f * (sCurve - v)).coerceIn(0f, 1f)
                }
                val mIdx = (v * 255f).roundToInt().coerceIn(0, 255)
                return masterCurveLut[mIdx]
            }

            val rLut = FloatArray(256)
            val gLut = FloatArray(256)
            val bLut = FloatArray(256)
            for (i in 0..255) {
                val baseVal = baseToneTransform(i)
                val cIdx = (baseVal * 255f).roundToInt().coerceIn(0, 255)
                val rv = fadeLift + redCurveLut[cIdx] * (1f - fadeLift)
                val gv = fadeLift + greenCurveLut[cIdx] * (1f - fadeLift)
                val bv = fadeLift + blueCurveLut[cIdx] * (1f - fadeLift)
                rLut[i] = rv * 255f
                gLut[i] = gv * 255f
                bLut[i] = bv * 255f
            }

            // Precompute 8-band HSL lookup tables (360 degrees)
            val hasHsl = recipe.hasHslEdits
            val hslHueDelta = if (hasHsl) FloatArray(360) else null
            val hslSatDelta = if (hasHsl) FloatArray(360) else null
            val hslLumDelta = if (hasHsl) FloatArray(360) else null
            if (hasHsl && hslHueDelta != null && hslSatDelta != null && hslLumDelta != null) {
                val halfWidth = 42f
                for (band in HslBand.entries) {
                    val shift = recipe.hsl[band] ?: continue
                    if (shift.isZero) continue
                    for (deg in 0 until 360) {
                        var diff = abs(deg - band.centerDeg)
                        if (diff > 180f) diff = 360f - diff
                        if (diff < halfWidth) {
                            val w = 0.5f * (1f + cos(Math.PI.toFloat() * diff / halfWidth))
                            hslHueDelta[deg] += w * shift.hue * 36f
                            hslSatDelta[deg] += w * shift.saturation
                            hslLumDelta[deg] += w * shift.luminance * 0.36f
                        }
                    }
                }
            }

            // Precompute Split-Tone tint vectors
            val hasGrade = recipe.hasGradeEdits
            var sr = 0f; var sg = 0f; var sb = 0f
            var hr = 0f; var hg = 0f; var hb = 0f
            var gradePivot = 0.5f
            if (hasGrade) {
                val sHue = ((recipe.grade.shadowHue % 360f) + 360f) % 360f / 360f
                val hHue = ((recipe.grade.highlightHue % 360f) + 360f) % 360f / 360f
                val sScale = recipe.grade.shadowSat.coerceIn(0f, 1f) * 115f
                val hScale = recipe.grade.highlightSat.coerceIn(0f, 1f) * 115f
                sr = (hueToRgbChannel(0f, 1f, sHue + 1f / 3f) - 0.5f) * sScale
                sg = (hueToRgbChannel(0f, 1f, sHue) - 0.5f) * sScale
                sb = (hueToRgbChannel(0f, 1f, sHue - 1f / 3f) - 0.5f) * sScale
                hr = (hueToRgbChannel(0f, 1f, hHue + 1f / 3f) - 0.5f) * hScale
                hg = (hueToRgbChannel(0f, 1f, hHue) - 0.5f) * hScale
                hb = (hueToRgbChannel(0f, 1f, hHue - 1f / 3f) - 0.5f) * hScale
                gradePivot = (0.5f - recipe.grade.balance.coerceIn(-1f, 1f) * 0.25f).coerceIn(0.2f, 0.8f)
            }

            val hasTempTint = abs(temp) > 0.002f || abs(tint) > 0.002f
            val hasVibrance = abs(recipe.vibrance) > 0.002f
            val hasSaturation = abs(recipe.saturation) > 0.002f
            val vibranceAmt = recipe.vibrance.coerceIn(-1f, 1f)
            val satFactor = (1f + recipe.saturation.coerceIn(-1f, 1f)).coerceIn(0f, 2f)

            for (i in 0 until total) {
                val orig = pixels[i]
                val alpha = orig and -0x1000000
                var r = ((orig ushr 16) and 255).toFloat()
                var g = ((orig ushr 8) and 255).toFloat()
                var b = (orig and 255).toFloat()

                // 1. White balance
                if (hasTempTint) {
                    r = (r * rGain).coerceIn(0f, 255f)
                    g = (g * gGain).coerceIn(0f, 255f)
                    b = (b * bGain).coerceIn(0f, 255f)
                }

                // 2. Shadows & Highlights (luminance-ratio scaled to keep hues accurate)
                if (shGainLut != null) {
                    val lIdx = (0.2126f * r + 0.7152f * g + 0.0722f * b).roundToInt().coerceIn(0, 255)
                    val gain = shGainLut[lIdx]
                    if (abs(gain - 1f) > 0.001f) {
                        // Tiny shadow floor lift when raising shadows on near-black pixels
                        val floorLift = if (recipe.shadows > 0f && lIdx in 1..42) {
                            recipe.shadows * 6f * smoothstep(42f, 4f, lIdx.toFloat())
                        } else 0f
                        r = (r * gain + floorLift).coerceIn(0f, 255f)
                        g = (g * gain + floorLift).coerceIn(0f, 255f)
                        b = (b * gain + floorLift).coerceIn(0f, 255f)
                    }
                }

                // 3. 1D Tonal & Tone Curve LUTs (linearly interpolated for smooth 8-bit gradients)
                val ri = r.toInt().coerceIn(0, 254)
                val rf = r - ri
                r = rLut[ri] + (rLut[ri + 1] - rLut[ri]) * rf

                val gi = g.toInt().coerceIn(0, 254)
                val gf = g - gi
                g = gLut[gi] + (gLut[gi + 1] - gLut[gi]) * gf

                val bi = b.toInt().coerceIn(0, 254)
                val bf = b - bi
                b = bLut[bi] + (bLut[bi + 1] - bLut[bi]) * bf

                // 4. Vibrance (protects saturated colors & skin tones) & Saturation
                if (hasVibrance) {
                    val lum = 0.2126f * r + 0.7152f * g + 0.0722f * b
                    val maxC = maxOf(r, g, b)
                    val minC = minOf(r, g, b)
                    val sat = if (maxC > 1f) (maxC - minC) / maxC else 0f
                    val skinProtection = if (r > g && g > b) {
                        1f - 0.45f * ((r - b) / (maxC + 1f)).coerceIn(0f, 1f)
                    } else 1f
                    val vFactor = (1f + vibranceAmt * 0.85f * (1f - sat) * skinProtection).coerceIn(0f, 2f)
                    r = (lum + (r - lum) * vFactor).coerceIn(0f, 255f)
                    g = (lum + (g - lum) * vFactor).coerceIn(0f, 255f)
                    b = (lum + (b - lum) * vFactor).coerceIn(0f, 255f)
                }
                if (hasSaturation) {
                    val lum = 0.2126f * r + 0.7152f * g + 0.0722f * b
                    r = (lum + (r - lum) * satFactor).coerceIn(0f, 255f)
                    g = (lum + (g - lum) * satFactor).coerceIn(0f, 255f)
                    b = (lum + (b - lum) * satFactor).coerceIn(0f, 255f)
                }

                // 5. Selective 8-Band HSL Color Mixer
                if (hasHsl && hslHueDelta != null && hslSatDelta != null && hslLumDelta != null) {
                    val rn = r / 255f
                    val gn = g / 255f
                    val bn = b / 255f
                    val maxC = maxOf(rn, gn, bn)
                    val minC = minOf(rn, gn, bn)
                    val delta = maxC - minC
                    var l = 0.5f * (maxC + minC)
                    if (delta > 0.004f) {
                        var s = if (l > 0.5f) delta / (2f - maxC - minC) else delta / (maxC + minC)
                        var hUnit = when (maxC) {
                            rn -> (gn - bn) / delta + (if (gn < bn) 6f else 0f)
                            gn -> (bn - rn) / delta + 2f
                            else -> (rn - gn) / delta + 4f
                        } / 6f
                        val hDeg = ((hUnit * 360f).roundToInt() % 360 + 360) % 360
                        val chromaMask = smoothstep(0.03f, 0.14f, s)
                        val dH = hslHueDelta[hDeg] * chromaMask
                        val dS = hslSatDelta[hDeg]
                        val dL = hslLumDelta[hDeg] * chromaMask

                        if (abs(dH) > 0.05f || abs(dS) > 0.002f || abs(dL) > 0.002f) {
                            hUnit = (((hUnit * 360f + dH) % 360f + 360f) % 360f) / 360f
                            s = (s * (1f + dS)).coerceIn(0f, 1f)
                            l = (l + dL * 4f * l * (1f - l)).coerceIn(0f, 1f)
                            if (s <= 0.0001f) {
                                val gray = l * 255f
                                r = gray; g = gray; b = gray
                            } else {
                                val q = if (l < 0.5f) l * (1f + s) else l + s - l * s
                                val p = 2f * l - q
                                r = hueToRgbChannel(p, q, hUnit + 1f / 3f) * 255f
                                g = hueToRgbChannel(p, q, hUnit) * 255f
                                b = hueToRgbChannel(p, q, hUnit - 1f / 3f) * 255f
                            }
                        }
                    }
                }

                // 6. Split-Tone Color Grading (preserving pure black & pure white endpoints)
                if (hasGrade) {
                    val lNorm = (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255f
                    val sW = ((gradePivot - lNorm) / gradePivot).coerceIn(0f, 1f) * smoothstep(0f, 0.08f, lNorm)
                    val hW = ((lNorm - gradePivot) / (1f - gradePivot)).coerceIn(0f, 1f) * smoothstep(1f, 0.92f, lNorm)
                    r = (r + sW * sr + hW * hr).coerceIn(0f, 255f)
                    g = (g + sW * sg + hW * hg).coerceIn(0f, 255f)
                    b = (b + sW * sb + hW * hb).coerceIn(0f, 255f)
                }

                pixels[i] = alpha or (clampByte(r) shl 16) or (clampByte(g) shl 8) or clampByte(b)
            }
        }

        // Stage C: Noise first, so the detail steps after it don't sharpen the noise
        if (recipe.denoise > 0.005f) applyDenoise(pixels, width, height, recipe.denoise)
        if (abs(recipe.clarity) > 0.005f || recipe.sharpen > 0.005f || abs(recipe.texture) > 0.005f) {
            applySpatialDetail(pixels, width, height, recipe.clarity, recipe.sharpen, recipe.texture)
        }

        // Stage D: Optical Vignette & Deterministic Film Grain
        if (abs(recipe.vignette) > 0.005f || recipe.grain > 0.005f) {
            applyVignetteAndGrain(pixels, width, height, recipe.vignette, recipe.grain, frame)
        }

        // Stage E: Preview Clipping Warnings (never enabled during export)
        if (showClippingOverlay) {
            for (i in 0 until total) {
                val c = pixels[i]
                if ((c ushr 24) < 128) continue
                val r = (c ushr 16) and 255
                val g = (c ushr 8) and 255
                val b = c and 255
                if (r <= 2 && g <= 2 && b <= 2) {
                    pixels[i] = (c and -0x1000000) or 0x2997FF
                } else if (r >= 253 && g >= 253 && b >= 253) {
                    pixels[i] = (c and -0x1000000) or 0xFF3B30
                }
            }
        }
    }

    private fun applyDehaze(pixels: IntArray, width: Int, height: Int, dehaze: Float) {
        if (dehaze < 0f) {
            val veil = (-dehaze).coerceIn(0f, 1f) * 0.28f
            val total = min(pixels.size, width * height)
            for (i in 0 until total) {
                val c = pixels[i]
                val a = c and -0x1000000
                val r = ((c ushr 16) and 255).toFloat()
                val g = ((c ushr 8) and 255).toFloat()
                val b = (c and 255).toFloat()
                val l = (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255f
                val mix = veil * (1f - l * 0.28f)
                val nr = clampByte(r + (238f - r) * mix)
                val ng = clampByte(g + (240f - g) * mix)
                val nb = clampByte(b + (244f - b) * mix)
                pixels[i] = a or (nr shl 16) or (ng shl 8) or nb
            }
            return
        }

        val maxDim = max(width, height).coerceAtLeast(1)
        val gw = ((width.toFloat() / maxDim) * 64f).roundToInt().coerceIn(4, 64)
        val gh = ((height.toFloat() / maxDim) * 64f).roundToInt().coerceIn(4, 64)
        val darkSum = FloatArray(gw * gh)
        val darkCount = IntArray(gw * gh)

        for (y in 0 until height) {
            val gy = ((y * gh) / height).coerceIn(0, gh - 1)
            val rowOff = y * width
            val gridRow = gy * gw
            for (x in 0 until width) {
                val c = pixels[rowOff + x]
                val minCh = minOf((c ushr 16) and 255, (c ushr 8) and 255, c and 255) / 255f
                val gx = ((x * gw) / width).coerceIn(0, gw - 1)
                val gi = gridRow + gx
                darkSum[gi] += minCh
                darkCount[gi]++
            }
        }

        val darkGrid = FloatArray(gw * gh) { idx ->
            val cnt = darkCount[idx]
            if (cnt > 0) darkSum[idx] / cnt else 0f
        }

        // 3x3 minimum filter on the compact grid
        val eroded = FloatArray(gw * gh)
        for (gy in 0 until gh) {
            for (gx in 0 until gw) {
                var m = 1f
                for (dy in -1..1) {
                    val ny = (gy + dy).coerceIn(0, gh - 1)
                    for (dx in -1..1) {
                        val nx = (gx + dx).coerceIn(0, gw - 1)
                        m = min(m, darkGrid[ny * gw + nx])
                    }
                }
                eroded[gy * gw + gx] = m
            }
        }

        val sortedDark = eroded.sortedArray()
        val atmoSample = sortedDark[(sortedDark.size * 0.99f).roundToInt().coerceIn(0, sortedDark.lastIndex)]
        val atm = max(0.72f, min(0.98f, 0.78f + atmoSample * 0.22f))
        val omega = dehaze.coerceIn(0f, 1f) * 0.75f
        val transGrid = FloatArray(gw * gh) { idx ->
            (1f - omega * (eroded[idx] / atm)).coerceIn(0.28f, 1f)
        }

        val atm255 = atm * 255f
        val scaleX = (gw - 1).toFloat() / max(1, width - 1)
        val scaleY = (gh - 1).toFloat() / max(1, height - 1)

        for (y in 0 until height) {
            val fy = y * scaleY
            val y0 = floor(fy).toInt().coerceIn(0, gh - 1)
            val y1 = min(y0 + 1, gh - 1)
            val wy = fy - y0
            val rowOff = y * width
            for (x in 0 until width) {
                val fx = x * scaleX
                val x0 = floor(fx).toInt().coerceIn(0, gw - 1)
                val x1 = min(x0 + 1, gw - 1)
                val wx = fx - x0
                val t00 = transGrid[y0 * gw + x0]
                val t10 = transGrid[y0 * gw + x1]
                val t01 = transGrid[y1 * gw + x0]
                val t11 = transGrid[y1 * gw + x1]
                val tTop = t00 + (t10 - t00) * wx
                val tBot = t01 + (t11 - t01) * wx
                val t = (tTop + (tBot - tTop) * wy).coerceAtLeast(0.28f)
                val invT = 1f / t

                val c = pixels[rowOff + x]
                val a = c and -0x1000000
                val r = ((c ushr 16) and 255).toFloat()
                val g = ((c ushr 8) and 255).toFloat()
                val b = (c and 255).toFloat()
                val nr = clampByte((r - atm255) * invT + atm255)
                val ng = clampByte((g - atm255) * invT + atm255)
                val nb = clampByte((b - atm255) * invT + atm255)
                pixels[rowOff + x] = a or (nr shl 16) or (ng shl 8) or nb
            }
        }
    }

    /**
     * Runs [work] on bands of rows with [reach] extra rows above and below, so a full-size photo
     * never needs whole-frame scratch arrays. [work] gets the untouched band and writes its middle.
     */
    private inline fun inBands(
        pixels: IntArray, width: Int, height: Int, reach: Int,
        work: (band: IntArray, rows: Int, from: Int, to: Int, offset: Int) -> Unit
    ) {
        val step = max(256, reach * 2)
        var above = IntArray(0)
        var top = 0
        while (top < height) {
            val end = min(height, top + step)
            val head = above.size / width
            val tail = min(reach, height - end)
            val band = IntArray((head + end - top + tail) * width)
            above.copyInto(band)
            pixels.copyInto(band, above.size, top * width, (end + tail) * width)
            // The rows above were already changed, so their originals travel along.
            val keep = min(reach, end)
            above = band.copyOfRange((head + end - top - keep).coerceAtLeast(0) * width, (head + end - top) * width)
            work(band, head + end - top + tail, head, head + end - top, (top - head) * width)
            top = end
        }
    }

    private fun lumaOf(band: IntArray): FloatArray = FloatArray(band.size) { i ->
        val c = band[i]
        (0.2126f * ((c ushr 16) and 255) + 0.7152f * ((c ushr 8) and 255) + 0.0722f * (c and 255)) / 255f
    }

    private fun applySpatialDetail(
        pixels: IntArray,
        width: Int,
        height: Int,
        clarity: Float,
        sharpen: Float,
        texture: Float
    ) {
        if (width < 3 || height < 3 || width * height <= 4) return
        val side = min(width, height)
        val clarityRadius = if (abs(clarity) > 0.005f) (side * 0.022f).roundToInt().coerceIn(3, 72) else 0
        val textureRadius = if (abs(texture) > 0.005f) (side * 0.0045f).roundToInt().coerceIn(2, 14) else 0
        val sharpenRadius = if (sharpen > 0.005f) (side / 720f).roundToInt().coerceIn(1, 3) else 0
        val clarityScale = clarity.coerceIn(-1f, 1f) * 0.90f
        val textureScale = texture.coerceIn(-1f, 1f) * if (texture > 0f) 1.15f else 0.80f
        val sharpenScale = sharpen.coerceIn(0f, 1f) * 1.45f

        inBands(pixels, width, height, maxOf(clarityRadius, textureRadius, sharpenRadius)) { band, rows, from, to, offset ->
            val luma = lumaOf(band)
            val tmp = FloatArray(band.size)
            fun blur(radius: Int) =
                if (radius == 0) null else FloatArray(band.size).also { boxBlurSeparable(luma, tmp, it, width, rows, radius) }
            val clarityBlur = blur(clarityRadius)
            val textureBlur = blur(textureRadius)
            val sharpenBlur = blur(sharpenRadius)

            for (i in from * width until to * width) {
                val l = luma[i]
                val midWeight = (4f * l * (1f - l)).coerceIn(0f, 1f)
                var delta = 0f
                if (clarityBlur != null) delta += (l - clarityBlur[i]) * clarityScale * midWeight
                if (textureBlur != null) {
                    // Strong edges are left alone: this is about skin, fabric and leaves, not outlines.
                    val d = l - textureBlur[i]
                    delta += d * textureScale * midWeight / (1f + (d * 9f) * (d * 9f))
                }
                if (sharpenBlur != null) {
                    val edge = l - sharpenBlur[i]
                    if (abs(edge) > 0.007f) {
                        val softEdge = if (edge > 0f) edge - 0.007f else edge + 0.007f
                        delta += softEdge * sharpenScale
                    }
                }
                if (abs(delta) < 0.001f) continue

                val orig = band[i]
                val a = orig and -0x1000000
                val r = ((orig ushr 16) and 255).toFloat()
                val g = ((orig ushr 8) and 255).toFloat()
                val b = (orig and 255).toFloat()
                pixels[offset + i] = if (l > 0.05f) {
                    val ratio = ((l + delta) / l).coerceIn(0.25f, 2.5f)
                    a or (clampByte(r * ratio) shl 16) or (clampByte(g * ratio) shl 8) or clampByte(b * ratio)
                } else {
                    val shift = delta * 255f
                    a or (clampByte(r + shift) shl 16) or (clampByte(g + shift) shl 8) or clampByte(b + shift)
                }
            }
        }
    }

    /**
     * Smooths grain and colour speckles but keeps edges: the further a pixel is from its
     * surroundings, the less it is touched. Colour noise is smoothed wider than brightness.
     */
    private fun applyDenoise(pixels: IntArray, width: Int, height: Int, amount: Float) {
        if (width < 5 || height < 5) return
        val strength = amount.coerceIn(0f, 1f)
        val scale = (min(width, height) / 1400f).coerceIn(1f, 3f)
        val fine = scale.roundToInt().coerceAtLeast(1)
        val wide = (scale * 3f).roundToInt()
        val limit = 0.018f + 0.055f * strength
        inBands(pixels, width, height, wide) { band, rows, from, to, offset ->
            val luma = lumaOf(band)
            val tmp = FloatArray(band.size)
            val smooth = FloatArray(band.size).also { boxBlurSeparable(luma, tmp, it, width, rows, fine) }
            val red = FloatArray(band.size) { ((band[it] ushr 16) and 255) / 255f - luma[it] }
            val blue = FloatArray(band.size) { (band[it] and 255) / 255f - luma[it] }
            val redSmooth = FloatArray(band.size).also { boxBlurSeparable(red, tmp, it, width, rows, wide) }
            val blueSmooth = FloatArray(band.size).also { boxBlurSeparable(blue, tmp, it, width, rows, wide) }
            for (i in from * width until to * width) {
                val d = (smooth[i] - luma[i]) / limit
                val l = luma[i] + (smooth[i] - luma[i]) * strength / (1f + d * d * d * d)
                val dr = redSmooth[i] - red[i]
                val db = blueSmooth[i] - blue[i]
                val far = (abs(dr) + abs(db)) / (limit * 3f)
                val mix = strength / (1f + far * far)
                val cr = red[i] + dr * mix
                val cb = blue[i] + db * mix
                val g = l - (0.2126f * cr + 0.0722f * cb) / 0.7152f
                pixels[offset + i] = (band[i] and -0x1000000) or (clampByte((l + cr) * 255f) shl 16) or
                    (clampByte(g * 255f) shl 8) or clampByte((l + cb) * 255f)
            }
        }
    }

    /** O(N) sliding-window separable 2D box blur independent of kernel radius. */
    private fun boxBlurSeparable(
        src: FloatArray,
        tmp: FloatArray,
        dst: FloatArray,
        width: Int,
        height: Int,
        radius: Int
    ) {
        val window = (radius * 2 + 1).toFloat()
        // Horizontal pass
        for (y in 0 until height) {
            val rowOff = y * width
            var sum = 0f
            for (k in -radius..radius) {
                sum += src[rowOff + k.coerceIn(0, width - 1)]
            }
            tmp[rowOff] = sum / window
            for (x in 1 until width) {
                val addIdx = (x + radius).coerceAtMost(width - 1)
                val subIdx = (x - radius - 1).coerceAtLeast(0)
                sum += src[rowOff + addIdx] - src[rowOff + subIdx]
                tmp[rowOff + x] = sum / window
            }
        }
        // Vertical pass
        for (x in 0 until width) {
            var sum = 0f
            for (k in -radius..radius) {
                sum += tmp[k.coerceIn(0, height - 1) * width + x]
            }
            dst[x] = sum / window
            for (y in 1 until height) {
                val addRow = (y + radius).coerceAtMost(height - 1) * width
                val subRow = (y - radius - 1).coerceAtLeast(0) * width
                sum += tmp[addRow + x] - tmp[subRow + x]
                dst[y * width + x] = sum / window
            }
        }
    }

    private fun applyVignetteAndGrain(
        pixels: IntArray,
        width: Int,
        height: Int,
        vignette: Float,
        grain: Float,
        frame: CropRectNorm
    ) {
        val hasVignette = abs(vignette) > 0.005f
        val hasGrain = grain > 0.005f
        // Around the kept part, so cropping doesn't cut the darker edges off.
        val halfW = (width * (frame.right - frame.left) * 0.5f).coerceAtLeast(1f)
        val halfH = (height * (frame.bottom - frame.top) * 0.5f).coerceAtLeast(1f)
        val midX = width * (frame.left + frame.right) * 0.5f
        val midY = height * (frame.top + frame.bottom) * 0.5f
        val cell = max(1, (min(width, height) / 900f).roundToInt())
        val grainStrength = grain.coerceIn(0f, 1f) * 34f
        val vigStrength = vignette.coerceIn(-1f, 1f)

        for (y in 0 until height) {
            val ny = (y - midY) / halfH
            val ny2 = ny * ny
            val rowOff = y * width
            val gy = y / cell
            for (x in 0 until width) {
                val c = pixels[rowOff + x]
                val a = c and -0x1000000
                var r = ((c ushr 16) and 255).toFloat()
                var g = ((c ushr 8) and 255).toFloat()
                var b = (c and 255).toFloat()

                if (hasVignette) {
                    val nx = (x - midX) / halfW
                    val dist = sqrt(nx * nx + ny2)
                    val falloff = smoothstep(0.55f, 1.42f, dist)
                    if (vigStrength < 0f) {
                        val mult = (1f + vigStrength * 0.72f * falloff).coerceIn(0.15f, 1f)
                        r *= mult; g *= mult; b *= mult
                    } else {
                        val lift = vigStrength * 0.55f * falloff
                        r += (255f - r) * lift
                        g += (255f - g) * lift
                        b += (255f - b) * lift
                    }
                }

                if (hasGrain) {
                    val lum = (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255f
                    val midBell = (4f * lum * (1f - lum)).coerceIn(0.12f, 1f)
                    val gx = x / cell
                    // Coordinate-seeded deterministic triangular noise (zero flicker during slider drags)
                    var h1 = gx * 374761393 + gy * 668265263
                    h1 = (h1 xor (h1 ushr 13)) * 1274126177
                    val u1 = ((h1 xor (h1 ushr 16)) and 0xFFFF) / 65535f
                    var h2 = gx * 224682251 + gy * 326648991
                    h2 = (h2 xor (h2 ushr 13)) * 668265263
                    val u2 = ((h2 xor (h2 ushr 16)) and 0xFFFF) / 65535f
                    val noise = (u1 - u2) * grainStrength * midBell
                    r += noise; g += noise; b += noise
                }

                pixels[rowOff + x] = a or (clampByte(r) shl 16) or (clampByte(g) shl 8) or clampByte(b)
            }
        }
    }

    suspend fun renderBitmap(
        source: Bitmap,
        recipe: PhotoEditRecipe,
        owned: Boolean = false,
        showClippingOverlay: Boolean = false,
        frame: CropRectNorm = CropRectNorm()
    ): Pair<Bitmap, ImageHistogram> {
        val ctx = currentCoroutineContext()
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)
        ctx.ensureActive()

        if (!recipe.isNeutral) {
            applyToPixels(pixels, w, h, recipe, showClippingOverlay = false, frame = frame)
            ctx.ensureActive()
        }

        // Compute histogram on the graded pixels before adding clipping warning overlay
        val histogram = computeHistogram(pixels, w, h)

        if (showClippingOverlay) {
            for (i in pixels.indices) {
                val c = pixels[i]
                if ((c ushr 24) < 128) continue
                val r = (c ushr 16) and 255
                val g = (c ushr 8) and 255
                val b = c and 255
                if (r <= 2 && g <= 2 && b <= 2) {
                    pixels[i] = (c and -0x1000000) or 0x2997FF
                } else if (r >= 253 && g >= 253 && b >= 253) {
                    pixels[i] = (c and -0x1000000) or 0xFF3B30
                }
            }
        }

        ctx.ensureActive()
        if (recipe.isNeutral && !showClippingOverlay) {
            return source to histogram
        }

        val out = if (owned && source.isMutable && source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        }
        try {
            out.setPixels(pixels, 0, w, 0, 0, w, h)
            return out to histogram
        } catch (t: Throwable) {
            if (out !== source) out.recycle()
            throw t
        }
    }
}
