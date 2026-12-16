package com.luminagallery.drive.ui.screens.editor

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

internal data class AutoTone(
    val exposure: Float,
    val contrast: Float,
    val shadows: Float,
    val highlights: Float,
    val saturation: Float
)

private fun red(c: Int) = (c ushr 16) and 255
private fun green(c: Int) = (c ushr 8) and 255
private fun blue(c: Int) = c and 255
private fun luma(c: Int) = (54 * red(c) + 183 * green(c) + 19 * blue(c) + 128) shr 8
private fun rgb(original: Int, r: Int, g: Int, b: Int) =
    (original and -0x1000000) or (r.coerceIn(0, 255) shl 16) or
        (g.coerceIn(0, 255) shl 8) or b.coerceIn(0, 255)

/** Use robust percentiles so a few specular highlights cannot drive the exposure. */
internal fun suggestTone(sample: IntArray): AutoTone {
    val histogram = IntArray(256)
    var count = 0
    var chroma = 0L
    for (c in sample) {
        if (c ushr 24 < 128) continue
        histogram[luma(c)]++
        chroma += maxOf(red(c), green(c), blue(c)) - minOf(red(c), green(c), blue(c))
        count++
    }
    if (count == 0) return AutoTone(0f, 0f, 0f, 0f, 0f)
    fun percentile(fraction: Float): Int {
        var index = ((count - 1) * fraction).roundToInt()
        for (i in histogram.indices) {
            index -= histogram[i]
            if (index < 0) return i
        }
        return 255
    }
    val dark = percentile(.05f)
    val mid = percentile(.50f)
    val light = percentile(.95f)
    return AutoTone(
        exposure = ((118 - mid) / 340f).coerceIn(-.22f, .28f),
        contrast = ((190 - (light - dark)) / 620f).coerceIn(0f, .19f),
        shadows = ((70 - dark) / 200f).coerceIn(0f, .32f),
        highlights = ((202 - light) / 160f).coerceIn(-.32f, 0f),
        saturation = if (chroma == 0L) 0f else (.12f - chroma.toFloat() / count / 850f).coerceAtLeast(0f)
    )
}

/** Smooth luminance masks with fixed black/white endpoints. One lookup per pixel. */
internal class ToneCurve(shadows: Float, highlights: Float) {
    private val shifts = IntArray(256) { i ->
        val x = i / 255f
        val y = 1f - x
        (420f * x * y * (shadows * y * y + highlights * x * x)).roundToInt()
    }

    fun apply(pixels: IntArray, count: Int = pixels.size) {
        for (i in 0 until count) {
            val c = pixels[i]
            val shift = shifts[luma(c)]
            if (shift != 0) pixels[i] = rgb(c, red(c) + shift, green(c) + shift, blue(c) + shift)
        }
    }
}

internal enum class RetouchMode { HEAL, GLARE }

/** Coordinates are relative to the oriented photo, before straighten and crop. */
internal data class Spot(
    val mode: RetouchMode,
    val x: Float,
    val y: Float,
    val diameter: Float,
    val strength: Float
)

internal fun photoPoint(x: Float, y: Float, width: Float, height: Float, angle: Float): Pair<Float, Float> {
    val radians = Math.toRadians(angle.toDouble())
    val c = cos(radians).toFloat()
    val s = sin(radians).toFloat()
    val fill = computeStraightenFillScale(angle, width, height)
    val dx = (x - .5f) * width / fill
    val dy = (y - .5f) * height / fill
    return (.5f + (c * dx + s * dy) / width).coerceIn(0f, 1f) to
        (.5f + (c * dy - s * dx) / height).coerceIn(0f, 1f)
}

internal class SpotPatch(width: Int, height: Int, private val spot: Spot) {
    private val radius = (min(width, height) * spot.diameter / 2f).coerceAtLeast(1f)
    private val reach = (radius * if (spot.mode == RetouchMode.HEAL) 4.5f else 1.3f).roundToInt() + 2
    private val cx = (spot.x * (width - 1)).roundToInt()
    private val cy = (spot.y * (height - 1)).roundToInt()
    val left = (cx - reach).coerceAtLeast(0)
    val top = (cy - reach).coerceAtLeast(0)
    val w = min(width, cx + reach + 1) - left
    val h = min(height, cy + reach + 1) - top
    private val x = cx - left
    private val y = cy - top

    // Find a nearby texture with a similar boundary. Only compare small rings, never
    // search the entire frame. Donor and target discs must not overlap.
    private fun donor(pixels: IntArray): Int? {
        var best: Int? = null
        var lowest = Float.MAX_VALUE
        val r = radius.roundToInt()
        for (distance in listOf(2.35f, 3.2f)) {
            for (i in 0 until 16) {
                val angle = PI * i / 8
                val dx = (cos(angle) * radius * distance).roundToInt()
                val dy = (sin(angle) * radius * distance).roundToInt()
                if (dx * dx + dy * dy <= 4 * radius * radius) continue
                if (x + dx !in r until w - r || y + dy !in r until h - r) continue
                val offset = dx + dy * w
                var score = 0f
                var samples = 0
                for (j in 0 until 24) {
                    val theta = PI * j / 12
                    val sx = x + (cos(theta) * radius * 1.08).roundToInt()
                    val sy = y + (sin(theta) * radius * 1.08).roundToInt()
                    if (sx !in 0 until w || sy !in 0 until h ||
                        sx + dx !in 0 until w || sy + dy !in 0 until h) continue
                    val a = pixels[sx + w * sy]
                    val b = pixels[sx + w * sy + offset]
                    score += abs(red(a) - red(b)) + abs(green(a) - green(b)) + abs(blue(a) - blue(b))
                    samples++
                }
                if (samples > 0 && score / samples < lowest) {
                    lowest = score / samples
                    best = offset
                }
            }
        }
        return best
    }

    fun apply(pixels: IntArray) {
        if (spot.strength <= 0f) return
        val offset = if (spot.mode == RetouchMode.HEAL) donor(pixels) ?: return else 0
        val r = radius.roundToInt()
        for (py in maxOf(0, y - r)..min(h - 1, y + r)) {
            for (px in maxOf(0, x - r)..min(w - 1, x + r)) {
                val distance = sqrt(((px - x) * (px - x) + (py - y) * (py - y)).toFloat()) / radius
                if (distance >= 1f) continue
                val index = px + w * py
                val c = pixels[index]
                val heal = spot.mode == RetouchMode.HEAL
                val t = ((1f - distance) / if (heal) .36f else .78f).coerceIn(0f, 1f)
                val mix = spot.strength * t * t * (3f - 2f * t)
                if (heal) {
                    val other = pixels[index + offset]
                    pixels[index] = rgb(c,
                        red(c) + ((red(other) - red(c)) * mix).roundToInt(),
                        green(c) + ((green(other) - green(c)) * mix).roundToInt(),
                        blue(c) + ((blue(other) - blue(c)) * mix).roundToInt())
                } else {
                    // Attenuate bright, low-chroma glare. Keep shadows and saturated colors intact.
                    val white = minOf(red(c), green(c), blue(c))
                    val amount = ((white - 80).coerceAtLeast(0) * .46f * mix).roundToInt()
                    pixels[index] = rgb(c, red(c) - amount, green(c) - amount, blue(c) - amount)
                }
            }
        }
    }
}
