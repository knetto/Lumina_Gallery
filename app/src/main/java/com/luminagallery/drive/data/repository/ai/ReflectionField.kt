package com.luminagallery.drive.data.repository.ai

import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal data class GlassPoint(val x: Float, val y: Float)
internal data class GlassStroke(val points: List<GlassPoint>, val diameter: Float, val restore: Boolean)

internal data class GlassSelection(
    val amount: Float = 0f,
    val whole: Boolean = true,
    val strokes: List<GlassStroke> = emptyList()
) {
    fun paint(stroke: GlassStroke): GlassSelection {
        // The first positive stroke switches the automatic result to a local selection.
        if (!stroke.restore && whole && strokes.isEmpty()) return copy(whole = false, strokes = listOf(stroke))
        return copy(strokes = strokes + stroke)
    }

    /** Coordinates follow the oriented photo. Account for the square model input when painting. */
    fun mask(side: Int, width: Int, height: Int): FloatArray? {
        if (whole && strokes.isEmpty()) return null
        val mask = FloatArray(side * side) { if (whole) 1f else 0f }
        for (stroke in strokes) {
            val radius = stroke.diameter * min(width, height) * .5f
            val rx = (radius * side / width).coerceAtLeast(1f)
            val ry = (radius * side / height).coerceAtLeast(1f)
            fun stamp(cx: Float, cy: Float) {
                val x0 = (cx - rx).toInt().coerceAtLeast(0)
                val x1 = (cx + rx).toInt().coerceAtMost(side - 1)
                for (y in (cy - ry).toInt().coerceAtLeast(0)..(cy + ry).toInt().coerceAtMost(side - 1)) {
                    val dy = (y - cy) / ry
                    for (x in x0..x1) {
                        val dx = (x - cx) / rx
                        val weight = ((1f - dx * dx - dy * dy) * 2.4f).coerceIn(0f, 1f)
                        val i = y * side + x
                        mask[i] = if (stroke.restore) min(mask[i], 1f - weight) else maxOf(mask[i], weight)
                    }
                }
            }
            var last = stroke.points.firstOrNull() ?: continue
            for (p in stroke.points) {
                val dx = (p.x - last.x) * side / rx
                val dy = (p.y - last.y) * side / ry
                val steps = ceil(sqrt(dx * dx + dy * dy) * 3f).toInt().coerceAtLeast(1)
                for (step in 1..steps) {
                    val t = step.toFloat() / steps
                    stamp((last.x + (p.x - last.x) * t) * (side - 1), (last.y + (p.y - last.y) * t) * (side - 1))
                }
                last = p
            }
        }
        return mask
    }
}

/**
 * Store the predicted change in RGB, never a resized replacement photo. Interpolating
 * this difference onto the original preserves the source's higher frequency detail.
 */
internal class ReflectionField private constructor(val side: Int, private val delta: FloatArray) {
    companion object {
        const val SIZE = 640

        fun rgbInput(pixels: IntArray): FloatBuffer {
            val n = pixels.size
            val buffer = FloatBuffer.allocate(n * 3)
            for (i in pixels.indices) {
                val color = pixels[i]
                buffer.put(i, ((color ushr 16) and 255) / 255f)
                buffer.put(i + n, ((color ushr 8) and 255) / 255f)
                buffer.put(i + 2 * n, (color and 255) / 255f)
            }
            return buffer
        }

        // The small decoder uses bilinear downsampling with align_corners=false.
        // Each output pixel is centered between the four corresponding input pixels.
        fun halfSizeInput(input: FloatBuffer, side: Int): FloatBuffer {
            require(side > 0 && side % 2 == 0 && input.remaining() == 3 * side * side)
            val half = FloatBuffer.allocate(input.remaining() / 4)
            for (c in 0..2) for (y in 0 until side step 2) for (x in 0 until side step 2) {
                val i = c * side * side + y * side + x
                half.put((input.get(i) + input.get(i + 1) + input.get(i + side) + input.get(i + side + 1)) * .25f)
            }
            half.rewind()
            return half
        }

        fun fromTransmission(input: FloatBuffer, clean: FloatBuffer, side: Int = SIZE): ReflectionField {
            val n = side * side
            require(input.remaining() == 3 * n && clean.remaining() == 3 * n)
            val delta = FloatArray(3 * n)
            for (i in 0 until n) for (c in 0..2) {
                val index = i + c * n
                val v = clean.get(index)
                require(v.isFinite()) { "Invalid reflection prediction" }
                delta[3 * i + c] = (v.coerceIn(0f, 1f) - input.get(index)) * 255f
            }
            return ReflectionField(side, delta)
        }
    }

    /** Match the editor's rotation followed by screen-relative flips, without new inference. */
    fun oriented(degrees: Int, horizontal: Boolean, vertical: Boolean): ReflectionField {
        if (degrees == 0 && !horizontal && !vertical) return this
        val out = FloatArray(delta.size)
        val end = side - 1
        for (y in 0..end) for (x in 0..end) {
            val u = if (horizontal) end - x else x
            val v = if (vertical) end - y else y
            val src = when (degrees) {
                90 -> (end - u) * side + v
                180 -> (end - v) * side + end - u
                270 -> u * side + end - v
                else -> v * side + u
            }
            val dst = y * side + x
            for (c in 0..2) out[3 * dst + c] = delta[3 * src + c]
        }
        return ReflectionField(side, out)
    }

    private fun sample(index: Int, tx: Float, ty: Float): Float {
        val below = index + 3 * side
        val top = delta[index] + tx * (delta[index + 3] - delta[index])
        val bottom = delta[below] + tx * (delta[below + 3] - delta[below])
        return top + ty * (bottom - top)
    }

    fun applyRows(pixels: IntArray, width: Int, height: Int, start: Int, rows: Int, amount: Float, mask: FloatArray?) {
        val sx = side.toFloat() / width
        val sy = side.toFloat() / height
        for (row in 0 until rows) {
            val fy = ((row + start + .5f) * sy - .5f).coerceIn(0f, side - 1f)
            val y = fy.toInt().coerceAtMost(side - 2)
            val ty = fy - y
            for (x in 0 until width) {
                val fx = ((x + .5f) * sx - .5f).coerceIn(0f, side - 1f)
                val ix = fx.toInt().coerceAtMost(side - 2)
                val tx = fx - ix
                val a = amount * (mask?.get(fy.roundToInt() * side + fx.roundToInt()) ?: 1f)
                if (a <= 0f) continue
                val index = 3 * (y * side + ix)
                val p = row * width + x
                val color = pixels[p]
                val r = (((color ushr 16) and 255) + a * sample(index, tx, ty)).roundToInt().coerceIn(0, 255)
                val g = (((color ushr 8) and 255) + a * sample(index + 1, tx, ty)).roundToInt().coerceIn(0, 255)
                val b = ((color and 255) + a * sample(index + 2, tx, ty)).roundToInt().coerceIn(0, 255)
                pixels[p] = (color and -0x1000000) or (r shl 16) or (g shl 8) or b
            }
        }
    }
}
