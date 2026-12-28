package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** One selected area, in the photo's own un-rotated pixel grid. 1 = erase, 0 = keep. */
internal class EraseMask(val width: Int, val height: Int, val values: FloatArray) {
    init {
        require(width > 0 && height > 0 && values.size == width * height)
    }

    val isEmpty: Boolean get() = values.none { it >= ON }

    companion object {
        const val ON = 0.35f
    }
}

/**
 * A finished generative fill. [bitmap] is transparent outside the erased area, so drawing it at
 * [left]..[bottom] (fractions of the photo) leaves every other pixel untouched at any resolution.
 */
internal class ErasePatch(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val bitmap: Bitmap
)

internal data class PixelBox(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val width get() = right - left
    val height get() = bottom - top

    fun union(o: PixelBox) = PixelBox(min(left, o.left), min(top, o.top), max(right, o.right), max(bottom, o.bottom))

    fun intersects(o: PixelBox, margin: Int = 0) =
        left - margin < o.right && o.left < right + margin && top - margin < o.bottom && o.top < bottom + margin
}

/** Pure mask geometry. Kept free of Android types so it runs in plain JVM tests. */
internal object EraserMath {
    /** Selected blobs, merging neighbours so one object cut by a thin gap is filled once. */
    fun findRegions(mask: EraseMask, mergeDistance: Int, maxRegions: Int = 8): List<PixelBox> {
        val w = mask.width
        val h = mask.height
        val seen = BooleanArray(w * h)
        val stack = IntArray(w * h)
        val boxes = ArrayList<PixelBox>()
        for (start in mask.values.indices) {
            if (seen[start] || mask.values[start] < EraseMask.ON) continue
            var top = 0
            stack[top++] = start
            seen[start] = true
            var l = w
            var t = h
            var r = 0
            var b = 0
            var count = 0
            while (top > 0) {
                val i = stack[--top]
                val x = i % w
                val y = i / w
                count++
                l = min(l, x); r = max(r, x + 1); t = min(t, y); b = max(b, y + 1)
                fun visit(j: Int) {
                    if (!seen[j] && mask.values[j] >= EraseMask.ON) {
                        seen[j] = true
                        stack[top++] = j
                    }
                }
                if (x > 0) visit(i - 1)
                if (x < w - 1) visit(i + 1)
                if (y > 0) visit(i - w)
                if (y < h - 1) visit(i + w)
            }
            if (count >= 4) boxes.add(PixelBox(l, t, r, b))
        }
        var merged = true
        while (merged) {
            merged = false
            outer@ for (i in boxes.indices) for (j in i + 1 until boxes.size) {
                if (boxes[i].intersects(boxes[j], mergeDistance)) {
                    boxes[i] = boxes[i].union(boxes[j])
                    boxes.removeAt(j)
                    merged = true
                    break@outer
                }
            }
        }
        boxes.sortByDescending { it.width.toLong() * it.height }
        while (boxes.size > maxRegions) {
            val last = boxes.removeAt(boxes.lastIndex)
            boxes[boxes.lastIndex] = boxes.last().union(last)
        }
        return boxes
    }

    /**
     * Square window with enough surroundings to guess what was behind the object. It slides instead
     * of shrinking at the photo's edge, and only becomes a rectangle if the photo itself is narrow.
     */
    fun contextWindow(region: PixelBox, width: Int, height: Int, context: Float = 2.2f, minSide: Int = 512): PixelBox {
        val longest = max(region.width, region.height)
        val side = max((longest * context).roundToInt(), minSide)
        fun span(lo: Int, hi: Int, limit: Int): Pair<Int, Int> {
            val size = min(max(side, hi - lo), limit)
            val start = ((lo + hi) / 2 - size / 2).coerceIn(0, limit - size)
            return start to start + size
        }
        val (l, r) = span(region.left, region.right, width)
        val (t, b) = span(region.top, region.bottom, height)
        return PixelBox(l, t, r, b)
    }

    /** Grows the selection by [radius]. Leftover object edges would otherwise bleed into the fill. */
    fun dilate(values: FloatArray, width: Int, height: Int, radius: Int): FloatArray {
        if (radius <= 0) return values.copyOf()
        val across = FloatArray(values.size)
        slidingMax(values, across, width, height, radius, horizontal = true)
        val out = FloatArray(values.size)
        slidingMax(across, out, width, height, radius, horizontal = false)
        return out
    }

    private fun slidingMax(src: FloatArray, dst: FloatArray, w: Int, h: Int, radius: Int, horizontal: Boolean) {
        val lines = if (horizontal) h else w
        val length = if (horizontal) w else h
        val step = if (horizontal) 1 else w
        val queue = IntArray(length)
        for (line in 0 until lines) {
            val base = if (horizontal) line * w else line
            var head = 0
            var tail = 0
            for (i in 0 until length + radius) {
                if (i < length) {
                    val v = src[base + i * step]
                    while (tail > head && src[base + queue[tail - 1] * step] <= v) tail--
                    queue[tail++] = i
                }
                val center = i - radius
                if (center >= 0) {
                    while (queue[head] < center - radius) head++
                    dst[base + center * step] = src[base + queue[head] * step]
                }
            }
        }
    }

    /** Fully opaque over the selection, fading out over [radius] pixels beyond it. */
    fun feather(values: FloatArray, width: Int, height: Int, radius: Int): FloatArray {
        val hard = FloatArray(values.size) { if (values[it] >= EraseMask.ON) 1f else 0f }
        if (radius <= 0) return hard
        val wide = dilate(hard, width, height, radius)
        val soft = boxBlur(boxBlur(wide, width, height, radius), width, height, max(1, radius / 2))
        for (i in soft.indices) soft[i] = max(soft[i], hard[i])
        return soft
    }

    fun boxBlur(src: FloatArray, width: Int, height: Int, radius: Int): FloatArray {
        if (radius <= 0) return src.copyOf()
        val tmp = FloatArray(src.size)
        val out = FloatArray(src.size)
        val norm = 1f / (2 * radius + 1)
        for (y in 0 until height) {
            val row = y * width
            var sum = 0f
            for (k in -radius..radius) sum += src[row + k.coerceIn(0, width - 1)]
            for (x in 0 until width) {
                tmp[row + x] = sum * norm
                sum += src[row + min(width - 1, x + radius + 1)] - src[row + max(0, x - radius)]
            }
        }
        for (x in 0 until width) {
            var sum = 0f
            for (k in -radius..radius) sum += tmp[k.coerceIn(0, height - 1) * width + x]
            for (y in 0 until height) {
                out[y * width + x] = sum * norm
                sum += tmp[min(height - 1, y + radius + 1) * width + x] - tmp[max(0, y - radius) * width + x]
            }
        }
        return out
    }

    /**
     * Typical pixel-level noise of the area selected by [include], as a robust standard deviation.
     * The median ignores real edges, so a brick wall does not count as grain.
     */
    fun grainLevel(pixels: IntArray, width: Int, height: Int, include: (Int) -> Boolean): Float {
        val histogram = IntArray(256)
        var count = 0
        for (y in 1 until height - 1) for (x in 1 until width - 1) {
            val i = y * width + x
            if (!include(i)) continue
            val mean = (luma(pixels[i - 1]) + luma(pixels[i + 1]) + luma(pixels[i - width]) + luma(pixels[i + width])) / 4f
            // Tenths of a level: clean phone photos often sit below one full step.
            histogram[(abs(luma(pixels[i]) - mean) * 10f).roundToInt().coerceAtMost(255)]++
            count++
        }
        if (count < 32) return 0f
        var left = count / 2
        for (bin in histogram.indices) {
            left -= histogram[bin]
            // 1.4826 turns a median deviation into sigma; the 4-neighbour mean inflates it by sqrt(1.25).
            if (left <= 0) return bin / 10f * 1.4826f / 1.118f
        }
        return 0f
    }

    private fun luma(c: Int): Float =
        (54 * ((c ushr 16) and 255) + 183 * ((c ushr 8) and 255) + 19 * (c and 255)) / 256f

    /** Deterministic noise so the preview and the exported file always match. */
    fun noise(x: Int, y: Int): Float {
        fun hash(seed: Int): Float {
            var n = x * 374761393 + y * 668265263 + seed * 1274126177
            n = (n xor (n ushr 13)) * 1274126177
            return ((n xor (n ushr 16)) and 0xFFFF) / 65535f
        }
        // Three uniforms are close enough to a bell curve; scaled to a standard deviation of 1.
        return (hash(1) + hash(2) + hash(3) - 1.5f) * 2f
    }

    /** Pixel position in the turned/mirrored view, mapped back onto the original photo. */
    fun orientedToSource(x: Float, y: Float, rotationDeg: Int, flipH: Boolean, flipV: Boolean): Pair<Float, Float> {
        val u = if (flipH) 1f - x else x
        val v = if (flipV) 1f - y else y
        return when (((rotationDeg % 360) + 360) % 360) {
            90 -> v to 1f - u
            180 -> 1f - u to 1f - v
            270 -> 1f - v to u
            else -> u to v
        }
    }

    /** A roughly closed loop drawn around something means "all of this", not just the outline. */
    fun isClosedLoop(points: List<Pair<Float, Float>>, aspect: Float, brush: Float): Boolean {
        if (points.size < 8) return false
        var perimeter = 0f
        var area = 0f
        for (i in points.indices) {
            val (x0, y0) = points[i]
            val (x1, y1) = points[(i + 1) % points.size]
            if (i < points.lastIndex) {
                val dx = (x1 - x0) * aspect
                perimeter += sqrt(dx * dx + (y1 - y0) * (y1 - y0))
            }
            area += (x0 * y1 - x1 * y0) * aspect
        }
        val dx = (points.first().first - points.last().first) * aspect
        val dy = points.first().second - points.last().second
        val gap = sqrt(dx * dx + dy * dy)
        return gap < max(brush * 1.2f, perimeter * 0.18f) && abs(area) / 2f > brush * brush * 2.5f
    }

    /**
     * Which detected people are bystanders. The subject is the biggest, most central one; anyone of
     * comparable size is treated as part of the group and never suggested for removal.
     */
    fun pickBackgroundPeople(boxes: List<PersonMemoryEngine.FaceBox>): List<Int> {
        if (boxes.size < 2) return emptyList()
        fun weight(b: PersonMemoryEngine.FaceBox): Float {
            val dx = b.centerX - 0.5f
            return b.area * (1f - min(0.5f, abs(dx)))
        }
        val main = boxes.indices.maxBy { weight(boxes[it]) }
        val limit = boxes[main].height * 0.62f
        return boxes.indices.filter { i ->
            i != main && boxes[i].height < limit && boxes[i].area < boxes[main].area * 0.42f
        }.sortedByDescending { boxes[it].area }.take(6)
    }
}

/**
 * On-device generative remove. Capable phones run LaMa, whose fills stay calm on big holes;
 * smaller ones run MI-GAN, a sixth of the size. The model only invents the selected pixels.
 */
internal object ObjectEraserEngine {
    class LowMemory : Exception()

    private const val SIDE = 512
    private const val MAX_PATCH = 1600
    private val inference = Mutex()

    suspend fun erase(source: Bitmap, mask: EraseMask, models: AiModelPackManager): List<ErasePatch> =
        withContext(Dispatchers.Default) {
            inference.withLock {
                val file = models.verifiedEraserModel()
                if (!models.eraserMemoryAvailable()) throw LowMemory()
                val grow = (max(mask.width, mask.height) * 0.006f).roundToInt().coerceAtLeast(2)
                val grown = EraseMask(mask.width, mask.height, EraserMath.dilate(mask.values, mask.width, mask.height, grow))
                val regions = EraserMath.findRegions(grown, mergeDistance = grow * 3)
                if (regions.isEmpty()) return@withLock emptyList()

                val env = OrtEnvironment.getEnvironment()
                OnnxRuntimeSupport.createSessionWithFallback(
                    env, file.absolutePath, hasStaticShape = false, minimizeMemory = true
                ).use { session ->
                    // Later regions must see earlier fills, or an object could reappear in the next hole.
                    val work = source.copy(Bitmap.Config.ARGB_8888, true)
                    try {
                        regions.map { region ->
                            ensureActive()
                            val patch = fill(env, session, work, grown, region, models.eraserUsesLama)
                            Canvas(work).drawPatch(patch, work.width, work.height)
                            patch
                        }
                    } finally {
                        work.recycle()
                    }
                }
            }
        }

    private fun fill(
        env: OrtEnvironment,
        session: OrtSession,
        photo: Bitmap,
        mask: EraseMask,
        region: PixelBox,
        lama: Boolean
    ): ErasePatch {
        val sx = photo.width.toFloat() / mask.width
        val sy = photo.height.toFloat() / mask.height
        val target = PixelBox(
            (region.left * sx).toInt().coerceIn(0, photo.width - 1),
            (region.top * sy).toInt().coerceIn(0, photo.height - 1),
            (region.right * sx).roundToInt().coerceIn(1, photo.width),
            (region.bottom * sy).roundToInt().coerceIn(1, photo.height)
        )
        val window = EraserMath.contextWindow(target, photo.width, photo.height)
        val input = resample(photo, window, SIDE, SIDE)
        val pixels = IntArray(SIDE * SIDE)
        input.getPixels(pixels, 0, SIDE, 0, 0, SIDE, SIDE)
        input.recycle()
        // Everything selected inside the window is a hole, including parts of neighbouring regions.
        val hole = FloatArray(SIDE * SIDE) { i ->
            val px = window.left + (i % SIDE + 0.5f) / SIDE * window.width
            val py = window.top + (i / SIDE + 0.5f) / SIDE * window.height
            if (sample(mask, px / sx, py / sy) >= EraseMask.ON) 1f else 0f
        }
        val filled = if (lama) runLama(env, session, pixels, hole) else runMiGan(env, session, pixels, hole)

        val margin = max(4, (max(window.width, window.height) * 0.012f).roundToInt())
        val out = PixelBox(
            max(window.left, target.left - margin), max(window.top, target.top - margin),
            min(window.right, target.right + margin), min(window.bottom, target.bottom + margin)
        )
        val scale = min(1f, MAX_PATCH.toFloat() / max(out.width, out.height))
        val pw = (out.width * scale).roundToInt().coerceAtLeast(1)
        val ph = (out.height * scale).roundToInt().coerceAtLeast(1)

        val generated = Bitmap.createBitmap(filled, SIDE, SIDE, Bitmap.Config.ARGB_8888)
        val patch = Bitmap.createBitmap(pw, ph, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(patch)
        canvas.scale(pw.toFloat() / out.width, ph.toFloat() / out.height)
        canvas.drawBitmap(
            generated, null,
            RectF(
                (window.left - out.left).toFloat(), (window.top - out.top).toFloat(),
                (window.right - out.left).toFloat(), (window.bottom - out.top).toFloat()
            ),
            Paint(Paint.FILTER_BITMAP_FLAG)
        )
        generated.recycle()

        val color = IntArray(pw * ph)
        patch.getPixels(color, 0, pw, 0, 0, pw, ph)
        val selected = FloatArray(pw * ph) { i ->
            val px = out.left + (i % pw + 0.5f) / scale
            val py = out.top + (i / pw + 0.5f) / scale
            sample(mask, px / sx, py / sy)
        }
        val alpha = EraserMath.feather(selected, pw, ph, max(2, (margin * scale * 0.5f).roundToInt()))
        // A fill with no grain at all is what gives most erasers away. Match the photo around it.
        val around = resample(photo, out, pw, ph)
        val original = IntArray(pw * ph)
        around.getPixels(original, 0, pw, 0, 0, pw, ph)
        around.recycle()
        val outside = EraserMath.grainLevel(original, pw, ph) { alpha[it] <= 0.02f }
        val inside = EraserMath.grainLevel(color, pw, ph) { alpha[it] >= 0.98f }
        val sigma = sqrt(max(0f, outside * outside - inside * inside)).coerceAtMost(7f)
        for (i in color.indices) {
            val a = (alpha[i] * 255f).roundToInt().coerceIn(0, 255)
            val n = if (sigma > 0.4f) (EraserMath.noise(i % pw, i / pw) * sigma).roundToInt() else 0
            val c = color[i]
            val r = (((c ushr 16) and 255) + n).coerceIn(0, 255)
            val g = (((c ushr 8) and 255) + n).coerceIn(0, 255)
            val b = ((c and 255) + n).coerceIn(0, 255)
            color[i] = (a shl 24) or (r shl 16) or (g shl 8) or b
        }
        patch.setPixels(color, 0, pw, 0, 0, pw, ph)
        return ErasePatch(
            out.left.toFloat() / photo.width, out.top.toFloat() / photo.height,
            out.right.toFloat() / photo.width, out.bottom.toFloat() / photo.height, patch
        )
    }

    private fun runLama(env: OrtEnvironment, session: OrtSession, pixels: IntArray, hole: FloatArray): IntArray {
        val n = SIDE * SIDE
        val rgb = ByteBuffer.allocateDirect(n * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (i in 0 until n) {
            val c = pixels[i]
            rgb.put(i, ((c ushr 16) and 255) / 255f)
            rgb.put(i + n, ((c ushr 8) and 255) / 255f)
            rgb.put(i + 2 * n, (c and 255) / 255f)
        }
        val holes = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        holes.put(hole)
        holes.rewind()
        val side = SIDE.toLong()
        OnnxTensor.createTensor(env, rgb, longArrayOf(1, 3, side, side)).use { image ->
            OnnxTensor.createTensor(env, holes, longArrayOf(1, 1, side, side)).use { mask ->
                session.run(mapOf("image" to image, "mask" to mask)).use { result ->
                    val out = (result[0] as OnnxTensor).floatBuffer
                    check(out.remaining() == n * 3) { "Unexpected eraser output" }
                    return IntArray(n) { i -> argb(out.get(i), out.get(i + n), out.get(i + 2 * n)) }
                }
            }
        }
    }

    private fun runMiGan(env: OrtEnvironment, session: OrtSession, pixels: IntArray, hole: FloatArray): IntArray {
        val n = SIDE * SIDE
        val rgb = ByteBuffer.allocateDirect(n * 3)
        for (i in 0 until n) {
            val c = pixels[i]
            rgb.put(i, (c ushr 16).toByte())
            rgb.put(i + n, (c ushr 8).toByte())
            rgb.put(i + 2 * n, c.toByte())
        }
        // This model reads the mask the other way round: 255 is known, 0 is the hole.
        val known = ByteBuffer.allocateDirect(n)
        for (i in 0 until n) known.put(i, if (hole[i] > 0f) 0 else -1)
        val side = SIDE.toLong()
        val type = ai.onnxruntime.OnnxJavaType.UINT8
        OnnxTensor.createTensor(env, rgb, longArrayOf(1, 3, side, side), type).use { image ->
            OnnxTensor.createTensor(env, known, longArrayOf(1, 1, side, side), type).use { mask ->
                session.run(mapOf("image" to image, "mask" to mask)).use { result ->
                    val out = (result[0] as OnnxTensor).byteBuffer
                    check(out.remaining() == n * 3) { "Unexpected eraser output" }
                    fun at(i: Int) = (out.get(i).toInt() and 255).toFloat()
                    return IntArray(n) { i -> argb(at(i), at(i + n), at(i + 2 * n)) }
                }
            }
        }
    }

    private fun argb(r: Float, g: Float, b: Float): Int =
        (255 shl 24) or (r.roundToInt().coerceIn(0, 255) shl 16) or
            (g.roundToInt().coerceIn(0, 255) shl 8) or b.roundToInt().coerceIn(0, 255)

    private fun sample(mask: EraseMask, x: Float, y: Float): Float {
        val fx = (x - 0.5f).coerceIn(0f, mask.width - 1f)
        val fy = (y - 0.5f).coerceIn(0f, mask.height - 1f)
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = min(x0 + 1, mask.width - 1)
        val y1 = min(y0 + 1, mask.height - 1)
        val tx = fx - x0
        val ty = fy - y0
        val v = mask.values
        val top = v[y0 * mask.width + x0] * (1 - tx) + v[y0 * mask.width + x1] * tx
        val bottom = v[y1 * mask.width + x0] * (1 - tx) + v[y1 * mask.width + x1] * tx
        return top * (1 - ty) + bottom * ty
    }

    /** Halves in steps first: a single bilinear pass skips pixels when shrinking more than 2x. */
    private fun resample(photo: Bitmap, box: PixelBox, width: Int, height: Int): Bitmap {
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        var w = width
        var h = height
        while (w * 2 <= box.width && h * 2 <= box.height) {
            w *= 2
            h *= 2
        }
        var current = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(current).drawBitmap(photo, Rect(box.left, box.top, box.right, box.bottom), Rect(0, 0, w, h), paint)
        while (w > width) {
            w /= 2
            h /= 2
            val next = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            Canvas(next).drawBitmap(current, null, Rect(0, 0, w, h), paint)
            current.recycle()
            current = next
        }
        return current
    }

    private fun Canvas.drawPatch(patch: ErasePatch, width: Int, height: Int) {
        drawBitmap(
            patch.bitmap, null,
            RectF(patch.left * width, patch.top * height, patch.right * width, patch.bottom * height),
            Paint(Paint.FILTER_BITMAP_FLAG)
        )
    }

    /** Works at any size, so the 2200px preview and the full-resolution export look the same. */
    fun applyPatches(target: Bitmap, patches: List<ErasePatch>) {
        val canvas = Canvas(target)
        for (patch in patches) canvas.drawPatch(patch, target.width, target.height)
    }
}
