package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.min
import kotlin.math.roundToInt

/** Separate light and colour for the subject and for what is behind it. Applied before the edits for the whole photo. */
internal data class AreaEdits(
    val subject: PhotoEditRecipe = PhotoEditRecipe(),
    val background: PhotoEditRecipe = PhotoEditRecipe()
) {
    val active: Boolean get() = !subject.isNeutral || !background.isNeutral

    fun of(area: AdjustArea): PhotoEditRecipe = if (area == AdjustArea.BACKGROUND) background else subject

    // Clarity, grain and the like look at neighbouring pixels, which would leak across the outline.
    fun with(area: AdjustArea, recipe: PhotoEditRecipe): AreaEdits =
        if (area == AdjustArea.BACKGROUND) copy(background = videoColor(recipe)) else copy(subject = videoColor(recipe))

    /** [mask] is grey: white is subject. It may be smaller than the photo, but must be turned the same way. */
    suspend fun render(source: Bitmap, mask: Bitmap, owned: Boolean = false): Bitmap {
        if (!active) return source
        val context = currentCoroutineContext()
        val out = if (owned && source.isMutable && source.config == Bitmap.Config.ARGB_8888) source
            else source.copy(Bitmap.Config.ARGB_8888, true)
        val w = out.width
        val rows = min(out.height, 160)
        val strip = Bitmap.createBitmap(w, rows, Bitmap.Config.ARGB_8888)
        try {
            val canvas = Canvas(strip)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG)
            val inside = IntArray(w * rows)
            val outside = IntArray(w * rows)
            val weight = IntArray(w * rows)
            for (y in 0 until out.height step rows) {
                context.ensureActive()
                val count = min(rows, out.height - y)
                canvas.drawBitmap(mask, Matrix().apply {
                    setScale(w / mask.width.toFloat(), out.height / mask.height.toFloat())
                    postTranslate(0f, -y.toFloat())
                }, paint)
                strip.getPixels(weight, 0, w, 0, 0, w, count)
                out.getPixels(inside, 0, w, 0, y, w, count)
                inside.copyInto(outside)
                if (!subject.isNeutral) PhotoColorEngine.applyToPixels(inside, w, count, subject)
                if (!background.isNeutral) PhotoColorEngine.applyToPixels(outside, w, count, background)
                for (i in 0 until w * count) {
                    val a = weight[i] and 255
                    if (a == 0) inside[i] = outside[i] else if (a < 255) inside[i] = mix(outside[i], inside[i], a)
                }
                out.setPixels(inside, 0, w, 0, y, w, count)
            }
            return out
        } catch (error: Throwable) {
            if (out !== source) out.recycle()
            throw error
        } finally {
            strip.recycle()
        }
    }

    private fun mix(from: Int, to: Int, a: Int): Int {
        fun part(shift: Int): Int {
            val x = (from ushr shift) and 255
            val y = (to ushr shift) and 255
            return (x + ((y - x) * a + 127) / 255).coerceIn(0, 255) shl shift
        }
        return (from and -0x1000000) or part(16) or part(8) or part(0)
    }
}

/** Null when nothing, or simply everything, was seen as the subject. */
internal fun subjectMask(alpha: FloatArray, width: Int, height: Int): Bitmap? {
    if (width <= 0 || height <= 0 || alpha.size < width * height) return null
    var sum = 0.0
    val pixels = IntArray(width * height) { i ->
        val v = alpha[i].coerceIn(0f, 1f)
        sum += v
        val g = (v * 255f).roundToInt()
        (0xFF shl 24) or (g shl 16) or (g shl 8) or g
    }
    if (sum / pixels.size !in 0.004..0.985) return null
    return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
}

/** A veil in the accent colour over the chosen side, to show for a moment what the sliders will change. */
internal fun areaVeil(mask: Bitmap, area: AdjustArea): Bitmap {
    val pixels = IntArray(mask.width * mask.height)
    mask.getPixels(pixels, 0, mask.width, 0, 0, mask.width, mask.height)
    for (i in pixels.indices) {
        val v = (pixels[i] and 255).let { if (area == AdjustArea.BACKGROUND) 255 - it else it }
        pixels[i] = ((v * 0.62f).roundToInt() shl 24) or 0xA0EBD5
    }
    return Bitmap.createBitmap(pixels, mask.width, mask.height, Bitmap.Config.ARGB_8888)
}
