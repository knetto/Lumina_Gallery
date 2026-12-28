package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import androidx.compose.ui.geometry.Offset
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

internal enum class InkKind { PEN, MARKER, BLUR }
internal enum class ShapeKind(val label: String) { ARROW("Arrow"), LINE("Line"), RECT("Box"), ELLIPSE("Circle") }
internal enum class LabelStyle(val label: String) { BOX("Box"), PLAIN("Plain"), OUTLINE("Outline"), SOFT("Glass") }

internal enum class LabelFont(val label: String, private val family: String, private val style: Int) {
    BOLD("Bold", "sans-serif", Typeface.BOLD),
    CLEAN("Clean", "sans-serif", Typeface.NORMAL),
    SERIF("Serif", "serif", Typeface.BOLD),
    HAND("Hand", "cursive", Typeface.NORMAL),
    NARROW("Narrow", "sans-serif-condensed", Typeface.BOLD),
    TYPE("Type", "monospace", Typeface.NORMAL);

    val typeface: Typeface by lazy(LazyThreadSafetyMode.PUBLICATION) { Typeface.create(family, style) }
}

/**
 * Something drawn on a photo or video. Places are fractions of the whole picture, sizes are
 * fractions of its short side, so the same item looks the same on screen and in the saved file.
 */
internal sealed interface MarkupItem {
    val id: Long
    val argb: Int

    fun recolored(argb: Int): MarkupItem
    fun moved(dx: Float, dy: Float): MarkupItem

    /** [ratio] is width / height of the picture. Fractions are not square, angles are. */
    fun scaledAndTurned(scale: Float, degrees: Float, ratio: Float): MarkupItem
    fun remapped(change: PictureTurn): MarkupItem
    fun withId(id: Long): MarkupItem
}

/** Quarter turns and mirrors of the whole picture, for everything that is placed on it. */
internal enum class PictureTurn(val map: (Offset) -> Offset) {
    RIGHT({ Offset(1f - it.y, it.x) }),
    LEFT({ Offset(it.y, 1f - it.x) }),
    MIRROR({ Offset(1f - it.x, it.y) }),
    FLIP({ Offset(it.x, 1f - it.y) });

    fun angle(degrees: Float): Float = when (this) {
        RIGHT -> degrees + 90f
        LEFT -> degrees - 90f
        MIRROR, FLIP -> -degrees
    }
}

internal data class Ink(
    override val id: Long,
    val kind: InkKind,
    override val argb: Int,
    val width: Float,
    val points: List<Offset>
) : MarkupItem {
    override fun recolored(argb: Int) = copy(argb = argb)
    override fun moved(dx: Float, dy: Float) = copy(points = points.map { it + Offset(dx, dy) })
    override fun scaledAndTurned(scale: Float, degrees: Float, ratio: Float): Ink {
        // The average point stays put while turning. The middle of the bounding box would creep away.
        val c = Offset(points.sumOf { it.x.toDouble() }.toFloat() / points.size, points.sumOf { it.y.toDouble() }.toFloat() / points.size)
        return copy(points = points.map { it.around(c, scale, degrees, ratio) }, width = (width * scale).coerceIn(0.002f, 0.3f))
    }
    override fun remapped(change: PictureTurn) = copy(points = points.map(change.map))
    override fun withId(id: Long) = copy(id = id)
}

internal data class Shape(
    override val id: Long,
    val kind: ShapeKind,
    override val argb: Int,
    val width: Float,
    val from: Offset,
    val to: Offset,
    val filled: Boolean = false,
    /** Only boxes and circles. A line or arrow turns by moving its ends. */
    val angle: Float = 0f
) : MarkupItem {
    val isLine: Boolean get() = kind == ShapeKind.ARROW || kind == ShapeKind.LINE
    val center: Offset get() = (from + to) / 2f
    override fun recolored(argb: Int) = copy(argb = argb)
    override fun moved(dx: Float, dy: Float) = copy(from = from + Offset(dx, dy), to = to + Offset(dx, dy))
    override fun scaledAndTurned(scale: Float, degrees: Float, ratio: Float): Shape {
        val turn = if (isLine) degrees else 0f
        return copy(
            from = from.around(center, scale, turn, ratio), to = to.around(center, scale, turn, ratio),
            angle = if (isLine) 0f else angle + degrees
        )
    }
    override fun remapped(change: PictureTurn) = copy(
        from = change.map(from), to = change.map(to),
        // The corners already turned along with the picture.
        angle = if (change == PictureTurn.MIRROR || change == PictureTurn.FLIP) -angle else angle
    )
    override fun withId(id: Long) = copy(id = id)
}

internal data class Label(
    override val id: Long,
    val text: String,
    override val argb: Int,
    val center: Offset = Offset(0.5f, 0.5f),
    val size: Float = 0.09f,
    val angle: Float = 0f,
    val font: LabelFont = LabelFont.BOLD,
    val style: LabelStyle = LabelStyle.BOX,
    val emoji: Boolean = false
) : MarkupItem {
    override fun recolored(argb: Int) = copy(argb = argb)
    override fun moved(dx: Float, dy: Float) =
        copy(center = Offset((center.x + dx).coerceIn(0f, 1f), (center.y + dy).coerceIn(0f, 1f)))
    override fun scaledAndTurned(scale: Float, degrees: Float, ratio: Float) =
        copy(size = (size * scale).coerceIn(0.02f, 1.2f), angle = angle + degrees)
    // Mirroring a photo should not make its captions unreadable, so only their place changes.
    override fun remapped(change: PictureTurn) = copy(center = change.map(center), angle = change.angle(angle))
    override fun withId(id: Long) = copy(id = id)
}

private fun Offset.around(c: Offset, scale: Float, degrees: Float, ratio: Float): Offset {
    val r = Math.toRadians(degrees.toDouble())
    val dx = (x - c.x) * ratio * scale
    val dy = (y - c.y) * scale
    return Offset(
        c.x + (dx * cos(r) - dy * sin(r)).toFloat() / ratio,
        c.y + (dx * sin(r) + dy * cos(r)).toFloat()
    )
}

/** The tight box around an item in pixels, turned with it. */
internal class MarkupBox(val center: Offset, val halfW: Float, val halfH: Float, val degrees: Float) {
    /** From pixels to the item's own straight axes, measured from its centre. */
    fun local(at: Offset): Offset {
        val r = Math.toRadians(-degrees.toDouble())
        val d = at - center
        return Offset((d.x * cos(r) - d.y * sin(r)).toFloat(), (d.x * sin(r) + d.y * cos(r)).toFloat())
    }

    fun corner(sx: Float, sy: Float): Offset {
        val r = Math.toRadians(degrees.toDouble())
        val x = halfW * sx
        val y = halfH * sy
        return center + Offset((x * cos(r) - y * sin(r)).toFloat(), (x * sin(r) + y * cos(r)).toFloat())
    }

    fun contains(at: Offset, slack: Float): Boolean = local(at).let { abs(it.x) <= halfW + slack && abs(it.y) <= halfH + slack }
}

/** Long captions break between words, so they never run off the picture. */
internal fun captionLines(text: String, most: Int = 22): List<String> = text.trim().lines().flatMap { line ->
    val out = mutableListOf<String>()
    var now = ""
    for (word in line.split(' ')) {
        if (now.isEmpty()) now = word
        else if (now.length + 1 + word.length <= most) now += " $word"
        else {
            out += now
            now = word
        }
    }
    out + now
}

/** Black or white, whichever is easier to read on [argb]. */
internal fun readableOn(argb: Int): Int {
    val luma = 0.299f * ((argb shr 16) and 255) + 0.587f * ((argb shr 8) and 255) + 0.114f * (argb and 255)
    return if (luma > 150f) 0xFF101318.toInt() else 0xFFFFFFFF.toInt()
}

/** Draws every item, on screen and into the saved file alike. */
internal object MarkupPainter {
    const val MARKER_ALPHA = 118
    const val BLUR_WIDTH = 2.2f

    private fun ink() = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    /** The canvas has to be moved so that the picture runs from (0, 0) to ([w], [h]). */
    fun draw(canvas: Canvas, items: List<MarkupItem>, w: Float, h: Float, blurred: Bitmap? = null) {
        // What is hidden has to stay hidden, but may not cover the drawings.
        items.forEach { if (it is Ink && it.kind == InkKind.BLUR) drawInk(canvas, it, w, h, blurred) }
        items.forEach { item ->
            when (item) {
                is Ink -> if (item.kind != InkKind.BLUR) drawInk(canvas, item, w, h, null)
                is Shape -> drawShape(canvas, item, w, h)
                is Label -> drawLabel(canvas, item, w, h)
            }
        }
    }

    /** A line that follows the finger in smooth curves instead of straight pieces. */
    fun smoothPath(points: List<Offset>, w: Float, h: Float): Path = Path().apply {
        val first = points.firstOrNull() ?: return@apply
        moveTo(first.x * w, first.y * h)
        if (points.size == 1) lineTo(first.x * w + 0.01f, first.y * h)
        for (i in 1 until points.lastIndex) {
            val a = points[i]
            val b = points[i + 1]
            quadTo(a.x * w, a.y * h, (a.x + b.x) / 2f * w, (a.y + b.y) / 2f * h)
        }
        if (points.size > 1) points.last().let { lineTo(it.x * w, it.y * h) }
    }

    private fun drawInk(canvas: Canvas, item: Ink, w: Float, h: Float, blurred: Bitmap?) {
        val paint = ink().apply {
            strokeWidth = item.width * min(w, h)
            color = item.argb
        }
        when (item.kind) {
            InkKind.PEN -> Unit
            InkKind.MARKER -> {
                paint.strokeWidth *= 2.1f
                paint.alpha = MARKER_ALPHA
            }
            InkKind.BLUR -> {
                paint.strokeWidth *= BLUR_WIDTH
                if (blurred == null) paint.color = 0xFF808080.toInt()
                else {
                    paint.isFilterBitmap = true
                    paint.shader = BitmapShader(blurred, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP).apply {
                        setLocalMatrix(Matrix().apply { setScale(w / blurred.width, h / blurred.height) })
                    }
                }
            }
        }
        canvas.drawPath(smoothPath(item.points, w, h), paint)
    }

    private fun drawShape(canvas: Canvas, item: Shape, w: Float, h: Float) {
        val short = min(w, h)
        val paint = ink().apply {
            strokeWidth = item.width * short
            color = item.argb
        }
        val ax = item.from.x * w
        val ay = item.from.y * h
        val bx = item.to.x * w
        val by = item.to.y * h
        when (item.kind) {
            ShapeKind.LINE -> canvas.drawLine(ax, ay, bx, by, paint)
            ShapeKind.ARROW -> {
                val length = hypot(bx - ax, by - ay)
                if (length < 1f) return
                val head = min(max(paint.strokeWidth * 3.4f, short * 0.035f), length * 0.6f)
                val angle = atan2(by - ay, bx - ax)
                fun side(turn: Double) = Offset(
                    (bx - head * cos(angle + turn)).toFloat(), (by - head * sin(angle + turn)).toFloat()
                )
                val left = side(PI / 6.5)
                val right = side(-PI / 6.5)
                canvas.drawLine(ax, ay, bx - head * 0.7f * cos(angle), by - head * 0.7f * sin(angle), paint)
                val tip = Path().apply {
                    moveTo(bx, by)
                    lineTo(left.x, left.y)
                    lineTo(right.x, right.y)
                    close()
                }
                paint.style = Paint.Style.FILL_AND_STROKE
                paint.strokeWidth *= 0.5f
                canvas.drawPath(tip, paint)
            }
            ShapeKind.RECT, ShapeKind.ELLIPSE -> {
                val box = RectF(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
                if (item.filled) paint.style = Paint.Style.FILL_AND_STROKE
                canvas.save()
                canvas.rotate(item.angle, box.centerX(), box.centerY())
                if (item.kind == ShapeKind.ELLIPSE) canvas.drawOval(box, paint)
                else (min(box.width(), box.height()) * 0.08f).let { canvas.drawRoundRect(box, it, it, paint) }
                canvas.restore()
            }
        }
    }

    private class Caption(val paint: Paint, val lines: List<String>, val textW: Float, val lineH: Float, val padX: Float, val padY: Float)

    private fun caption(item: Label, w: Float, h: Float): Caption {
        val px = item.size * min(w, h)
        // Measured large and scaled down: letter widths round on tiny sizes and would differ from the saved file.
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
            textSize = px
            textAlign = Paint.Align.CENTER
            typeface = item.font.typeface
        }
        val lines = if (item.emoji) listOf(item.text) else captionLines(item.text)
        val m = paint.fontMetrics
        val roomy = !item.emoji && (item.style == LabelStyle.BOX || item.style == LabelStyle.SOFT)
        return Caption(
            paint, lines, lines.maxOf { paint.measureText(it) }, (m.descent - m.ascent) * if (lines.size > 1) 0.96f else 1f,
            padX = px * if (roomy) 0.36f else 0.08f, padY = px * if (roomy) 0.12f else 0f
        )
    }

    private fun drawLabel(canvas: Canvas, item: Label, w: Float, h: Float) {
        val c = caption(item, w, h)
        val px = c.paint.textSize
        val halfH = c.lineH * c.lines.size / 2f + c.padY
        val halfW = c.textW / 2f + c.padX
        canvas.save()
        canvas.translate(item.center.x * w, item.center.y * h)
        canvas.rotate(item.angle)
        var ink = item.argb
        if (!item.emoji) when (item.style) {
            LabelStyle.BOX, LabelStyle.SOFT -> {
                val back = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = if (item.style == LabelStyle.BOX) item.argb else 0x8C0C0F14.toInt()
                }
                canvas.drawRoundRect(RectF(-halfW, -halfH, halfW, halfH), px * 0.28f, px * 0.28f, back)
                if (item.style == LabelStyle.BOX) ink = readableOn(item.argb)
            }
            LabelStyle.PLAIN -> c.paint.setShadowLayer(px * 0.12f, 0f, px * 0.03f, 0x99000000.toInt())
            LabelStyle.OUTLINE -> Unit
        }
        val m = c.paint.fontMetrics
        fun lines(paint: Paint) = c.lines.forEachIndexed { i, line ->
            val middle = (i - (c.lines.size - 1) / 2f) * c.lineH
            canvas.drawText(line, 0f, middle - (m.ascent + m.descent) / 2f, paint)
        }
        if (!item.emoji && item.style == LabelStyle.OUTLINE) {
            lines(Paint(c.paint).apply {
                style = Paint.Style.STROKE
                strokeWidth = px * 0.16f
                strokeJoin = Paint.Join.ROUND
                color = readableOn(item.argb)
            })
        }
        c.paint.color = ink
        lines(c.paint)
        canvas.restore()
    }

    fun boxOf(item: MarkupItem, w: Float, h: Float): MarkupBox = when (item) {
        is Label -> caption(item, w, h).let {
            MarkupBox(Offset(item.center.x * w, item.center.y * h), it.textW / 2f + it.padX, it.lineH * it.lines.size / 2f + it.padY, item.angle)
        }
        is Shape -> {
            val pad = item.width * min(w, h) / 2f
            MarkupBox(
                Offset(item.center.x * w, item.center.y * h),
                abs(item.to.x - item.from.x) * w / 2f + pad, abs(item.to.y - item.from.y) * h / 2f + pad, item.angle
            )
        }
        is Ink -> {
            val pad = item.width * min(w, h) / 2f
            val l = item.points.minOf { it.x } * w
            val r = item.points.maxOf { it.x } * w
            val t = item.points.minOf { it.y } * h
            val b = item.points.maxOf { it.y } * h
            MarkupBox(Offset((l + r) / 2f, (t + b) / 2f), (r - l) / 2f + pad, (b - t) / 2f + pad, 0f)
        }
    }

    /** The topmost item under a finger. [slack] is how far off a touch may be, in pixels. */
    fun hit(items: List<MarkupItem>, at: Offset, w: Float, h: Float, slack: Float): MarkupItem? = items.lastOrNull { touches(it, at, w, h, slack) }

    fun touches(item: MarkupItem, at: Offset, w: Float, h: Float, slack: Float): Boolean = when (item) {
        is Label -> boxOf(item, w, h).contains(at, slack)
        is Shape -> {
            val a = Offset(item.from.x * w, item.from.y * h)
            val b = Offset(item.to.x * w, item.to.y * h)
            val reach = slack + item.width * min(w, h) / 2f
            if (item.isLine) distanceToLine(at, a, b) <= reach
            else {
                val box = boxOf(item, w, h)
                val inner = box.local(at)
                box.contains(at, slack) &&
                    (item.filled || abs(inner.x) >= box.halfW - 2 * reach || abs(inner.y) >= box.halfH - 2 * reach || item.kind == ShapeKind.ELLIPSE)
            }
        }
        is Ink -> {
            val thick = when (item.kind) { InkKind.PEN -> 1f; InkKind.MARKER -> 2.1f; InkKind.BLUR -> BLUR_WIDTH }
            val reach = slack + item.width * thick * min(w, h) / 2f
            val points = item.points.map { Offset(it.x * w, it.y * h) }
            if (points.size == 1) (points[0] - at).getDistance() <= reach
            else (1 until points.size).any { distanceToLine(at, points[it - 1], points[it]) <= reach }
        }
    }

    private fun distanceToLine(p: Offset, a: Offset, b: Offset): Float {
        val ab = b - a
        val length = ab.x * ab.x + ab.y * ab.y
        if (length < 1e-6f) return (p - a).getDistance()
        val t = (((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / length).coerceIn(0f, 1f)
        return (p - Offset(a.x + ab.x * t, a.y + ab.y * t)).getDistance()
    }

    /** A tiny copy of the picture as it is shown. Stretched out again it hides faces and text for good. */
    fun blurredCopy(picture: Bitmap, geometry: Matrix): Bitmap {
        val scale = BLUR_CELLS / min(picture.width, picture.height).toFloat()
        val w = (picture.width * scale).roundToInt().coerceAtLeast(4)
        val h = (picture.height * scale).roundToInt().coerceAtLeast(4)
        // Halving again and again averages every pixel. One big step would skip most of them and let sharp detail through.
        var size = 1
        while (w * size * 2 <= picture.width * 0.75f) size *= 2
        var step = Bitmap.createBitmap(w * size, h * size, Bitmap.Config.ARGB_8888)
        val m = Matrix(geometry).apply { postScale(step.width / picture.width.toFloat(), step.height / picture.height.toFloat()) }
        Canvas(step).drawBitmap(picture, m, Paint(Paint.FILTER_BITMAP_FLAG))
        while (size > 1) {
            size /= 2
            val half = Bitmap.createScaledBitmap(step, w * size, h * size, true)
            if (half !== step) step.recycle()
            step = half
        }
        return step
    }

    private const val BLUR_CELLS = 26f
}
