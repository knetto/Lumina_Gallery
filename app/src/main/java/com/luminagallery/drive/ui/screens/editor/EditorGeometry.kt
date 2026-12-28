package com.luminagallery.drive.ui.screens.editor

import android.graphics.Matrix
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

internal enum class CropAspect(val label: String, val ratio: Float?) {
    FREE("Free", null),
    ORIGINAL("Original", -1f),
    SQUARE("1:1", 1f),
    FOUR_FIVE("4:5", 4f / 5f),
    THREE_FOUR("3:4", 3f / 4f),
    FIVE_SEVEN("5:7", 5f / 7f),
    TWO_THREE("2:3", 2f / 3f),
    NINE_SIXTEEN("9:16", 9f / 16f),
    CINEMA("9:21", 9f / 21f);

    fun effectiveRatio(imgRatio: Float, landscape: Boolean): Float? {
        val base = ratio ?: return null
        if (base < 0f) {
            return if (landscape && imgRatio < 1f || !landscape && imgRatio > 1f) {
                if (landscape) maxOf(imgRatio, 1f / imgRatio) else minOf(imgRatio, 1f / imgRatio)
            } else imgRatio
        }
        if (base == 1f) return 1f
        return if (landscape) maxOf(base, 1f / base) else minOf(base, 1f / base)
    }

    fun displayLabel(landscape: Boolean): String = when (this) {
        FREE, ORIGINAL, SQUARE -> label
        FOUR_FIVE -> if (landscape) "5:4" else "4:5"
        THREE_FOUR -> if (landscape) "4:3" else "3:4"
        FIVE_SEVEN -> if (landscape) "7:5" else "5:7"
        TWO_THREE -> if (landscape) "3:2" else "2:3"
        NINE_SIXTEEN -> if (landscape) "16:9" else "9:16"
        CINEMA -> if (landscape) "21:9" else "9:21"
    }
}

internal enum class CropHandle {
    TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT,
    TOP, BOTTOM, LEFT, RIGHT,
    MOVE
}

internal data class CropRectNorm(
    val left: Float = 0f,
    val top: Float = 0f,
    val right: Float = 1f,
    val bottom: Float = 1f
) {
    val isCropped: Boolean
        get() = left > 0.001f || top > 0.001f || right < 0.999f || bottom < 0.999f

    /** The kept part on screen, when the whole picture is drawn in [picture]. */
    fun inside(picture: Rect): Rect = Rect(
        picture.left + left * picture.width, picture.top + top * picture.height,
        picture.left + right * picture.width, picture.top + bottom * picture.height
    )
}

internal const val MIN_CROP = 0.06f

/** Where the whole picture has to be drawn so that its kept part fills the view. */
internal fun cropViewRect(crop: CropRectNorm, viewW: Float, viewH: Float, imageRatio: Float, margin: Float): Rect {
    if (viewW <= 2 * margin || viewH <= 2 * margin || imageRatio <= 0f) return Rect.Zero
    val w = (crop.right - crop.left).coerceAtLeast(0.01f) * imageRatio
    val h = (crop.bottom - crop.top).coerceAtLeast(0.01f)
    val fullH = min((viewW - 2 * margin) / w, (viewH - 2 * margin) / h)
    val fullW = fullH * imageRatio
    val left = viewW / 2f - (crop.left + crop.right) / 2f * fullW
    val top = viewH / 2f - (crop.top + crop.bottom) / 2f * fullH
    return Rect(left, top, left + fullW, top + fullH)
}

/** Pinching the picture under the frame. The point between the fingers ([fx], [fy] of the frame) stays put. */
internal fun zoomCrop(crop: CropRectNorm, zoom: Float, fx: Float, fy: Float, minSize: Float = MIN_CROP): CropRectNorm {
    val w = crop.right - crop.left
    val h = crop.bottom - crop.top
    if (w <= 0f || h <= 0f || zoom <= 0f) return crop
    // Both sides change by the same factor, so a chosen ratio stays exact.
    val most = min(1f / w, 1f / h)
    val least = maxOf(minSize / w, minSize / h).coerceAtMost(most)
    val factor = (1f / zoom).coerceIn(least, most)
    val nw = min(1f, w * factor)
    val nh = min(1f, h * factor)
    val left = (crop.left + fx * (w - nw)).coerceIn(0f, 1f - nw)
    val top = (crop.top + fy * (h - nh)).coerceIn(0f, 1f - nh)
    return CropRectNorm(left, top, left + nw, top + nh)
}

/** The handle under a finger, corners first. Null means the finger is on the picture. */
internal fun cropHandleAt(at: Offset, frame: Rect, reach: Float): CropHandle? {
    // On a tiny frame the handles may not swallow the middle.
    val near = min(reach, min(frame.width, frame.height) * 0.42f).coerceAtLeast(reach * 0.5f)
    fun close(x: Float, y: Float) = (at - Offset(x, y)).getDistance() <= near
    val c = frame.center
    return when {
        close(frame.left, frame.top) -> CropHandle.TOP_LEFT
        close(frame.right, frame.top) -> CropHandle.TOP_RIGHT
        close(frame.left, frame.bottom) -> CropHandle.BOTTOM_LEFT
        close(frame.right, frame.bottom) -> CropHandle.BOTTOM_RIGHT
        // Whole edges can be pulled, not only the short bar in the middle.
        abs(at.y - frame.top) <= near * 0.6f && at.x in frame.left..frame.right || close(c.x, frame.top) -> CropHandle.TOP
        abs(at.y - frame.bottom) <= near * 0.6f && at.x in frame.left..frame.right || close(c.x, frame.bottom) -> CropHandle.BOTTOM
        abs(at.x - frame.left) <= near * 0.6f && at.y in frame.top..frame.bottom || close(frame.left, c.y) -> CropHandle.LEFT
        abs(at.x - frame.right) <= near * 0.6f && at.y in frame.top..frame.bottom || close(frame.right, c.y) -> CropHandle.RIGHT
        else -> null
    }
}

/**
 * Finds how far a photo has to turn so its horizon and walls are level. Looks for the angle at
 * which edges line up best. Null when nothing in the photo is clearly straight.
 */
internal fun suggestStraighten(pixels: IntArray, width: Int, height: Int, limit: Float = 10f): Float? {
    if (width < 16 || height < 16 || pixels.size < width * height) return null
    val luma = FloatArray(width * height) { i ->
        val c = pixels[i]
        0.299f * ((c ushr 16) and 255) + 0.587f * ((c ushr 8) and 255) + 0.114f * (c and 255)
    }
    val slope = kotlin.math.tan(Math.toRadians(limit + 4.0)).toFloat()
    val strength = ArrayList<Float>()
    val xs = ArrayList<Float>()
    val ys = ArrayList<Float>()
    val level = ArrayList<Boolean>()
    for (y in 1 until height - 1) for (x in 1 until width - 1) {
        fun at(dx: Int, dy: Int) = luma[(y + dy) * width + x + dx]
        val gx = at(1, -1) + 2 * at(1, 0) + at(1, 1) - at(-1, -1) - 2 * at(-1, 0) - at(-1, 1)
        val gy = at(-1, 1) + 2 * at(0, 1) + at(1, 1) - at(-1, -1) - 2 * at(0, -1) - at(1, -1)
        val g = hypot(gx, gy)
        if (g < 70f) continue
        val flat = abs(gx) <= abs(gy) * slope
        if (!flat && abs(gy) > abs(gx) * slope) continue
        strength += g
        xs += x - width / 2f
        ys += y - height / 2f
        level += flat
    }
    if (strength.size < (width + height) / 4) return null
    // The strongest edges are enough, and keep noisy grass and leaves out of the vote.
    val cut = if (strength.size > 5000) strength.sorted()[strength.size - 5000] else 0f
    val chosen = strength.indices.filter { strength[it] >= cut }
    val reach = hypot(width.toFloat(), height.toFloat()).toInt() + 2

    fun score(degrees: Float): Double {
        val r = Math.toRadians(degrees.toDouble())
        val c = cos(r).toFloat()
        val s = sin(r).toFloat()
        val rows = IntArray(reach + 1)
        val columns = IntArray(reach + 1)
        for (i in chosen) {
            if (level[i]) rows[(ys[i] * c - xs[i] * s + reach / 2f).roundToInt().coerceIn(0, reach)]++
            else columns[(xs[i] * c + ys[i] * s + reach / 2f).roundToInt().coerceIn(0, reach)]++
        }
        return rows.sumOf { it.toDouble() * it } + columns.sumOf { it.toDouble() * it }
    }

    val steps = (limit * 4).toInt()
    val scores = (-steps..steps).map { it / 4f to score(it / 4f) }
    val best = scores.maxBy { it.second }
    val typical = scores.map { it.second }.sorted()[scores.size / 2]
    if (best.second < typical * 1.35) return null
    val fine = (-3..3).map { best.first + it / 10f }.maxBy(::score)
    // The picture is tilted by this much, so it has to turn back.
    return ((-fine * 10f).roundToInt() / 10f).takeIf { abs(it) < limit - 0.3f }
}

/**
 * Computes minimum uniform zoom scale needed to keep a rotated rectangle fully inside the image
 * frame so free-angle straightening never introduces black corner triangles.
 */
internal fun computeStraightenFillScale(angleDeg: Float, width: Float, height: Float): Float {
    if (abs(angleDeg) < 0.05f || width <= 0f || height <= 0f) return 1f
    val rad = Math.toRadians(abs(angleDeg).toDouble())
    val c = cos(rad).toFloat()
    val s = sin(rad).toFloat()
    val scaleW = c + s * (height / width)
    val scaleH = c + s * (width / height)
    return maxOf(scaleW, scaleH).coerceAtLeast(1f)
}

/**
 * Computes the 8-float destination quad [TLx, TLy, TRx, TRy, BRx, BRy, BLx, BLy]
 * for planar vertical/horizontal keystone perspective correction in [-30, +30] degrees.
 */
internal fun computePerspectiveDestQuad(
    width: Float,
    height: Float,
    perspectiveV: Float,
    perspectiveH: Float
): FloatArray {
    val cx = width * 0.5f
    val cy = height * 0.5f
    val kv = (perspectiveV.coerceIn(-30f, 30f) / 30f) * 0.27f
    val kh = (perspectiveH.coerceIn(-30f, 30f) / 30f) * 0.27f
    val corners = arrayOf(-1f to -1f, 1f to -1f, 1f to 1f, -1f to 1f)
    val out = FloatArray(8)
    for (i in 0 until 4) {
        val (sx, sy) = corners[i]
        val denom = (1f + kv * sy + kh * sx).coerceAtLeast(0.42f)
        out[i * 2] = cx + (sx / denom) * cx
        out[i * 2 + 1] = cy + (sy / denom) * cy
    }
    return out
}

/**
 * Computes the exact minimum uniform scale about the image center so all four viewport corners
 * remain inside the transformed (perspective + straighten) quad without black border triangles.
 */
internal fun computeCombinedFillScale(
    width: Float,
    height: Float,
    straightenDeg: Float,
    perspectiveV: Float,
    perspectiveH: Float
): Float {
    if (width <= 0f || height <= 0f) return 1f
    val hasPerspective = abs(perspectiveV) >= 0.05f || abs(perspectiveH) >= 0.05f
    if (!hasPerspective) {
        return computeStraightenFillScale(straightenDeg, width, height)
    }
    val cx = width * 0.5f
    val cy = height * 0.5f
    val quad = computePerspectiveDestQuad(width, height, perspectiveV, perspectiveH)
    val rad = Math.toRadians(straightenDeg.toDouble())
    val cosA = cos(rad).toFloat()
    val sinA = sin(rad).toFloat()

    // Rotate quad vertices around center into relative coordinates
    val px = FloatArray(4)
    val py = FloatArray(4)
    for (i in 0 until 4) {
        val dx = quad[i * 2] - cx
        val dy = quad[i * 2 + 1] - cy
        px[i] = dx * cosA - dy * sinA
        py[i] = dx * sinA + dy * cosA
    }

    // For each viewport corner ray d = (corner - center), find maximum t such that t * d is inside quad
    val rays = arrayOf(-cx to -cy, cx to -cy, cx to cy, -cx to cy)
    var requiredScale = 1f
    for ((dx, dy) in rays) {
        var bestT = Float.POSITIVE_INFINITY
        for (i in 0 until 4) {
            val j = (i + 1) % 4
            val ex = px[j] - px[i]
            val ey = py[j] - py[i]
            // Solve t * d = P_i + u * E  =>  t * dx - u * ex = px[i], t * dy - u * ey = py[i]
            val det = -dx * ey + dy * ex
            if (abs(det) < 1e-6f) continue
            val t = (-px[i] * ey + py[i] * ex) / det
            val u = (dx * py[i] - dy * px[i]) / det
            if (t > 1e-5f && u >= -1e-4f && u <= 1f + 1e-4f) {
                if (t < bestT) bestT = t
            }
        }
        if (bestT.isFinite() && bestT > 1e-4f) {
            requiredScale = maxOf(requiredScale, 1f / bestT)
        }
    }
    return (requiredScale * 1.003f).coerceAtLeast(1f)
}

internal fun buildGeometryMatrix(
    width: Float,
    height: Float,
    straightenDeg: Float,
    perspectiveV: Float,
    perspectiveH: Float
): Matrix {
    val m = Matrix()
    if (width <= 0f || height <= 0f) return m
    val hasPerspective = abs(perspectiveV) >= 0.05f || abs(perspectiveH) >= 0.05f
    if (hasPerspective) {
        val src = floatArrayOf(0f, 0f, width, 0f, width, height, 0f, height)
        val dst = computePerspectiveDestQuad(width, height, perspectiveV, perspectiveH)
        m.setPolyToPoly(src, 0, dst, 0, 4)
    }
    val cx = width * 0.5f
    val cy = height * 0.5f
    if (abs(straightenDeg) >= 0.05f) {
        m.postRotate(straightenDeg, cx, cy)
    }
    val fillScale = computeCombinedFillScale(width, height, straightenDeg, perspectiveV, perspectiveH)
    if (abs(fillScale - 1f) > 0.0005f) {
        m.postScale(fillScale, fillScale, cx, cy)
    }
    return m
}

internal fun mapViewportToPhotoPoint(
    normX: Float,
    normY: Float,
    width: Float,
    height: Float,
    straightenDeg: Float,
    perspectiveV: Float,
    perspectiveH: Float
): Pair<Float, Float> {
    if (abs(perspectiveV) < 0.05f && abs(perspectiveH) < 0.05f) {
        return photoPoint(normX, normY, width, height, straightenDeg)
    }
    val matrix = buildGeometryMatrix(width, height, straightenDeg, perspectiveV, perspectiveH)
    val inverse = Matrix()
    if (!matrix.invert(inverse)) {
        return normX.coerceIn(0f, 1f) to normY.coerceIn(0f, 1f)
    }
    val pts = floatArrayOf(normX * width, normY * height)
    inverse.mapPoints(pts)
    return (pts[0] / width).coerceIn(0f, 1f) to (pts[1] / height).coerceIn(0f, 1f)
}

internal fun applyCropDrag(
    crop: CropRectNorm,
    handle: CropHandle,
    dx: Float,
    dy: Float,
    normRatio: Float?,
    minSize: Float = 0.12f
): CropRectNorm {
    var l = crop.left
    var t = crop.top
    var r = crop.right
    var b = crop.bottom

    if (handle == CropHandle.MOVE) {
        val w = r - l
        val h = b - t
        val nl = (l + dx).coerceIn(0f, 1f - w)
        val nt = (t + dy).coerceIn(0f, 1f - h)
        return CropRectNorm(nl, nt, nl + w, nt + h)
    }

    if (normRatio == null) {
        when (handle) {
            CropHandle.TOP_LEFT -> {
                l = (l + dx).coerceIn(0f, r - minSize)
                t = (t + dy).coerceIn(0f, b - minSize)
            }
            CropHandle.TOP_RIGHT -> {
                r = (r + dx).coerceIn(l + minSize, 1f)
                t = (t + dy).coerceIn(0f, b - minSize)
            }
            CropHandle.BOTTOM_LEFT -> {
                l = (l + dx).coerceIn(0f, r - minSize)
                b = (b + dy).coerceIn(t + minSize, 1f)
            }
            CropHandle.BOTTOM_RIGHT -> {
                r = (r + dx).coerceIn(l + minSize, 1f)
                b = (b + dy).coerceIn(t + minSize, 1f)
            }
            CropHandle.TOP -> t = (t + dy).coerceIn(0f, b - minSize)
            CropHandle.BOTTOM -> b = (b + dy).coerceIn(t + minSize, 1f)
            CropHandle.LEFT -> l = (l + dx).coerceIn(0f, r - minSize)
            CropHandle.RIGHT -> r = (r + dx).coerceIn(l + minSize, 1f)
            CropHandle.MOVE -> Unit
        }
        return CropRectNorm(l, t, r, b)
    }

    fun fitConstrained(desiredW: Float, maxW: Float, maxH: Float): Pair<Float, Float> {
        val capW = min(maxW, maxH * normRatio)
        val minW = maxOf(minSize, minSize * normRatio).coerceAtMost(capW)
        val w = desiredW.coerceIn(minW, capW)
        val h = (w / normRatio).coerceIn(minSize.coerceAtMost(maxH), maxH)
        return w to h
    }

    when (handle) {
        CropHandle.TOP_LEFT -> {
            val desiredW = if (abs(dx) >= abs(dy)) r - (l + dx) else (b - (t + dy)) * normRatio
            val (w, h) = fitConstrained(desiredW, r, b)
            l = (r - w).coerceIn(0f, r)
            t = (b - h).coerceIn(0f, b)
        }
        CropHandle.TOP_RIGHT -> {
            val desiredW = if (abs(dx) >= abs(dy)) (r + dx) - l else (b - (t + dy)) * normRatio
            val (w, h) = fitConstrained(desiredW, 1f - l, b)
            r = (l + w).coerceIn(l, 1f)
            t = (b - h).coerceIn(0f, b)
        }
        CropHandle.BOTTOM_LEFT -> {
            val desiredW = if (abs(dx) >= abs(dy)) r - (l + dx) else ((b + dy) - t) * normRatio
            val (w, h) = fitConstrained(desiredW, r, 1f - t)
            l = (r - w).coerceIn(0f, r)
            b = (t + h).coerceIn(t, 1f)
        }
        CropHandle.BOTTOM_RIGHT -> {
            val desiredW = if (abs(dx) >= abs(dy)) (r + dx) - l else ((b + dy) - t) * normRatio
            val (w, h) = fitConstrained(desiredW, 1f - l, 1f - t)
            r = (l + w).coerceIn(l, 1f)
            b = (t + h).coerceIn(t, 1f)
        }
        CropHandle.TOP -> {
            val cx = (l + r) * 0.5f
            val desiredH = (b - (t + dy)).coerceAtLeast(minSize)
            val maxWByCenter = min(cx, 1f - cx) * 2f
            val (w, h) = fitConstrained(desiredH * normRatio, maxWByCenter, b)
            l = (cx - w * 0.5f).coerceIn(0f, 1f - w)
            r = l + w
            t = (b - h).coerceIn(0f, b)
        }
        CropHandle.BOTTOM -> {
            val cx = (l + r) * 0.5f
            val desiredH = ((b + dy) - t).coerceAtLeast(minSize)
            val maxWByCenter = min(cx, 1f - cx) * 2f
            val (w, h) = fitConstrained(desiredH * normRatio, maxWByCenter, 1f - t)
            l = (cx - w * 0.5f).coerceIn(0f, 1f - w)
            r = l + w
            b = (t + h).coerceIn(t, 1f)
        }
        CropHandle.LEFT -> {
            val cy = (t + b) * 0.5f
            val desiredW = (r - (l + dx)).coerceAtLeast(minSize)
            val maxHByCenter = min(cy, 1f - cy) * 2f
            val (w, h) = fitConstrained(desiredW, r, maxHByCenter)
            l = (r - w).coerceIn(0f, r)
            t = (cy - h * 0.5f).coerceIn(0f, 1f - h)
            b = t + h
        }
        CropHandle.RIGHT -> {
            val cy = (t + b) * 0.5f
            val desiredW = ((r + dx) - l).coerceAtLeast(minSize)
            val maxHByCenter = min(cy, 1f - cy) * 2f
            val (w, h) = fitConstrained(desiredW, 1f - l, maxHByCenter)
            r = (l + w).coerceIn(l, 1f)
            t = (cy - h * 0.5f).coerceIn(0f, 1f - h)
            b = t + h
        }
        CropHandle.MOVE -> Unit
    }
    return CropRectNorm(l, t, r, b)
}
