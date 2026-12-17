package com.luminagallery.drive.ui.screens.editor

import android.graphics.Matrix
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

internal enum class CropAspect(val label: String, val ratio: Float?) {
    FREE("Free", null),
    ORIGINAL("Original", -1f),
    SQUARE("1:1", 1f),
    FOUR_FIVE("4:5", 4f / 5f),
    THREE_FOUR("3:4", 3f / 4f),
    TWO_THREE("2:3", 2f / 3f),
    NINE_SIXTEEN("9:16", 9f / 16f);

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
        TWO_THREE -> if (landscape) "3:2" else "2:3"
        NINE_SIXTEEN -> if (landscape) "16:9" else "9:16"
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
