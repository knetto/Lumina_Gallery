package com.luminagallery.drive.data.repository.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Android border reflection & clamp-replicate helper for half-offscreen / edge-clipped faces
 * (e.g. a friend half off the left or right edge in a group selfie).
 *
 * Replaces catastrophic solid-black (`0x000000` -> `-1.0f` NCHW) slabs inside `112x112`
 * ArcFace/AdaFace warps, `192x192` FaceMesh crops, upright verification crops, and SigLIP 2
 * tight/wide Jury crops with anatomically continuous horizontally mirror-reflected pixels
 * across the clipped border (and clamp-replicated vertical padding for hair/chin).
 */
internal object BorderReflectionHelper {

    private val filterPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    /**
     * Pure-JVM index helper (unit-testable without Android Bitmap): reflects out-of-bounds
     * horizontal coordinates `[0 until size)` across the nearest edge symmetrically.
     */
    fun reflectIndex(idx: Int, size: Int): Int {
        if (size <= 1) return 0
        var v = idx
        if (v < 0) v = -v - 1
        val period = 2 * size
        v %= period
        return if (v >= size) period - 1 - v else v
    }

    /**
     * Extracts `[left, top, right, bottom)` from [source] into a new bitmap of exact dimensions
     * `(right - left) x (bottom - top)`, reflecting horizontally across `x=0`/`x=source.width`
     * and clamp-replicating vertically across `y=0`/`y=source.height` whenever the box overhangs
     * the frame boundary.
     */
    fun extractMirrorPaddedRoi(
        source: Bitmap,
        left: Int,
        top: Int,
        right: Int,
        bottom: Int
    ): Bitmap {
        val dstW = (right - left).coerceAtLeast(1)
        val dstH = (bottom - top).coerceAtLeast(1)
        val srcW = source.width
        val srcH = source.height
        val out = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)

        // Draw the overlapping interior region directly (fast native blit)
        val ovL = max(left, 0)
        val ovT = max(top, 0)
        val ovR = min(right, srcW)
        val ovB = min(bottom, srcH)
        if (ovR > ovL && ovB > ovT) {
            val srcRect = Rect(ovL, ovT, ovR, ovB)
            val dstRect = Rect(ovL - left, ovT - top, ovR - left, ovB - top)
            canvas.drawBitmap(source, srcRect, dstRect, filterPaint)
        } else {
            return out
        }

        // Fast horizontal mirror-reflection for left/right overhangs (reflects visible strip)
        val padLeft = (0 - left).coerceAtLeast(0)
        val padRight = (right - srcW).coerceAtLeast(0)
        if (padLeft > 0) {
            val mirrorSrcW = min(padLeft, srcW)
            val srcStrip = Rect(0, ovT, mirrorSrcW, ovB)
            val m = Matrix().apply {
                setScale(-1f, 1f)
                postTranslate((padLeft).toFloat(), (ovT - top).toFloat())
            }
            val stripBmp = runCatching { Bitmap.createBitmap(source, 0, ovT, mirrorSrcW, ovB - ovT) }.getOrNull()
            if (stripBmp != null) {
                try {
                    val dstX = padLeft - mirrorSrcW
                    m.setScale(-1f, 1f)
                    m.postTranslate((dstX + mirrorSrcW).toFloat(), (ovT - top).toFloat())
                    canvas.drawBitmap(stripBmp, m, filterPaint)
                    // If padLeft exceeded srcW (extreme overhang), fill remaining far-left with edge column
                    if (dstX > 0) {
                        canvas.drawBitmap(
                            stripBmp,
                            Rect(stripBmp.width - 1, 0, stripBmp.width, stripBmp.height),
                            Rect(0, ovT - top, dstX, ovB - top),
                            filterPaint
                        )
                    }
                } finally {
                    stripBmp.recycle()
                }
            }
            @Suppress("UNUSED_EXPRESSION")
            srcStrip
        }
        if (padRight > 0) {
            val mirrorSrcW = min(padRight, srcW)
            val stripBmp = runCatching { Bitmap.createBitmap(source, srcW - mirrorSrcW, ovT, mirrorSrcW, ovB - ovT) }.getOrNull()
            if (stripBmp != null) {
                try {
                    val dstX = srcW - left
                    val m = Matrix().apply {
                        setScale(-1f, 1f)
                        postTranslate((dstX + mirrorSrcW).toFloat(), (ovT - top).toFloat())
                    }
                    canvas.drawBitmap(stripBmp, m, filterPaint)
                    val filledEnd = dstX + mirrorSrcW
                    if (filledEnd < dstW) {
                        canvas.drawBitmap(
                            stripBmp,
                            Rect(0, 0, 1, stripBmp.height),
                            Rect(filledEnd, ovT - top, dstW, ovB - top),
                            filterPaint
                        )
                    }
                } finally {
                    stripBmp.recycle()
                }
            }
        }

        // Clamp-replicate top/bottom overhangs from the already-drawn horizontal interior row
        val padTop = (0 - top).coerceAtLeast(0)
        val padBottom = (bottom - srcH).coerceAtLeast(0)
        if (padTop > 0 && padTop < dstH) {
            val topRow = runCatching { Bitmap.createBitmap(out, 0, padTop, dstW, 1) }.getOrNull()
            if (topRow != null) {
                try {
                    canvas.drawBitmap(topRow, Rect(0, 0, dstW, 1), Rect(0, 0, dstW, padTop), filterPaint)
                } finally {
                    topRow.recycle()
                }
            }
        }
        if (padBottom > 0) {
            val lastValidY = (dstH - padBottom - 1).coerceIn(0, dstH - 1)
            val botRow = runCatching { Bitmap.createBitmap(out, 0, lastValidY, dstW, 1) }.getOrNull()
            if (botRow != null) {
                try {
                    canvas.drawBitmap(botRow, Rect(0, 0, dstW, 1), Rect(0, dstH - padBottom, dstW, dstH), filterPaint)
                } finally {
                    botRow.recycle()
                }
            }
        }
        return out
    }
}
