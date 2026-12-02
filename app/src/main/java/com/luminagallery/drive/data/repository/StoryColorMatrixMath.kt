package com.luminagallery.drive.data.repository

import com.luminagallery.drive.domain.model.StoryLook
import kotlin.math.pow

/**
 * Shared pure-Kotlin 4x5 RGBA color-matrix generator used identically by both:
 *  - Jetpack Compose live GPU previews (`ColorFilter.colorMatrix(ColorMatrix(values))`)
 *  - Android Canvas full-resolution exports (`ColorMatrixColorFilter(android.graphics.ColorMatrix(values))`)
 *
 * Guarantees WYSIWYG parity between Stories / Collage / Magic Edit previews and saved JPEGs.
 */
object StoryColorMatrixMath {

    fun buildLookColorMatrixValues(
        look: StoryLook,
        intensity: Float = 1f
    ): FloatArray {
        val t = intensity.coerceIn(0f, 1f)
        if (look == StoryLook.NATURAL || t <= 0.001f) {
            return identityMatrix()
        }

        val exposure = look.exposure * t
        val brightness = look.brightness * t
        val contrast = look.contrast * t
        val saturation = look.saturation * t
        val warmth = look.warmth * t
        val fade = look.fade * t

        var mat = identityMatrix()

        // 1. Exposure (multiplicative stop scale)
        if (exposure != 0f) {
            val gain = 2f.pow(exposure * 1.15f)
            mat = multiply(mat, scaleMatrix(gain, gain, gain))
        }

        // 2. Saturation (Rec.709 luminance weights)
        if (saturation != 0f) {
            val s = (1f + saturation).coerceAtLeast(0f)
            val inv = 1f - s
            val r = 0.2126f * inv
            val g = 0.7152f * inv
            val b = 0.0722f * inv
            val satMat = floatArrayOf(
                r + s, g, b, 0f, 0f,
                r, g + s, b, 0f, 0f,
                r, g, b + s, 0f, 0f,
                0f, 0f, 0f, 1f, 0f
            )
            mat = multiply(mat, satMat)
        }

        // 3. Warmth / Coolness tint
        if (warmth != 0f) {
            val rScale = (1f + warmth * 0.16f).coerceIn(0.75f, 1.28f)
            val gScale = (1f + warmth * 0.04f).coerceIn(0.90f, 1.10f)
            val bScale = (1f - warmth * 0.18f).coerceIn(0.72f, 1.28f)
            mat = multiply(mat, scaleMatrix(rScale, gScale, bScale))
        }

        // 4. Contrast around midpoint 128
        if (contrast != 0f) {
            val c = (1f + contrast * 0.65f).coerceIn(0.55f, 1.85f)
            val offset = 128f * (1f - c)
            val cMat = floatArrayOf(
                c, 0f, 0f, 0f, offset,
                0f, c, 0f, 0f, offset,
                0f, 0f, c, 0f, offset,
                0f, 0f, 0f, 1f, 0f
            )
            mat = multiply(mat, cMat)
        }

        // 5. Brightness additive shift
        if (brightness != 0f) {
            val shift = brightness * 90f
            val bMat = floatArrayOf(
                1f, 0f, 0f, 0f, shift,
                0f, 1f, 0f, 0f, shift,
                0f, 0f, 1f, 0f, shift,
                0f, 0f, 0f, 1f, 0f
            )
            mat = multiply(mat, bMat)
        }

        // 6. Analog film fade (lifts shadows smoothly while keeping highlights balanced)
        if (fade > 0f) {
            val lift = fade * 34f
            val compress = 1f - fade * 0.14f
            val fMat = floatArrayOf(
                compress, 0f, 0f, 0f, lift,
                0f, compress, 0f, 0f, lift * 0.96f,
                0f, 0f, compress, 0f, lift * 1.06f,
                0f, 0f, 0f, 1f, 0f
            )
            mat = multiply(mat, fMat)
        }

        return mat
    }

    private fun identityMatrix(): FloatArray = floatArrayOf(
        1f, 0f, 0f, 0f, 0f,
        0f, 1f, 0f, 0f, 0f,
        0f, 0f, 1f, 0f, 0f,
        0f, 0f, 0f, 1f, 0f
    )

    private fun scaleMatrix(r: Float, g: Float, b: Float): FloatArray = floatArrayOf(
        r, 0f, 0f, 0f, 0f,
        0f, g, 0f, 0f, 0f,
        0f, 0f, b, 0f, 0f,
        0f, 0f, 0f, 1f, 0f
    )

    /** Multiplies two 4x5 color matrices so [next] is applied after [base]. */
    private fun multiply(base: FloatArray, next: FloatArray): FloatArray {
        val out = FloatArray(20)
        for (row in 0 until 4) {
            val rOff = row * 5
            for (col in 0 until 4) {
                out[rOff + col] =
                    next[rOff + 0] * base[0 + col] +
                        next[rOff + 1] * base[5 + col] +
                        next[rOff + 2] * base[10 + col] +
                        next[rOff + 3] * base[15 + col]
            }
            out[rOff + 4] =
                next[rOff + 0] * base[4] +
                    next[rOff + 1] * base[9] +
                    next[rOff + 2] * base[14] +
                    next[rOff + 3] * base[19] +
                    next[rOff + 4]
        }
        return out
    }
}
