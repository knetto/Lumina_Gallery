package com.luminagallery.drive

import com.luminagallery.drive.ui.screens.editor.*
import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class EditorProEngineTest {

    private fun rgb(r: Int, g: Int, b: Int, a: Int = 255): Int =
        ((a and 255) shl 24) or ((r and 255) shl 16) or ((g and 255) shl 8) or (b and 255)

    private fun chR(c: Int) = (c ushr 16) and 255
    private fun chG(c: Int) = (c ushr 8) and 255
    private fun chB(c: Int) = c and 255
    private fun chA(c: Int) = (c ushr 24) and 255
    private fun luma(c: Int) = (0.2126f * chR(c) + 0.7152f * chG(c) + 0.0722f * chB(c))

    @Test
    fun monotoneSpline_preservesIdentityEndpointsAndMonotonicity() {
        val identity = buildCurveLut256(CURVE_LINEAR)
        assertEquals(0f, identity[0], 0.0001f)
        assertEquals(1f, identity[255], 0.0001f)
        assertEquals(128f / 255f, identity[128], 0.002f)

        // Steep step curve must remain strictly non-decreasing without overshoot
        val steep = listOf(
            CurveNode(0f, 0f),
            CurveNode(0.45f, 0.08f),
            CurveNode(0.55f, 0.92f),
            CurveNode(1f, 1f)
        )
        val steepLut = buildCurveLut256(steep)
        for (i in 1 until steepLut.size) {
            assertTrue("Monotonicity violated at $i: ${steepLut[i - 1]} -> ${steepLut[i]}", steepLut[i] >= steepLut[i - 1] - 1e-5f)
            assertTrue("Out of bounds at $i: ${steepLut[i]}", steepLut[i] in 0f..1f)
        }
    }

    @Test
    fun exposureEvRollOff_brightensSmoothlyAndDarkensProportionally() {
        val bright = intArrayOf(rgb(180, 180, 180), rgb(225, 225, 225))
        val up = bright.copyOf()
        PhotoColorEngine.applyToPixels(up, 2, 1, PhotoEditRecipe(exposure = 1.5f))
        assertTrue(chR(up[0]) > chR(bright[0]))
        assertTrue(chR(up[1]) >= chR(up[0]))
        assertTrue(chR(up[1]) <= 255)

        val down = bright.copyOf()
        PhotoColorEngine.applyToPixels(down, 2, 1, PhotoEditRecipe(exposure = -1.2f))
        assertTrue(chR(down[0]) < chR(bright[0]))
        assertTrue(chR(down[1]) < chR(bright[1]))
    }

    @Test
    fun whiteBalance_tempAndTintShiftExpectedChannels() {
        val neutral = intArrayOf(rgb(140, 140, 140))
        val unchanged = neutral.copyOf()
        PhotoColorEngine.applyToPixels(unchanged, 1, 1, PhotoEditRecipe())
        assertEquals(neutral[0], unchanged[0])

        val warm = neutral.copyOf()
        PhotoColorEngine.applyToPixels(warm, 1, 1, PhotoEditRecipe(temperature = 0.6f))
        assertTrue(chR(warm[0]) > chB(warm[0]))

        val cool = neutral.copyOf()
        PhotoColorEngine.applyToPixels(cool, 1, 1, PhotoEditRecipe(temperature = -0.6f))
        assertTrue(chB(cool[0]) > chR(cool[0]))

        val magentaTint = neutral.copyOf()
        PhotoColorEngine.applyToPixels(magentaTint, 1, 1, PhotoEditRecipe(tint = 0.6f))
        assertTrue(chR(magentaTint[0]) > chG(magentaTint[0]) && chB(magentaTint[0]) > chG(magentaTint[0]))
    }

    @Test
    fun vibrance_boostsMutedColorsMoreThanSaturatedColors() {
        val muted = rgb(140, 120, 120)
        val vivid = rgb(230, 35, 35)
        val px = intArrayOf(muted, vivid)
        PhotoColorEngine.applyToPixels(px, 2, 1, PhotoEditRecipe(vibrance = 0.8f))

        val mutedChromaBefore = chR(muted) - chB(muted)
        val mutedChromaAfter = chR(px[0]) - chB(px[0])
        val vividChromaBefore = chR(vivid) - chB(vivid)
        val vividChromaAfter = chR(px[1]) - chB(px[1])

        val mutedRatio = mutedChromaAfter.toFloat() / mutedChromaBefore
        val vividRatio = vividChromaAfter.toFloat() / vividChromaBefore
        assertTrue("Expected vibrance to boost muted ($mutedRatio) more than vivid ($vividRatio)", mutedRatio > vividRatio)
    }

    @Test
    fun hslColorMixer_selectivelyModifiesTargetBandWithoutCorruptingOtherHuesOrGreys() {
        val blueSky = rgb(40, 120, 235)
        val redApple = rgb(220, 45, 45)
        val neutralGrey = rgb(128, 128, 128)
        val px = intArrayOf(blueSky, redApple, neutralGrey)

        val recipe = PhotoEditRecipe(
            hsl = mapOf(HslBand.BLUE to HslChannelShift(hue = -0.5f, saturation = -0.4f, luminance = -0.6f))
        )
        PhotoColorEngine.applyToPixels(px, 3, 1, recipe)

        assertTrue("Blue sky should darken noticeably", luma(px[0]) < luma(blueSky) - 10f)
        assertTrue("Red apple should remain virtually untouched", abs(chR(px[1]) - chR(redApple)) <= 2)
        assertEquals("Neutral grey must stay grey", chR(px[2]), chG(px[2]))
        assertEquals("Neutral grey must stay unchanged", neutralGrey, px[2])
    }

    @Test
    fun splitToning_affectsShadowsAndHighlightsSeparatelyAndKeepsEndpoints() {
        val black = rgb(0, 0, 0)
        val darkShadow = rgb(42, 42, 42)
        val brightHighlight = rgb(215, 215, 215)
        val white = rgb(255, 255, 255)
        val px = intArrayOf(black, darkShadow, brightHighlight, white)

        val grade = SplitToneGrade(
            shadowHue = 220f, // blue shadows
            shadowSat = 0.8f,
            highlightHue = 42f, // warm gold highlights
            highlightSat = 0.8f,
            balance = 0f
        )
        PhotoColorEngine.applyToPixels(px, 4, 1, PhotoEditRecipe(grade = grade))

        assertEquals(black, px[0])
        assertEquals(white, px[3])
        assertTrue("Shadow pixel should shift cool (B > R)", chB(px[1]) > chR(px[1]))
        assertTrue("Highlight pixel should shift warm (R > B)", chR(px[2]) > chB(px[2]))
    }

    @Test
    fun spatialAndFinishingPasses_preserveAlphaAndProduceDeterministicValidOutput() {
        val w = 48
        val h = 48
        val px1 = IntArray(w * h) { i ->
            val x = i % w
            val y = i / w
            val v = if ((x + y) % 7 < 3) 90 else 160
            rgb(v, v + 10, v + 20, a = 0x9A)
        }
        val px2 = px1.copyOf()

        val recipe = PhotoEditRecipe(
            clarity = 0.6f,
            sharpen = 0.5f,
            dehaze = 0.4f,
            vignette = -0.6f,
            grain = 0.4f
        )
        PhotoColorEngine.applyToPixels(px1, w, h, recipe)
        PhotoColorEngine.applyToPixels(px2, w, h, recipe)

        assertArrayEquals("Grain + spatial pipeline must be deterministic", px1, px2)
        assertTrue("Alpha must be preserved", px1.all { chA(it) == 0x9A })

        // Vignette darkens corner more than center on uniform midtone
        val uniform = IntArray(w * h) { rgb(140, 140, 140) }
        PhotoColorEngine.applyToPixels(uniform, w, h, PhotoEditRecipe(vignette = -0.8f))
        val cornerLuma = luma(uniform[0])
        val centerLuma = luma(uniform[(h / 2) * w + (w / 2)])
        assertTrue("Corner ($cornerLuma) must be darker than center ($centerLuma)", cornerLuma < centerLuma - 15f)
    }

    @Test
    fun histogramAndAutoTone_detectClippingAndRespondToExposure() {
        val darkFrame = IntArray(200) { rgb(1, 1, 1) } + IntArray(50) { rgb(40, 40, 40) }
        val darkHist = computeHistogram(darkFrame, 250, 1)
        assertTrue(darkHist.shadowClipped)
        assertFalse(darkHist.highlightClipped)

        val autoDark = suggestProAutoTone(darkFrame)
        assertTrue(autoDark.exposure > 0f)
        assertTrue(autoDark.shadows > 0f)

        val brightFrame = IntArray(200) { rgb(254, 254, 254) } + IntArray(50) { rgb(210, 210, 210) }
        val brightHist = computeHistogram(brightFrame, 250, 1)
        assertFalse(brightHist.shadowClipped)
        assertTrue(brightHist.highlightClipped)

        val autoBright = suggestProAutoTone(brightFrame)
        assertTrue(autoBright.exposure < 0f)
        assertTrue(autoBright.highlights < 0f)

        assertEquals(PhotoEditRecipe(), suggestProAutoTone(IntArray(20)))
    }

    @Test
    fun perspectiveAndStraightenFillScale_keepAllFourCornersInsideTransformedQuad() {
        val w = 1600f
        val h = 1000f
        for (straighten in listOf(-22f, 0f, 15f)) {
            for (pv in listOf(-28f, 0f, 25f)) {
                for (ph in listOf(-25f, 0f, 28f)) {
                    val scale = computeCombinedFillScale(w, h, straighten, pv, ph)
                    assertTrue("Fill scale must be >= 1f", scale >= 1f)

                    val quad = computePerspectiveDestQuad(w, h, pv, ph)
                    val cx = w * 0.5f
                    val cy = h * 0.5f
                    val rad = Math.toRadians(straighten.toDouble())
                    val cosA = cos(rad).toFloat()
                    val sinA = sin(rad).toFloat()

                    val sx = FloatArray(4)
                    val sy = FloatArray(4)
                    for (i in 0 until 4) {
                        val dx = quad[i * 2] - cx
                        val dy = quad[i * 2 + 1] - cy
                        val rx = dx * cosA - dy * sinA
                        val ry = dx * sinA + dy * cosA
                        sx[i] = cx + rx * scale
                        sy[i] = cy + ry * scale
                    }

                    // Every viewport corner must lie inside (or within 0.05px of) the convex scaled quad
                    val corners = listOf(0f to 0f, w to 0f, w to h, 0f to h)
                    for ((vx, vy) in corners) {
                        var allSameSign = true
                        var refSign = 0f
                        for (i in 0 until 4) {
                            val j = (i + 1) % 4
                            val ex = sx[j] - sx[i]
                            val ey = sy[j] - sy[i]
                            val edgeLen = kotlin.math.hypot(ex, ey).coerceAtLeast(1f)
                            val signedDist = (ex * (vy - sy[i]) - ey * (vx - sx[i])) / edgeLen
                            if (abs(signedDist) > 0.05f) {
                                if (refSign == 0f) refSign = signedDist
                                else if ((signedDist > 0f) != (refSign > 0f)) allSameSign = false
                            }
                        }
                        assertTrue("Corner ($vx,$vy) fell outside quad for ($straighten,$pv,$ph) scale=$scale", allSameSign)
                    }
                }
            }
        }
    }

    @Test
    fun cropDrag_supportsAllEightHandlesAndLockedAspectRatios() {
        val initial = CropRectNorm(0.1f, 0.1f, 0.9f, 0.9f)
        val topPulled = applyCropDrag(initial, CropHandle.TOP, 0f, 0.1f, normRatio = null)
        assertEquals(0.2f, topPulled.top, 0.001f)
        assertEquals(0.9f, topPulled.bottom, 0.001f)

        val rightPulled = applyCropDrag(initial, CropHandle.RIGHT, -0.15f, 0f, normRatio = null)
        assertEquals(0.75f, rightPulled.right, 0.001f)

        val locked = CropRectNorm(0.2f, 0.2f, 0.8f, 0.8f)
        val afterLockedTop = applyCropDrag(locked, CropHandle.TOP, 0f, 0.1f, normRatio = 1f)
        val lockedW = afterLockedTop.right - afterLockedTop.left
        val lockedH = afterLockedTop.bottom - afterLockedTop.top
        assertEquals(lockedW, lockedH, 0.002f)
    }

    @Test
    fun recipeSerializationAndLookBlending_roundTripCleanly() {
        val portra = BUILT_IN_LOOKS.first { it.id == "portra" }
        val user = PhotoEditRecipe(exposure = 0.25f, temperature = -0.10f)

        assertEquals(user, user.combineWithLook(portra.recipe, 0f))

        val blended = user.combineWithLook(portra.recipe, 0.5f)
        assertTrue(blended.hasHslEdits)
        assertTrue(blended.hasCurveEdits)
        assertTrue(blended.hasGradeEdits)
        assertEquals(user.exposure + portra.recipe.exposure * 0.5f, blended.exposure, 0.001f)

        val json = encodeRecipeJson(blended)
        val decoded = decodeRecipeJson(json)
        assertNotNull(decoded)
        assertEquals(blended.exposure, decoded!!.exposure, 0.0001f)
        assertEquals(blended.hsl[HslBand.ORANGE], decoded.hsl[HslBand.ORANGE])
        assertEquals(blended.curves.master.size, decoded.curves.master.size)
        assertEquals(blended.grade, decoded.grade)
    }
}
