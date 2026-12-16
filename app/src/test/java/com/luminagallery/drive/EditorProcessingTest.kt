package com.luminagallery.drive

import com.luminagallery.drive.ui.screens.editor.*
import org.junit.Assert.*
import org.junit.Test

class EditorProcessingTest {
    private fun grey(v: Int) = -0x1000000 or (v * 0x010101)

    @Test fun autoRespondsToSceneAndIgnoresTransparentBordersAndOutliers() {
        val dark = IntArray(100) { grey(32) }
        val bright = IntArray(100) { grey(217) }
        assertTrue(suggestTone(dark).exposure > 0)
        assertTrue(suggestTone(dark).shadows > 0)
        assertTrue(suggestTone(bright).exposure < 0)
        assertTrue(suggestTone(bright).highlights < 0)
        assertEquals(suggestTone(dark), suggestTone(dark + IntArray(150) + grey(255)))
        assertEquals(0f, suggestTone(IntArray(10)).exposure)
    }

    @Test fun selectiveTonePreservesEndpointsAlphaAndUnusedBuffer() {
        val source = intArrayOf(grey(0), grey(48), grey(200), grey(255), 0x55808080, grey(24))
        val s = source.copyOf()
        ToneCurve(1f, 0f).apply(s, 5)
        assertEquals(source[0], s[0])
        assertEquals(source[3], s[3])
        assertEquals(source[5], s[5])
        assertEquals(0x55, s[4] ushr 24)
        assertTrue(s[1] - source[1] > s[2] - source[2])
        val h = source.copyOf()
        ToneCurve(0f, -1f).apply(h)
        assertTrue(source[2] - h[2] > source[1] - h[1])
        ToneCurve(0f, 0f).apply(s)
        assertEquals(grey(0), s[0])
    }

    @Test fun healUsesSurroundingTextureEvenAtFrameEdges() {
        for (u in listOf(0f, .5f, 1f)) for (v in listOf(0f, .5f, 1f)) {
            val patch = SpotPatch(401, 301, Spot(RetouchMode.HEAL, u, v, .08f, 1f))
            val pixels = IntArray(patch.w * patch.h) { grey(124) }
            val index = ((300 * v).toInt() - patch.top) * patch.w + (400 * u).toInt() - patch.left
            pixels[index] = grey(10)
            patch.apply(pixels)
            assertTrue(pixels.all { it == grey(124) })
        }
    }

    @Test fun tinyAndPanoramicPatchesStayInsideTheImage() {
        for (w in listOf(1, 2, 8, 39, 200)) for (h in listOf(1, 20, 320)) {
            for (mode in RetouchMode.entries) for (i in 0..10) {
                val patch = SpotPatch(w, h, Spot(mode, i / 10f, 1f - i / 10f, .12f, .8f))
                assertTrue(patch.left >= 0 && patch.top >= 0 && patch.left + patch.w <= w && patch.top + patch.h <= h)
                patch.apply(IntArray(patch.w * patch.h) { grey(it % 256) })
            }
        }
    }

    @Test fun glareAttenuationIsFeatheredLocalAndStrengthControlled() {
        fun result(strength: Float): IntArray {
            val patch = SpotPatch(101, 101, Spot(RetouchMode.GLARE, .5f, .5f, .40f, strength))
            val pixels = IntArray(patch.w * patch.h) { grey(240) }
            val center = pixels.size / 2
            pixels[center + 1] = grey(60)
            pixels[center - 1] = 0xffff2200.toInt()
            patch.apply(pixels)
            assertEquals(grey(60), pixels[center + 1])
            assertEquals(0xffff2200.toInt(), pixels[center - 1])
            return intArrayOf(pixels[center], pixels[center + 15], pixels[center + 22])
        }
        val full = result(1f)
        assertTrue(full[0] < result(.4f)[0])
        assertTrue(full[0] < full[1] && full[1] < full[2])
        assertEquals(grey(240), full[2])
        assertEquals(grey(240), result(0f)[0])
    }

    @Test fun touchMappingInvertsStraightenIncludingFillZoom() {
        assertEquals(.25f to .75f, photoPoint(.25f, .75f, 400f, 200f, 0f))
        val (x, y) = photoPoint(.8f, .5f, 400f, 200f, 45f)
        assertEquals(.6f, x, .001f)
        assertEquals(.3f, y, .001f)
        val large = photoPoint(.8f, .5f, 4000f, 2000f, 45f)
        assertEquals(x, large.first, .001f)
        assertEquals(y, large.second, .001f)
    }
}
