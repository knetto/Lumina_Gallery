package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.repository.ai.FaceCompletenessGuard.Decision
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** Eraser selections and the rule that a face is never cut in half. */
class MagicEditMathTest {
    private fun mask(w: Int, h: Int, on: (Int, Int) -> Boolean) =
        EraseMask(w, h, FloatArray(w * h) { if (on(it % w, it / w)) 1f else 0f })

    @Test
    fun separateObjectsAreSeparateHoles() {
        val two = mask(100, 60) { x, y -> (x in 5..14 && y in 5..14) || (x in 70..89 && y in 30..49) }
        assertEquals(2, EraserMath.findRegions(two, mergeDistance = 6).size)
        val split = mask(100, 60) { x, y -> y in 10..29 && (x in 10..29 || x in 32..50) }
        val merged = EraserMath.findRegions(split, mergeDistance = 6)
        assertEquals(1, merged.size)
        assertTrue(merged[0].left <= 10 && merged[0].right >= 50)
        assertTrue(EraserMath.findRegions(mask(20, 20) { _, _ -> false }, 4).isEmpty())
    }

    @Test
    fun contextWindowStaysInsideThePhotoAndHoldsTheHole() {
        for (region in listOf(PixelBox(0, 0, 40, 40), PixelBox(1900, 1000, 2000, 1100), PixelBox(100, 500, 1900, 700))) {
            val w = EraserMath.contextWindow(region, 2000, 1100)
            assertTrue(w.left >= 0 && w.top >= 0 && w.right <= 2000 && w.bottom <= 1100)
            assertTrue(w.left <= region.left && w.top <= region.top && w.right >= region.right && w.bottom >= region.bottom)
        }
    }

    @Test
    fun selectionsStickToThePhotoWhenItIsTurned() {
        val forward = mapOf<Int, (Float, Float) -> Pair<Float, Float>>(
            0 to { x, y -> x to y }, 90 to { x, y -> 1f - y to x },
            180 to { x, y -> 1f - x to 1f - y }, 270 to { x, y -> y to 1f - x }
        )
        for ((turn, shown) in forward) for (h in listOf(false, true)) for (v in listOf(false, true)) {
            val (a, b) = shown(0.2f, 0.7f)
            val (x, y) = EraserMath.orientedToSource(if (h) 1f - a else a, if (v) 1f - b else b, turn, h, v)
            assertEquals("turn $turn $h $v", 0.2f, x, 1e-5f)
            assertEquals("turn $turn $h $v", 0.7f, y, 1e-5f)
        }
    }

    @Test
    fun circlingSelectsTheInsideButAScribbleDoesNot() {
        val circle = (0..30).map { val a = it / 30.0 * 2 * Math.PI; (0.5f + 0.2f * Math.cos(a).toFloat()) to (0.5f + 0.2f * Math.sin(a).toFloat()) }
        assertTrue(EraserMath.isClosedLoop(circle, 1f, 0.04f))
        assertFalse(EraserMath.isClosedLoop((0..30).map { it / 40f to 0.5f }, 1f, 0.04f))
        assertFalse(EraserMath.isClosedLoop(circle.take(16), 1f, 0.04f))
    }

    @Test
    fun dilateGrowsAndFeatherStaysSoft() {
        val w = 41
        val dot = FloatArray(w * w).also { it[20 * w + 20] = 1f }
        val grown = EraserMath.dilate(dot, w, w, 4)
        assertEquals(1f, grown[20 * w + 24], 0f)
        assertEquals(0f, grown[20 * w + 26], 0f)
        val soft = EraserMath.feather(grown, w, w, 3)
        assertTrue(soft.all { it in 0f..1.0001f })
        assertTrue(soft.any { it > 0.05f && it < 0.95f })
    }

    @Test
    fun onlySmallPeopleAreCalledBackground() {
        val main = FaceBox(0.3f, 0.2f, 0.7f, 1f)
        val far = FaceBox(0.05f, 0.4f, 0.12f, 0.6f)
        val friend = FaceBox(0.7f, 0.25f, 1f, 1f)
        assertEquals(listOf(1), EraserMath.pickBackgroundPeople(listOf(main, far, friend)))
        assertTrue(EraserMath.pickBackgroundPeople(listOf(main)).isEmpty())
    }

    // Face guard

    private val whole = FaceBox(0f, 0f, 1f, 1f)

    @Test
    fun aHalfSelectedFaceBecomesWhole() {
        val n = 100
        val face = FaceBox(0.3f, 0.3f, 0.7f, 0.7f)
        val half = FloatArray(n * n) { if (it / n >= 50) 1f else 0f }
        val covered = FaceCompletenessGuard.coverage(half, n, n, whole, face)
        assertEquals(0.5f, covered, 0.06f)
        assertEquals(Decision.KEEP_WHOLE, FaceCompletenessGuard.decide(covered, tapped = false, personTarget = true, hasTap = false))
        val out = FaceCompletenessGuard.complete(half, n, n, whole, listOf(FaceCompletenessGuard.Head(face)), emptyList())
        assertTrue(FaceCompletenessGuard.coverage(out.alpha, out.width, out.height, out.box, face) > 0.97f)
        assertTrue(out.core != null)
        // Nothing far from the face is added.
        assertEquals(0f, out.alpha[5 * n + 5], 0f)
    }

    @Test
    fun aCropThatEndsInTheForeheadIsMadeBigger() {
        val n = 80
        val body = FaceBox(0.2f, 0.4f, 0.8f, 1f)
        val face = FaceBox(0.4f, 0.25f, 0.6f, 0.5f)
        val out = FaceCompletenessGuard.complete(FloatArray(n * n) { 1f }, n, n, body, listOf(FaceCompletenessGuard.Head(face)), emptyList())
        assertTrue(out.box.top <= face.top)
        assertEquals(out.width * out.height, out.alpha.size)
        assertTrue(FaceCompletenessGuard.coverage(out.alpha, out.width, out.height, out.box, face) > 0.97f)
    }

    @Test
    fun aSliverOfANeighbourIsRemovedAndTheSubjectWins() {
        val n = 100
        val mine = FaceBox(0.2f, 0.2f, 0.5f, 0.6f)
        val theirs = FaceBox(0.48f, 0.2f, 0.78f, 0.6f)
        val alpha = FloatArray(n * n) { if (it % n < 56) 1f else 0f }
        val sliver = FaceCompletenessGuard.coverage(alpha, n, n, whole, theirs)
        assertEquals(Decision.LEAVE_OUT, FaceCompletenessGuard.decide(sliver, tapped = false, personTarget = true, hasTap = true))
        val out = FaceCompletenessGuard.complete(
            alpha, n, n, whole, listOf(FaceCompletenessGuard.Head(mine)), listOf(FaceCompletenessGuard.Head(theirs))
        )
        assertTrue(FaceCompletenessGuard.coverage(out.alpha, n, n, whole, mine) > 0.95f)
        assertTrue(FaceCompletenessGuard.coverage(out.alpha, n, n, whole, theirs) < 0.08f)
    }

    @Test
    fun tappingAFaceAlwaysKeepsItAndFarFacesAreLeftAlone() {
        assertEquals(Decision.KEEP_WHOLE, FaceCompletenessGuard.decide(0.02f, tapped = true, personTarget = true, hasTap = true))
        assertEquals(Decision.UNTOUCHED, FaceCompletenessGuard.decide(0f, tapped = false, personTarget = true, hasTap = true))
        assertEquals(Decision.LEAVE_OUT, FaceCompletenessGuard.decide(0.4f, tapped = false, personTarget = false, hasTap = true))
        val alpha = FloatArray(16) { 0.5f }
        val same = FaceCompletenessGuard.complete(alpha, 4, 4, whole, emptyList(), emptyList())
        assertTrue(same.alpha.indices.all { abs(same.alpha[it] - 0.5f) < 1e-6f })
    }
}
