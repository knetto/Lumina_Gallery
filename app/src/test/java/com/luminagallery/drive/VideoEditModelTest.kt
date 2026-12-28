package com.luminagallery.drive.ui.screens.editor

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

class VideoEditModelTest {
    private val source = FrameSize(1920, 1080)
    private val base = VideoEdits(endMs = 10_000L)

    private fun map(m: FloatArray, x: Float, y: Float) = (m[0] * x + m[1] * y + m[2]) to (m[3] * x + m[4] * y + m[5])

    @Test
    fun untouchedVideoMapsOntoItself() {
        assertArrayEquals(floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f), VideoGeometry.toDeviceMatrix(source, base), 1e-6f)
        assertEquals(source, VideoGeometry.output(source, base))
        assertFalse(base.hasGeometry)
        assertTrue(base.color(BUILT_IN_LOOKS).isNeutral)
    }

    @Test
    fun clockwiseTurnMovesTopLeftToTopRight() {
        val turned = base.turnedClockwise()
        assertEquals(FrameSize(1080, 1920), VideoGeometry.output(source, turned))
        val (x, y) = map(VideoGeometry.toDeviceMatrix(source, turned), -1f, 1f)
        assertEquals(1f, x, 1e-4f)
        assertEquals(1f, y, 1e-4f)
    }

    @Test
    fun turningAMirroredVideoIsStillClockwiseOnScreen() {
        // Mirrored: source top left is shown top right. One clockwise turn brings that to bottom right.
        val (x, y) = map(VideoGeometry.toDeviceMatrix(source, base.flipped().turnedClockwise()), -1f, 1f)
        assertEquals(1f, x, 1e-4f)
        assertEquals(-1f, y, 1e-4f)
    }

    @Test
    fun cropFollowsTurnsAndMirrors() {
        val cropped = base.copy(crop = CropRectNorm(0.1f, 0.2f, 0.5f, 0.9f), straighten = 7f)
        val matrix = VideoGeometry.toDeviceMatrix(source, cropped)
        // The same source pixel must stay in the kept part, just turned or mirrored with it.
        val turned = VideoGeometry.toDeviceMatrix(source, cropped.turnedClockwise())
        val flipped = VideoGeometry.toDeviceMatrix(source, cropped.flipped())
        for ((sx, sy) in listOf(-0.3f to 0.1f, 0.05f to -0.4f, -0.6f to -0.2f)) {
            val (x, y) = map(matrix, sx, sy)
            val (tx, ty) = map(turned, sx, sy)
            assertEquals(y, tx, 1e-3f)
            assertEquals(-x, ty, 1e-3f)
            val (fx, fy) = map(flipped, sx, sy)
            assertEquals(-x, fx, 1e-3f)
            assertEquals(y, fy, 1e-3f)
        }
        var round = cropped
        repeat(4) { round = round.turnedClockwise() }
        assertEquals(cropped.crop.left, round.crop.left, 1e-5f)
        assertEquals(cropped.crop.bottom, round.crop.bottom, 1e-5f)
        assertEquals(0, round.quarterTurns)
    }

    @Test
    fun previewShowsExactlyWhatIsSaved() {
        val random = Random(4)
        repeat(200) {
            val l = random.nextFloat() * 0.4f
            val t = random.nextFloat() * 0.4f
            val edits = base.copy(
                turns = random.nextInt(-5, 6), mirrored = random.nextBoolean(), straighten = random.nextFloat() * 80f - 40f,
                crop = CropRectNorm(l, t, l + 0.2f + random.nextFloat() * 0.4f, t + 0.2f + random.nextFloat() * 0.4f)
            )
            val view = VideoGeometry.placement(source, edits, 1000f, 1400f, whole = false)
            assertTrue(view.width <= 1000.5f && view.height <= 1400.5f)
            val nx = random.nextFloat() * 2f - 1f
            val ny = random.nextFloat() * 2f - 1f
            val (dx, dy) = map(VideoGeometry.toDeviceMatrix(source, edits), nx, ny)

            // The same steps as the nested layers on screen: scale and turn, mirror, straighten, shift.
            fun turn(x: Float, y: Float, deg: Float): Pair<Float, Float> {
                val r = Math.toRadians(deg.toDouble())
                val c = cos(r).toFloat()
                val s = sin(r).toFloat()
                return (x * c - y * s) to (x * s + y * c)
            }
            val (ix, iy) = turn(nx * source.width / 2f * view.scale, -ny * source.height / 2f * view.scale, view.turnDegrees)
            val (ox, oy) = turn(ix * view.mirror, iy, view.degrees)
            assertEquals(dx, (ox + view.shiftX) / (view.width / 2f), 5e-3f)
            assertEquals(dy, -(oy + view.shiftY) / (view.height / 2f), 5e-3f)
        }
    }

    @Test
    fun savedPhotoUsesTheSameFrameAsTheVideo() {
        val edits = base.copy(turns = 1, mirrored = true, straighten = -11f, crop = CropRectNorm(0.2f, 0.1f, 0.8f, 0.6f))
        val out = VideoGeometry.output(source, edits)
        val pixels = VideoGeometry.toPixelMatrix(source, edits, out)
        val device = VideoGeometry.toDeviceMatrix(source, edits)
        for ((px, py) in listOf(300f to 200f, 960f to 540f, 1700f to 900f)) {
            val (x, y) = map(pixels, px, py)
            val (dx, dy) = map(device, px / 960f - 1f, 1f - py / 540f)
            assertEquals((dx + 1f) / 2f * out.width, x, 0.1f)
            assertEquals((1f - dy) / 2f * out.height, y, 0.1f)
        }
    }

    @Test
    fun straightenedVideoNeverShowsEmptyCorners() {
        for (angle in listOf(-45f, -12f, 3f, 30f)) for (turns in 0..1) {
            val m = VideoGeometry.toDeviceMatrix(source, base.copy(straighten = angle, turns = turns))
            val det = m[0] * m[4] - m[1] * m[3]
            for (cx in listOf(-1f, 1f)) for (cy in listOf(-1f, 1f)) {
                val x = cx - m[2]
                val y = cy - m[5]
                assertTrue(abs((m[4] * x - m[1] * y) / det) <= 1.001f)
                assertTrue(abs((-m[3] * x + m[0] * y) / det) <= 1.001f)
            }
        }
    }

    @Test
    fun outputHasEvenSidesAndNeverGrows() {
        val edits = base.copy(crop = CropRectNorm(0f, 0f, 0.333f, 0.777f))
        val full = VideoGeometry.output(source, edits)
        assertEquals(0, full.width % 2 + full.height % 2)
        assertEquals(full, VideoGeometry.output(source, edits, 4000))
        assertEquals(FrameSize(1280, 720), VideoGeometry.output(source, base, 720))
        assertEquals(FrameSize(720, 1280), VideoGeometry.output(source, base.turnedClockwise(), 720))
    }

    @Test
    fun colorTableMatchesThePhotoEngine() {
        val identity = buildColorTable(PhotoEditRecipe())
        val n = COLOR_TABLE_SIZE
        assertEquals(0xFF000000.toInt(), identity.first())
        assertEquals(-1, identity.last())
        // Blue runs across, green down, red per block.
        assertEquals(0xFF0000FF.toInt(), identity[n - 1])
        assertEquals(0xFF00FF00.toInt(), identity[(n - 1) * n])
        assertEquals(0xFFFF0000.toInt(), identity[(n - 1) * n * n])

        val recipe = PhotoEditRecipe(exposure = 0.4f, contrast = 0.2f, temperature = 0.3f, saturation = -0.2f)
        val table = buildColorTable(recipe)
        val pixel = intArrayOf(identity[n * n * 12 + n * 20 + 7])
        PhotoColorEngine.applyToPixels(pixel, 1, 1, recipe)
        assertEquals(pixel[0], table[n * n * 12 + n * 20 + 7])
    }

    @Test
    fun looksReachVideosWithoutNeighbourEffects() {
        val look = BUILT_IN_LOOKS.first { !videoColor(it.recipe).isNeutral }
        val color = base.copy(lookId = look.id).color(BUILT_IN_LOOKS)
        assertFalse(color.isNeutral)
        assertFalse(color.hasSpatialEdits)
        assertEquals(0f, color.grain, 0f)
        assertTrue(base.copy(lookId = look.id, lookStrength = 0f).color(BUILT_IN_LOOKS).isNeutral)
        assertTrue(base.copy(lookId = "gone").color(BUILT_IN_LOOKS).isNeutral)
    }

    @Test
    fun trimKeepsAShortestClip() {
        assertEquals(9_500L, base.withStart(20_000L).startMs)
        assertEquals(500L, base.withEnd(-5L, 10_000L).endMs)
        assertEquals(10_000L, base.withEnd(99_000L, 10_000L).endMs)
        val tiny = VideoEdits(endMs = 300L)
        assertEquals(0L, tiny.withStart(200L).startMs)
        assertEquals(300L, tiny.withEnd(100L, 300L).endMs)
    }

    @Test
    fun onlyPlainTrimsAreCopied() {
        fun plan(e: VideoEdits, neutral: Boolean = true, q: VideoQuality = VideoQuality.ORIGINAL) =
            planVideoSave(source, 10_000L, 17_000_000, 30f, e, neutral, q)

        val trimmed = base.copy(startMs = 2_000L)
        assertTrue(plan(trimmed).copiesStream)
        assertTrue(plan(trimmed.copy(volume = 0f)).copiesStream)
        assertTrue(plan(base.copy(volume = 0f)).copiesStream)
        assertFalse(plan(trimmed.copy(volume = 0.5f)).copiesStream)
        assertFalse(plan(trimmed, neutral = false).copiesStream)
        assertFalse(plan(trimmed.copy(speed = 2f)).copiesStream)
        assertFalse(plan(trimmed.turnedClockwise()).copiesStream)
        assertFalse(plan(trimmed, q = VideoQuality.HD).copiesStream)
        // Asking for 1080p from a 1080p video changes nothing, so it can still be copied.
        assertTrue(plan(trimmed, q = VideoQuality.FULL_HD).copiesStream)

        assertTrue(plan(trimmed.copy(speed = 2f)).bitrate <= 17_000_000 * 2.4f)
        assertTrue(plan(base, q = VideoQuality.HD).estimatedBytes < plan(base.copy(speed = 1.5f)).estimatedBytes * 2)
        assertTrue(planVideoSave(source, 10_000L, 0, 0f, trimmed, false, VideoQuality.ORIGINAL).bitrate > 1_500_000)
    }

    @Test
    fun timelineGripsAreEasyToHit() {
        assertEquals(TimelineGrip.START, timelineGripAt(90f, 100f, 500f, 60f, 24f))
        assertEquals(TimelineGrip.END, timelineGripAt(540f, 100f, 500f, 60f, 24f))
        assertEquals(TimelineGrip.PLAYHEAD, timelineGripAt(300f, 100f, 500f, 60f, 24f))
        // Handles that touch are told apart by the side the finger is on.
        assertEquals(TimelineGrip.START, timelineGripAt(98f, 100f, 104f, 60f, 24f))
        assertEquals(TimelineGrip.END, timelineGripAt(108f, 100f, 104f, 60f, 24f))
    }

    @Test
    fun labelsReadNaturally() {
        assertEquals("0:04.5", formatClipTime(4_480L))
        assertEquals("1:00.0", formatClipTime(59_960L))
        assertEquals("1:01:05", formatClipTime(3_665_000L))
        assertEquals("2×", formatSpeed(2f))
        assertEquals("1.5×", formatSpeed(1.5f))
        assertEquals("12 MB", formatFileSize(12_400_000L))
        assertEquals("1.5 GB", formatFileSize(1_500_000_000L))
    }

    @Test
    fun shapesFillTheFrame() {
        val square = cropForAspect(CropAspect.SQUARE, false, 16f / 9f)!!
        assertEquals(1f, square.bottom - square.top, 1e-5f)
        assertEquals(9f / 16f, square.right - square.left, 1e-4f)
        assertEquals(null, cropForAspect(CropAspect.FREE, false, 1f))
    }
}
