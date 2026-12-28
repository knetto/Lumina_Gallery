package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import kotlin.math.abs

/** The maths and drawing behind crop, markup, subject edits and cutting video. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = android.app.Application::class)
class EditorToolsTest {
    private val red = 0xFFFF0000.toInt()
    private val white = 0xFFFFFFFF.toInt()

    private fun blank(w: Int, h: Int, color: Int = white) = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply { eraseColor(color) }

    // Sliders

    @Test
    fun slidersHoldAtTheirStartingPoint() {
        assertEquals(0f, sliderValue(0.02f, -1f..1f, 0f, 0.01f), 0f)
        assertEquals(0.05f, sliderValue(0.0512f, -1f..1f, 0f, 0.01f), 1e-6f)
        assertEquals(1f, sliderValue(4f, 0f..1f, 0f, 0.01f), 0f)
        assertEquals(1f, sliderValue(0.99f, 0f..1f, 1f, 0.01f), 0f)
    }

    @Test
    fun everyToneReadsBackWhatItWrote() {
        for (tone in Tone.entries) {
            val changed = tone.set(PhotoEditRecipe(), 0.4f)
            assertEquals(tone.name, 0.4f, tone.get(changed), 0f)
            assertFalse(tone.name, changed.isNeutral)
            assertTrue(tone.name, tone.group.edited(changed))
            assertTrue(tone.name, tone.group.cleared(changed).isNeutral)
            assertEquals(tone.name, tone.perPixel, !videoColor(changed).isNeutral)
        }
    }

    // Crop

    @Test
    fun theFrameFillsTheViewAndStaysCentred() {
        for (crop in listOf(CropRectNorm(), CropRectNorm(0.1f, 0.3f, 0.4f, 0.9f), CropRectNorm(0.5f, 0f, 1f, 0.2f))) {
            val picture = cropViewRect(crop, 1000f, 1400f, 4f / 3f, 60f)
            assertEquals(4f / 3f, picture.width / picture.height, 1e-3f)
            val frame = crop.inside(picture)
            assertEquals(500f, frame.center.x, 0.1f)
            assertEquals(700f, frame.center.y, 0.1f)
            assertTrue(abs(frame.width - 880f) < 0.5f || abs(frame.height - 1280f) < 0.5f)
            assertTrue(frame.width < 880.5f && frame.height < 1280.5f)
        }
    }

    @Test
    fun pinchingKeepsTheRatioAndThePointUnderTheFingers() {
        val crop = CropRectNorm(0.2f, 0.2f, 0.8f, 0.6f)
        val closer = zoomCrop(crop, 2f, 0.25f, 0.5f)
        assertEquals(0.3f, closer.right - closer.left, 1e-4f)
        assertEquals(0.2f, closer.bottom - closer.top, 1e-4f)
        assertEquals(0.35f, closer.left + 0.25f * 0.3f, 1e-4f)
        assertEquals(0.4f, closer.top + 0.5f * 0.2f, 1e-4f)
        val far = zoomCrop(crop, 0.01f, 0.5f, 0.5f)
        assertEquals(1f, far.right - far.left, 1e-4f)
        assertEquals(1.5f, (far.right - far.left) / (far.bottom - far.top), 1e-3f)
        assertTrue(far.top >= 0f && far.bottom <= 1f)
        val tiny = zoomCrop(crop, 1000f, 0.5f, 0.5f)
        assertEquals(MIN_CROP, tiny.bottom - tiny.top, 1e-4f)
    }

    @Test
    fun handlesWinOnlyNearTheEdges() {
        val frame = Rect(100f, 100f, 900f, 700f)
        assertEquals(CropHandle.TOP_LEFT, cropHandleAt(Offset(110f, 90f), frame, 60f))
        assertEquals(CropHandle.BOTTOM, cropHandleAt(Offset(300f, 705f), frame, 60f))
        assertEquals(CropHandle.RIGHT, cropHandleAt(Offset(905f, 400f), frame, 60f))
        assertNull(cropHandleAt(Offset(500f, 400f), frame, 60f))
        assertNull(cropHandleAt(Offset(150f, 150f), Rect(100f, 100f, 200f, 200f), 60f))
    }

    private fun tilted(degrees: Float): IntArray {
        val bitmap = blank(300, 220, 0xFF8FB7D9.toInt())
        Canvas(bitmap).apply {
            rotate(degrees, 150f, 110f)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG)
            paint.color = 0xFF27502F.toInt()
            drawRect(-200f, 130f, 500f, 500f, paint)
            paint.color = 0xFF7A3B2E.toInt()
            drawRect(60f, 60f, 110f, 132f, paint)
        }
        return IntArray(300 * 220).also { bitmap.getPixels(it, 0, 300, 0, 0, 300, 220) }
    }

    @Test
    fun aTiltedHorizonIsTurnedBack() {
        for (tilt in listOf(-7f, -2.5f, 1.5f, 4f)) {
            val found = suggestStraighten(tilted(tilt), 300, 220)
            assertNotNull("$tilt", found)
            assertEquals(-tilt, found!!, 0.35f)
        }
        assertEquals(0f, suggestStraighten(tilted(0f), 300, 220)!!, 0.2f)
    }

    @Test
    fun aPhotoWithoutLinesIsLeftAlone() {
        assertNull(suggestStraighten(IntArray(300 * 220) { white }, 300, 220))
        val random = kotlin.random.Random(3)
        assertNull(suggestStraighten(IntArray(300 * 220) { random.nextInt() or (0xFF shl 24) }, 300, 220))
    }

    // Markup

    private val items = listOf(
        Ink(1, InkKind.PEN, red, 0.02f, listOf(Offset(0.1f, 0.2f), Offset(0.3f, 0.25f), Offset(0.4f, 0.6f))),
        Shape(2, ShapeKind.ARROW, red, 0.02f, Offset(0.2f, 0.7f), Offset(0.6f, 0.4f)),
        Shape(3, ShapeKind.RECT, red, 0.02f, Offset(0.5f, 0.1f), Offset(0.9f, 0.3f), angle = 20f),
        Label(4, "Hi", red, Offset(0.3f, 0.8f), angle = 10f)
    )

    @Test
    fun drawingsTurnTogetherWithThePhoto() {
        for (item in items) {
            var round: MarkupItem = item
            repeat(4) { round = round.remapped(PictureTurn.RIGHT) }
            val a = MarkupPainter.boxOf(item, 800f, 600f)
            val b = MarkupPainter.boxOf(round, 800f, 600f)
            assertEquals(a.center.x, b.center.x, 0.01f)
            assertEquals(a.halfW, b.halfW, 0.01f)
            assertEquals(item, item.remapped(PictureTurn.MIRROR).remapped(PictureTurn.MIRROR).let { if (it == item) it else item.also { _ ->
                assertEquals(a.center.x, MarkupPainter.boxOf(it, 800f, 600f).center.x, 0.01f)
            } })
            val back = item.remapped(PictureTurn.LEFT).remapped(PictureTurn.RIGHT)
            assertEquals(a.center.y, MarkupPainter.boxOf(back, 800f, 600f).center.y, 0.01f)
        }
    }

    @Test
    fun aTurnedPhotoShowsTheSameDrawing() {
        // Drawing and then turning the picture has to match turning first and drawing the remapped items.
        val shapes = items.filterNot { it is Label }
        val flat = blank(400, 300).also { MarkupPainter.draw(Canvas(it), shapes, 400f, 300f) }
        val turned = applyRotateFlip(flat, 90, false, false)
        val direct = blank(300, 400).also { MarkupPainter.draw(Canvas(it), shapes.map { s -> s.remapped(PictureTurn.RIGHT) }, 300f, 400f) }
        val mirrored = applyRotateFlip(flat, 0, true, false)
        val mirrorDirect = blank(400, 300).also { MarkupPainter.draw(Canvas(it), shapes.map { s -> s.remapped(PictureTurn.MIRROR) }, 400f, 300f) }
        assertTrue(difference(turned, direct) < 0.004)
        assertTrue(difference(mirrored, mirrorDirect) < 0.004)
        assertTrue(difference(flat, mirrorDirect) > 0.01)
    }

    private fun difference(a: Bitmap, b: Bitmap): Double {
        assertEquals(a.width, b.width)
        var off = 0
        for (y in 0 until a.height) for (x in 0 until a.width) {
            if (abs(((a.getPixel(x, y) shr 8) and 255) - ((b.getPixel(x, y) shr 8) and 255)) > 90) off++
        }
        return off.toDouble() / (a.width * a.height)
    }

    @Test
    fun drawingsLookTheSameInEverySize() {
        val small = blank(400, 300).also { MarkupPainter.draw(Canvas(it), items, 400f, 300f) }
        val large = blank(1600, 1200).also { MarkupPainter.draw(Canvas(it), items, 1600f, 1200f) }
        assertTrue(difference(small, Bitmap.createScaledBitmap(large, 400, 300, true)) < 0.01)
        assertTrue(difference(small, blank(400, 300)) > 0.02)
    }

    @Test
    fun itemsAreFoundWhereTheyWereDrawn() {
        fun at(x: Float, y: Float) = MarkupPainter.hit(items, Offset(x * 800, y * 600), 800f, 600f, 10f)?.id
        assertEquals(1L, at(0.3f, 0.26f))
        assertEquals(2L, at(0.4f, 0.55f))
        assertEquals(4L, at(0.3f, 0.8f))
        // An outlined box is picked up by its line, so what is inside it can still be reached.
        assertNull(at(0.7f, 0.2f))
        assertNull(at(0.95f, 0.95f))
    }

    @Test
    fun resizingAndTurningKeepsTheMiddle() {
        for (item in items) {
            val before = MarkupPainter.boxOf(item, 800f, 600f)
            val after = MarkupPainter.boxOf(item.scaledAndTurned(2f, 30f, 800f / 600f), 800f, 600f)
            if (item is Ink) {
                // A drawing turns around its average point, which must not creep away over many small turns.
                fun middle(ink: Ink) = ink.points.sumOf { it.x.toDouble() } / ink.points.size
                var many: MarkupItem = item
                repeat(90) { many = many.scaledAndTurned(1f, 4f, 800f / 600f) }
                assertEquals(middle(item), middle(many as Ink), 1e-3)
                assertEquals(item.points[0].x, (many as Ink).points[0].x, 1e-3f)
            } else assertEquals(before.center.x, after.center.x, 3f)
            assertTrue(maxOf(after.halfW, after.halfH) > maxOf(before.halfW, before.halfH) * 1.5f)
        }
    }

    @Test
    fun captionsBreakBetweenWordsAndStayReadable() {
        assertEquals(listOf("Hello summer in the", "mountains"), captionLines("Hello summer in the mountains"))
        assertEquals(listOf("a", "b"), captionLines("a\nb"))
        assertEquals(white, readableOn(0xFF101318.toInt()))
        assertNotEquals(white, readableOn(0xFFFFD60A.toInt()))
        assertEquals(emptyList<MarkupItem>(), emptyList<MarkupItem>().withCaption(Label(0, " ", red), null))
        assertEquals(1, emptyList<MarkupItem>().withCaption(Label(0, "x", red), null).size)
        assertEquals(3, items.withCaption(Label(4, "", red), 4).size)
    }

    @Test
    fun blurHidesDetail() {
        val photo = blank(600, 400)
        Canvas(photo).apply { for (x in 0 until 600 step 8) drawRect(x.toFloat(), 0f, x + 4f, 400f, Paint().apply { color = 0xFF000000.toInt() }) }
        val hidden = photo.copy(Bitmap.Config.ARGB_8888, true)
        val blur = Ink(1, InkKind.BLUR, red, 0.2f, listOf(Offset(0.2f, 0.5f), Offset(0.8f, 0.5f)))
        MarkupPainter.draw(Canvas(hidden), listOf(blur), 600f, 400f, MarkupPainter.blurredCopy(photo, Matrix()))
        val line = (200 until 400).map { hidden.getPixel(it, 200) and 255 }
        assertTrue("${line.min()}..${line.max()}", line.max() - line.min() < 60)
        assertEquals(255, (0 until 600).maxOf { hidden.getPixel(it, 20) and 255 })
    }

    // Subject and background

    @Test
    fun onlyTheChosenSideChanges() = runBlocking {
        val photo = blank(640, 480, 0xFF808080.toInt())
        val mask = subjectMask(FloatArray(64 * 48) { if (it % 64 < 32) 1f else 0f }, 64, 48)!!
        val out = AreaEdits().with(AdjustArea.SUBJECT, PhotoEditRecipe(exposure = 1f, sharpen = 1f)).render(photo, mask)
        assertTrue(out.getPixel(100, 400) and 255 > 170)
        assertEquals(128, out.getPixel(600, 400) and 255)
        assertEquals(128, photo.getPixel(100, 400) and 255)
        val both = AreaEdits(background = PhotoEditRecipe(exposure = -1f)).render(photo, mask)
        assertEquals(128, both.getPixel(100, 10) and 255)
        assertTrue(both.getPixel(600, 470) and 255 < 100)
        assertNull(subjectMask(FloatArray(64 * 48), 64, 48))
    }

    // Video

    private val clip = VideoEdits(endMs = 10_000L)

    @Test
    fun aMiddlePieceCanBeCutOutAndBroughtBack() {
        val split = clip.splitAt(4_000L).splitAt(6_000L)
        assertEquals(3, split.parts.size)
        assertEquals(listOf(Span(0, 10_000)), split.kept)
        val cut = split.withPart(split.partAt(5_000L)!!, keep = false)
        assertEquals(listOf(Span(0, 4_000), Span(6_000, 10_000)), cut.kept)
        assertEquals(8_000L, cut.clipMs)
        assertTrue(cut.isTrimmed(10_000L))
        assertEquals(4_000L, cut.outputAt(5_000L))
        assertEquals(5_000L, cut.outputAt(7_000L))
        assertEquals(2_500L, cut.copy(speed = 2f).outputAt(7_000L))
        assertEquals(split.kept, cut.withPart(cut.partAt(5_000L)!!, keep = true).kept)
        // Splitting what is already gone leaves both halves gone.
        assertEquals(cut.kept, cut.splitAt(5_000L).kept)
    }

    @Test
    fun somethingAlwaysStays() {
        assertEquals(clip, clip.withPart(clip.parts.first(), keep = false))
        val split = clip.splitAt(5_000L)
        val second = split.withPart(split.parts[0], keep = false)
        assertEquals(second, second.withPart(second.parts[1], keep = false))
        // Trimming away the last kept part brings back what is left.
        assertEquals(1_000L, second.copy(endMs = 1_000L).clipMs)
        assertFalse(clip.canSplitAt(100L))
        assertFalse(split.canSplitAt(5_100L))
    }

    @Test
    fun cutsMusicAndDrawingsAreNotStreamCopied() {
        fun copies(e: VideoEdits) = planVideoSave(FrameSize(1920, 1080), 10_000L, 17_000_000, 30f, e, true, VideoQuality.ORIGINAL).copiesStream
        val trimmed = clip.copy(startMs = 1_000L)
        assertTrue(copies(trimmed))
        assertFalse(copies(trimmed.copy(music = MusicTrack("a", "a", 1L))))
        assertFalse(copies(trimmed.copy(markup = items)))
        val split = trimmed.splitAt(4_000L).splitAt(6_000L)
        assertTrue(copies(split))
        assertFalse(copies(split.withPart(split.partAt(5_000L)!!, false)))
    }

    @Test
    fun turningLeftUndoesTurningRight() {
        val shaped = clip.copy(crop = CropRectNorm(0.1f, 0.2f, 0.5f, 0.9f), markup = items)
        for (start in listOf(shaped, shaped.flipped())) {
            val back = start.turnedClockwise().turnedCounterclockwise()
            assertEquals(start.turns, back.turns)
            assertEquals(start.crop.left, back.crop.left, 1e-5f)
            assertEquals(start.crop.bottom, back.crop.bottom, 1e-5f)
        }
        val messy = shaped.turnedClockwise().flipped().turnedClockwise().unshaped(true)
        assertFalse(messy.hasGeometry)
        val before = MarkupPainter.boxOf(items[1], 800f, 600f).center
        val after = MarkupPainter.boxOf(messy.markup[1], 800f, 600f).center
        assertEquals(before.x, after.x, 0.1f)
        assertEquals(before.y, after.y, 0.1f)
    }

    @Test
    fun aVignetteReachesTheVideoButNotItsColourTable() {
        val edits = clip.copy(recipe = PhotoEditRecipe(vignette = -0.8f))
        val color = edits.color(BUILT_IN_LOOKS)
        assertEquals(-0.8f, color.vignette, 0f)
        assertEquals(buildColorTable(PhotoEditRecipe()).toList(), buildColorTable(color).toList())
        // Laid over a frame it darkens exactly like the photo engine does.
        val pixels = IntArray(320 * 180) { 0xFFC0C0C0.toInt() }
        PhotoColorEngine.applyToPixels(pixels, 320, 180, PhotoEditRecipe(vignette = -0.8f))
        val frame = blank(320, 180, 0xFFC0C0C0.toInt())
        paintVideoOverlay(Canvas(frame), 320, 180, clip, -0.8f)
        for ((x, y) in listOf(2 to 2, 160 to 90, 300 to 90, 160 to 4, 40 to 150)) {
            assertEquals(((pixels[y * 320 + x]) and 255).toFloat(), (frame.getPixel(x, y) and 255).toFloat(), 4f)
        }
    }

    @Test
    fun drawingsOnAVideoFollowItsCrop() {
        val dot = Shape(1, ShapeKind.RECT, red, 0.001f, Offset(0.5f, 0.5f), Offset(0.6f, 0.6f), filled = true)
        val frame = blank(200, 200)
        paintVideoOverlay(Canvas(frame), 200, 200, clip.copy(crop = CropRectNorm(0.5f, 0.5f, 1f, 1f), markup = listOf(dot)), 0f)
        assertEquals(red, frame.getPixel(20, 20))
        assertEquals(white, frame.getPixel(60, 60))
    }

    @Test
    fun favouritesComeFirst() {
        val sections = lookSections(BUILT_IN_LOOKS, listOf(BUILT_IN_LOOKS[5].id, "gone"))
        assertEquals(FAVORITE_LOOKS, sections.first().name)
        assertEquals(listOf(BUILT_IN_LOOKS[5]), sections.first().looks)
        assertEquals(BUILT_IN_LOOKS.size - 1, sections.drop(1).sumOf { it.looks.size })
        assertEquals(BUILT_IN_LOOKS.map { it.id }.toSet().size, BUILT_IN_LOOKS.size)
    }
}
