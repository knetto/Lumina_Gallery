package com.luminagallery.drive.ui.screens.editor

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.net.Uri
import androidx.activity.ComponentActivity
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import com.luminagallery.drive.AppContainer
import com.luminagallery.drive.LocalAppContainer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

/** Draws both editors for real and uses them. Pictures land in build/editor-shots. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class, qualifiers = "w393dp-h852dp-420dpi")
class EditorScreensTest {
    @get:Rule
    val rule = createAndroidComposeRule<ComponentActivity>()

    private val photo: Bitmap by lazy {
        System.getenv("LUMINA_SHOT_PHOTO")?.let { BitmapFactory.decodeFile(it) } ?: Bitmap.createBitmap(1200, 900, Bitmap.Config.ARGB_8888).apply {
            val c = Canvas(this)
            val p = Paint(Paint.ANTI_ALIAS_FLAG)
            p.shader = LinearGradient(0f, 0f, 0f, 900f, intArrayOf(0xFF4C8FD6.toInt(), 0xFFF3C9A0.toInt(), 0xFF3F6B3A.toInt()), null, Shader.TileMode.CLAMP)
            c.drawRect(0f, 0f, 1200f, 900f, p)
            p.shader = null
            p.color = 0xFFFFF1C0.toInt()
            c.drawCircle(860f, 260f, 90f, p)
            p.color = 0xFF7A3B2E.toInt()
            c.drawRect(260f, 420f, 560f, 760f, p)
        }
    }

    private fun shot(name: String) {
        rule.waitForIdle()
        val dir = File("build/editor-shots").apply { mkdirs() }
        File(dir, "$name.png").outputStream().use {
            rule.onRoot().captureToImage().asAndroidBitmap().compress(Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    private fun show(content: @Composable () -> Unit) = rule.setContent { MaterialTheme(darkColorScheme()) { content() } }

    // Video

    private var saved: Pair<VideoEdits, VideoSavePlan>? = null

    private fun video(hasAudio: Boolean = true) = show {
        VideoEditorContent(
            source = VideoSource(Uri.EMPTY, "beach.mp4", FrameSize(photo.width / 2 * 2, photo.height / 2 * 2), 24_300L, 17_000_000, 30f, hasAudio),
            preview = null,
            frames = List(12) { photo },
            looks = BUILT_IN_LOOKS.filter { it.id == VideoEdits.ORIGINAL_LOOK || !videoColor(it.recipe).isNeutral },
            private = false,
            onPhoto = { _, _, _ -> "frame.jpg" },
            onSave = { e, _, _, plan, _ -> saved = e to plan; "beach_edited.mp4" },
            onGalleryChanged = {}, onSavedAndClose = {}, onDismiss = {}, favorites = listOf(BUILT_IN_LOOKS[3].id)
        )
    }

    private fun tab(name: String) = rule.onNode(hasText(name) and SemanticsMatcher.expectValue(SemanticsProperties.Role, Role.Tab) and hasAnySibling(hasText("Crop") or hasText("Looks"))).performClick()

    private fun slide(label: String, value: Float) {
        rule.onNode(hasContentDescription(label) and hasSetProgress()).performScrollTo()
            .performSemanticsAction(SemanticsActions.SetProgress) { it(value) }
        rule.waitForIdle()
    }

    private fun hasSetProgress() = SemanticsMatcher.keyIsDefined(SemanticsActions.SetProgress)

    @Test
    fun videoPages() {
        video()
        shot("video_clip")
        rule.onNodeWithContentDescription("Save a copy").assertIsDisplayed()
        rule.onNodeWithContentDescription("Split here").performClick()
        rule.waitForIdle()
        shot("video_split_hint")
        rule.onNodeWithContentDescription("Speed 2×").performClick()
        tab("Sound")
        shot("video_sound")
        tab("Adjust")
        slide("Exposure", 0.6f)
        shot("video_adjust")
        rule.onNodeWithText("Effects").performClick()
        slide("Vignette", -0.9f)
        shot("video_effects")
        tab("Looks")
        rule.onAllNodesWithText(BUILT_IN_LOOKS[1].label).onFirst().performClick()
        shot("video_looks")
        tab("Crop")
        rule.onNodeWithContentDescription("Rotate right").performClick()
        shot("video_crop")
        tab("Markup")
        rule.onNodeWithContentDescription("Drawing area").performTouchInput { swipe(center - androidx.compose.ui.geometry.Offset(200f, 100f), center, 200) }
        rule.onNodeWithText("Emoji").performClick()
        rule.onNodeWithText("😂").performClick()
        shot("video_markup")
        tab("Clip")
        rule.onNodeWithContentDescription("Undo").performClick()
        rule.onNodeWithContentDescription("Save a copy").performClick()
        rule.onNodeWithText("Save copy").performClick()
        rule.waitUntil(5_000) { saved != null }
        val made = saved!!.first
        assertEquals(1, made.markup.size)
        assertEquals(1, made.quarterTurns)
        assertEquals(-0.9f, made.recipe.vignette, 1e-3f)
        assertTrue(!saved!!.second.copiesStream)
    }

    @Test
    fun videoTrimAndSave() {
        video()
        rule.onNodeWithContentDescription("Clip start").performSemanticsAction(androidx.compose.ui.semantics.SemanticsActions.SetProgress) { it(5_000f) }
        rule.waitForIdle()
        rule.onNodeWithText("Keeps 0:19.3 of 0:24.3").assertIsDisplayed()
        shot("video_trimmed")
        rule.onNodeWithContentDescription("Save a copy").performClick()
        shot("video_save")
        rule.onNodeWithText("Save copy").performClick()
        rule.waitUntil(5_000) { saved != null }
        assertEquals(5_000L, saved!!.first.startMs)
        assertTrue(saved!!.second.copiesStream)
    }

    @Test
    fun aCutOutPieceIsVisibleInTheStrip() {
        var edits = VideoEdits(endMs = 24_000L).splitAt(8_000L).splitAt(15_000L)
        edits = edits.withPart(edits.partAt(10_000L)!!, keep = false)
        show {
            androidx.compose.foundation.layout.Column {
                VideoTimeline(List(12) { photo }, 24_000L, 0L, 24_000L, edits.parts, { 18_000L }, false, true, {}, {}, { _, _ -> }, {})
                VideoScrubber(edits.parts, { 18_000L }, false, true, {}, {}, {}, {})
            }
        }
        shot("video_cut_strip")
    }

    @Test
    fun saveSheet() {
        show {
            SaveVideoOptions(
                VideoSource(Uri.EMPTY, "a.mp4", FrameSize(3840, 2160), 24_300L, 48_000_000, 60f, true),
                VideoEdits(endMs = 24_300L, turns = 1), neutralColor = false, private = true
            ) { _, _ -> }
        }
        rule.onNodeWithText("2160 × 3840").assertIsDisplayed()
        shot("video_save_sheet")
    }

    @Test
    @Config(qualifiers = "w852dp-h393dp-land-420dpi")
    fun videoLandscape() {
        video(hasAudio = false)
        shot("video_landscape")
    }

    @Test
    @Config(qualifiers = "w320dp-h568dp-320dpi", fontScale = 1.3f)
    fun videoSmallPhone() {
        video()
        shot("video_small")
        tab("Crop")
        shot("video_small_crop")
        tab("Markup")
        shot("video_small_markup")
    }

    // Photo

    private fun photoEditor() {
        val file = File(RuntimeEnvironment.getApplication().filesDir, "shot.jpg")
        file.outputStream().use { photo.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        val container = AppContainer(RuntimeEnvironment.getApplication())
        show {
            CompositionLocalProvider(LocalAppContainer provides container) {
                PhotoEditorScreen("shot", Uri.fromFile(file).toString(), "shot.jpg", true, {}, {})
            }
        }
        rule.waitUntil(30_000) { rule.onAllNodesWithContentDescription("shot.jpg").fetchSemanticsNodes().isNotEmpty() }
    }

    @Test
    fun photoPages() {
        photoEditor()
        shot("photo_magic")
        tab("Adjust")
        slide("Exposure", 0.5f)
        slide("Shadows", -0.4f)
        shot("photo_adjust")
        for (group in listOf("Color", "Effects", "Detail", "Mixer", "Curve", "Toning")) {
            rule.onNodeWithText(group).performClick()
            shot("photo_adjust_${group.lowercase()}")
        }
        tab("Adjust")
        shot("photo_tools_hidden")
        tab("Magic")
        rule.onNodeWithText("Erase").performClick()
        shot("photo_erase")
        rule.onNodeWithContentDescription("Back to all tools").performClick()
        rule.onNodeWithText("Markup").assertIsDisplayed()
    }

    @Test
    fun photoLooks() {
        photoEditor()
        tab("Looks")
        shot("photo_looks")
        rule.onAllNodesWithText(BUILT_IN_LOOKS[1].label).onFirst().performClick()
        rule.onNodeWithContentDescription("Add ${BUILT_IN_LOOKS[1].label} to favorites").performClick()
        rule.waitUntil(5_000) { rule.onAllNodesWithText(FAVORITE_LOOKS).fetchSemanticsNodes().isNotEmpty() }
        rule.onNodeWithText("Film").performClick()
        shot("photo_looks_film")
        rule.onNodeWithContentDescription("Show all looks").performClick()
        shot("photo_looks_grid")
    }

    @Test
    fun photoCrop() {
        photoEditor()
        tab("Crop")
        shot("photo_crop")
        rule.onNodeWithText("1:1").performClick()
        rule.onNodeWithContentDescription("Crop frame").performTouchInput {
            pinch(center - androidx.compose.ui.geometry.Offset(60f, 0f), center - androidx.compose.ui.geometry.Offset(200f, 0f),
                center + androidx.compose.ui.geometry.Offset(60f, 0f), center + androidx.compose.ui.geometry.Offset(200f, 0f))
        }
        slide("Straighten", 8f)
        shot("photo_crop_square")
        tab("Adjust")
        shot("photo_cropped")
        tab("Crop")
        rule.onNodeWithContentDescription("Rotate right").performClick()
        shot("photo_crop_turned")
        rule.onNodeWithContentDescription("Reset crop").performClick()
        shot("photo_crop_reset")
    }

    @Test
    fun photoMarkup() {
        photoEditor()
        tab("Markup")
        val area = rule.onNodeWithContentDescription("Drawing area")
        fun at(x: Float, y: Float) = androidx.compose.ui.geometry.Offset(x, y)
        area.performTouchInput { swipe(center + at(-300f, 120f), center + at(-60f, 220f), 200) }
        shot("photo_markup")
        rule.onNodeWithText("Shapes").performClick()
        shot("photo_markup_shapes")
        rule.onNodeWithContentDescription("Yellow").performClick()
        area.performTouchInput { swipe(center + at(300f, 200f), center + at(120f, -40f), 200) }
        shot("photo_markup_arrow")
        rule.onNodeWithText("Done").performClick()
        rule.onNodeWithText("Text").performClick()
        shot("photo_markup_typing")
        rule.onNodeWithContentDescription("Caption").performTextInput("Hello summer in the mountains")
        shot("photo_markup_typed")
        rule.onNodeWithText("Done").performClick()
        shot("photo_markup_text")
        rule.onNodeWithText("Delete").performClick()
        rule.onNodeWithText("Blur").performClick()
        area.performTouchInput { swipe(center + at(180f, -160f), center + at(320f, -160f), 200) }
        shot("photo_markup_blur")
        rule.onNodeWithText("Eraser").performClick()
        area.performTouchInput { swipe(center + at(-180f, 40f), center + at(-180f, 300f), 300) }
        shot("photo_markup_erased")
    }

    @Test
    @Config(qualifiers = "w320dp-h568dp-320dpi", fontScale = 1.3f)
    fun photoSmallPhone() {
        photoEditor()
        shot("photo_small")
        for (name in listOf("Adjust", "Looks", "Crop", "Markup")) {
            tab(name)
            shot("photo_small_${name.lowercase()}")
        }
    }

    @Test
    @Config(qualifiers = "w852dp-h393dp-land-420dpi")
    fun photoLandscape() {
        photoEditor()
        tab("Adjust")
        shot("photo_landscape")
        rule.onNodeWithText("Markup").assertIsDisplayed()
        tab("Crop")
        shot("photo_landscape_crop")
    }
}
