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
            onGalleryChanged = {}, onSavedAndClose = {}, onDismiss = {}
        )
    }

    @Test
    fun videoPages() {
        video()
        shot("video_clip")
        rule.onNodeWithContentDescription("Save a copy").assertIsDisplayed()
        rule.onNodeWithContentDescription("Speed 2×").performClick()
        shot("video_clip_speed")
        rule.onNodeWithText("Adjust").performClick()
        shot("video_adjust")
        rule.onNodeWithText("Looks").performClick()
        rule.waitUntil(20_000) { rule.onAllNodesWithText(BUILT_IN_LOOKS[1].label).fetchSemanticsNodes().isNotEmpty() }
        rule.onNodeWithText(BUILT_IN_LOOKS[1].label).performClick()
        shot("video_looks")
        rule.onNodeWithText("Crop").performClick()
        rule.onNodeWithText("Rotate").performClick()
        shot("video_crop")
        rule.onNodeWithText("Clip").performClick()
        rule.onNodeWithContentDescription("Undo").performClick()
        shot("video_after")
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
        rule.onNodeWithText("Crop").performClick()
        shot("video_small_crop")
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
        for (tab in listOf("Adjust", "Looks", "Crop", "Markup")) {
            rule.onNodeWithText(tab).performClick()
            shot("photo_${tab.lowercase()}")
        }
        rule.onNodeWithText("Magic").performClick()
        rule.onNodeWithText("Erase").performClick()
        shot("photo_erase")
        rule.onNodeWithContentDescription("Back to all tools").performClick()
        rule.onNodeWithText("Markup").assertIsDisplayed()
    }

    @Test
    @Config(qualifiers = "w320dp-h568dp-320dpi", fontScale = 1.3f)
    fun photoSmallPhone() {
        photoEditor()
        shot("photo_small")
        rule.onNodeWithText("Adjust").performClick()
        shot("photo_small_adjust")
    }

    @Test
    @Config(qualifiers = "w852dp-h393dp-land-420dpi")
    fun photoLandscape() {
        photoEditor()
        shot("photo_landscape")
    }
}
