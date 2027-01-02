package com.luminagallery.drive

import androidx.activity.BackEventCompat
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import com.luminagallery.drive.data.repository.LiveTextFontFamily
import com.luminagallery.drive.data.repository.LiveTextQuad
import com.luminagallery.drive.data.repository.LiveTextStyleAnalyzer
import com.luminagallery.drive.data.repository.LiveTextWord
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.GeoTaggedMediaItem
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.model.SidebarAlbumNode
import com.luminagallery.drive.ui.components.AlbumCoverMorphInfo
import com.luminagallery.drive.ui.components.AlbumTransitionOriginTracker
import com.luminagallery.drive.ui.components.BackNavigationGuard
import com.luminagallery.drive.ui.components.EARTH_GLOBE_AGSL_SHADER
import com.luminagallery.drive.ui.components.EdgeBackTouchGuardState
import com.luminagallery.drive.ui.components.HiddenRightEdgeZoomTracker
import com.luminagallery.drive.ui.components.HyperOsDepthStackMath
import com.luminagallery.drive.ui.components.LuminaControlMath
import com.luminagallery.drive.ui.components.LuminaStaggerMath
import com.luminagallery.drive.ui.components.LuminaStaggerState
import com.luminagallery.drive.ui.components.MapGlobeMath
import com.luminagallery.drive.ui.components.MapPhotoCluster
import com.luminagallery.drive.ui.components.MapPinHitTest
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.PopTransitionMode
import com.luminagallery.drive.ui.components.PredictiveSeekHandoff
import com.luminagallery.drive.ui.components.isInSystemEdgeBackZone
import com.luminagallery.drive.ui.components.morphClipRect
import com.luminagallery.drive.ui.components.morphScale
import com.luminagallery.drive.ui.components.returnMorphScrollDelta
import com.luminagallery.drive.ui.screens.folder.SidebarNavigationMath
import com.luminagallery.drive.ui.screens.stories.StoryMorphMath
import com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry
import com.luminagallery.drive.ui.screens.viewer.LiveTextGeometry
import com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem
import com.luminagallery.drive.ui.screens.viewer.SubjectLiftOverlayGeometry
import com.luminagallery.drive.ui.screens.viewer.ViewerDismissDrag
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MotionPolishTest {

    @Test
    fun returnMorph_fullyVisibleTile_keepsScrollPosition() {
        val delta = returnMorphScrollDelta(
            itemStart = 300, itemSize = 200, visibleStart = 0, visibleEnd = 1600,
            edgeMarginPx = 24, centre = false
        )
        assertEquals(0f, delta, 0f)
    }

    @Test
    fun returnMorph_tileClippedAtBottom_nudgesJustEnough() {
        val delta = returnMorphScrollDelta(
            itemStart = 1500, itemSize = 200, visibleStart = 0, visibleEnd = 1600,
            edgeMarginPx = 24, centre = false
        )
        assertEquals(124f, delta, 0f)
    }

    @Test
    fun returnMorph_tileClippedAtTop_nudgesUp() {
        val delta = returnMorphScrollDelta(
            itemStart = -80, itemSize = 200, visibleStart = 0, visibleEnd = 1600,
            edgeMarginPx = 24, centre = false
        )
        assertEquals(-104f, delta, 0f)
    }

    @Test
    fun returnMorph_offscreenTile_isCentred() {
        val delta = returnMorphScrollDelta(
            itemStart = 0, itemSize = 200, visibleStart = 0, visibleEnd = 1600,
            edgeMarginPx = 24, centre = true
        )
        assertEquals(-700f, delta, 0f)
    }

    @Test
    fun predictiveHandoff_capturesReleasedGestureProgress() {
        val handoff = PredictiveSeekHandoff()
        handoff.update(0.10f, seeking = true, settled = false)
        handoff.update(0.32f, seeking = true, settled = false)
        assertEquals(-1f, handoff.releaseProgress, 0f)
        handoff.update(0.34f, seeking = false, settled = false)
        assertEquals(0.32f, handoff.releaseProgress, 0.0001f)
        // Stays latched for the rest of the commit animation.
        handoff.update(0.80f, seeking = false, settled = false)
        assertEquals(0.32f, handoff.releaseProgress, 0.0001f)
        handoff.update(0f, seeking = false, settled = true)
        assertEquals(-1f, handoff.releaseProgress, 0f)
    }

    @Test
    fun predictiveHandoff_regularNavigationNeverLatches() {
        val handoff = PredictiveSeekHandoff()
        handoff.update(0.5f, seeking = false, settled = false)
        assertEquals(-1f, handoff.releaseProgress, 0f)
    }

    @Test
    fun gestureResistance_isMonotonicAndBounded() {
        assertEquals(0f, OneUiMotion.gestureResistance(0f), 0f)
        assertEquals(1f, OneUiMotion.gestureResistance(1f), 0.0001f)
        var previous = 0f
        for (i in 1..20) {
            val v = OneUiMotion.gestureResistance(i / 20f)
            assertTrue(v >= previous)
            previous = v
        }
    }

    @Test
    fun scopedBounds_isolateIdenticalPhotosAcrossScreensAndClearOffscreenSafely() {
        val tracker = AlbumTransitionOriginTracker()
        val homeRect = Rect(10f, 200f, 260f, 450f)
        val folderRect = Rect(540f, 900f, 790f, 1150f)

        val homeToken = tracker.allocateBoundsToken()
        val folderToken = tracker.allocateBoundsToken()
        tracker.recordBounds("media_42", homeRect, 1080f, 2400f, scopeId = "home_1", token = homeToken)
        tracker.recordBounds("media_42", folderRect, 1080f, 2400f, scopeId = "folder_1", token = folderToken)

        assertEquals(homeRect, tracker.boundsFor("media_42", scopeId = "home_1"))
        assertEquals(folderRect, tracker.boundsFor("media_42", scopeId = "folder_1"))

        // Recording another item in folder_1 then clearing media_42 must NOT fall back to home_1's rect.
        val otherToken = tracker.allocateBoundsToken()
        tracker.recordBounds("media_99", Rect(0f, 0f, 250f, 250f), 1080f, 2400f, scopeId = "folder_1", token = otherToken)
        tracker.clearBounds("media_42", scopeId = "folder_1", token = folderToken)
        assertNull(tracker.boundsFor("media_42", scopeId = "folder_1"))
        assertEquals(homeRect, tracker.boundsFor("media_42", scopeId = "home_1"))

        // Stale token cannot delete a newer recording for the same key.
        val refreshedToken = tracker.allocateBoundsToken()
        tracker.recordBounds("media_42", folderRect, 1080f, 2400f, scopeId = "folder_1", token = refreshedToken)
        tracker.clearBounds("media_42", scopeId = "folder_1", token = folderToken)
        assertEquals(folderRect, tracker.boundsFor("media_42", scopeId = "folder_1"))
    }

    @Test
    fun boundsRevision_onlyBumpsForWatchedMorphTarget() {
        val tracker = AlbumTransitionOriginTracker()
        val initialRev = tracker.boundsRevision
        tracker.recordBounds("media_unwatched", Rect(0f, 0f, 200f, 200f), 1080f, 2400f, scopeId = "s1", token = 1)
        assertEquals(initialRev, tracker.boundsRevision)

        tracker.watchTargetKey("viewer_entry_1", "media_target")
        tracker.recordBounds("media_target", Rect(100f, 300f, 400f, 600f), 1080f, 2400f, scopeId = "s1", token = 2)
        assertEquals(initialRev + 1, tracker.boundsRevision)

        tracker.clearBounds("media_target", scopeId = "s1", token = 2)
        assertEquals(initialRev + 2, tracker.boundsRevision)
    }

    @Test
    fun activeMorphHiding_isStrictlyScopedToParentScreen() {
        val tracker = AlbumTransitionOriginTracker()
        tracker.setActiveMorph("viewer_1", "media_7", scopeId = "folder_entry")
        assertTrue(tracker.isSourceHidden("folder_entry", "media_7"))
        assertFalse(tracker.isSourceHidden("home_entry", "media_7"))
        assertFalse(tracker.isSourceHidden("folder_entry", "media_8"))
        tracker.clearActiveMorph("viewer_1")
        assertFalse(tracker.isSourceHidden("folder_entry", "media_7"))
    }

    @Test
    fun morphProjection_mapsContentExactlyOntoTargetRectWithoutStretch() {
        // Landscape photo (1080x720 centered vertically) morphing into a 320x320 square tile
        val source = Rect(0f, 640f, 1080f, 1360f)
        val target = Rect(380f, 920f, 700f, 1240f)
        val scale = morphScale(source, target)
        val clip = morphClipRect(source, target, scale, cropBias = 0.5f)
        assertEquals(target.width, clip.width * scale, 0.5f)
        assertEquals(target.height, clip.height * scale, 0.5f)
        assertEquals(source.center.x, clip.center.x, 0.5f)
        assertEquals(source.center.y, clip.center.y, 0.5f)

        // Full-screen PersonDetail (1080x2400) morphing into top-aligned circular avatar (270x270)
        val screen = Rect(0f, 0f, 1080f, 2400f)
        val avatar = Rect(60f, 420f, 330f, 690f)
        val personScale = morphScale(screen, avatar)
        val personClip = morphClipRect(screen, avatar, personScale, cropBias = 0f)
        assertEquals(0f, personClip.top, 0.5f)
        assertEquals(avatar.width, personClip.width * personScale, 0.5f)
        assertEquals(avatar.height, personClip.height * personScale, 0.5f)
    }

    @Test
    fun viewerDismissDrag_tracks2DTranslationScaleAndDynamicCornerRadius() {
        val drag = ViewerDismissDrag()
        val viewportH = 2000f
        assertEquals(1f, drag.scale(viewportH), 0.0001f)
        assertEquals(1f, drag.backdropAlpha(viewportH), 0.0001f)
        assertEquals(0f, drag.cornerRadiusPx(viewportH, density = 3f), 0.0001f)

        drag.dragBy(deltaX = 100f, deltaY = 360f)
        assertTrue(drag.offsetX > 0f)
        assertEquals(360f, drag.offsetPx, 0.001f)
        assertTrue(drag.scale(viewportH) < 1f)
        assertTrue(drag.backdropAlpha(viewportH) < 1f)
        assertTrue(drag.cornerRadiusPx(viewportH, density = 3f) > 0f)

        val rect = Rect(0f, 400f, 1000f, 1600f)
        val transformed = drag.transform(rect, Offset(500f, 1000f))
        assertEquals(rect.center.x + drag.offsetX, transformed.center.x, 0.5f)
        assertEquals(rect.center.y + drag.offsetPx, transformed.center.y, 0.5f)
    }

    @Test
    fun tracker_recordsPersonCoverAndDualEdgePopModes() {
        val tracker = AlbumTransitionOriginTracker()
        tracker.recordAlbumCover("person_p1", AlbumCoverMorphInfo.Person(cropPath = "/tmp/a.jpg", isPet = false))
        assertNotNull(tracker.albumCoverFor("person_p1") as? AlbumCoverMorphInfo.Person)

        tracker.notePop(dimBackground = true, mode = PopTransitionMode.PREDICTIVE_RIGHT_CARD, swipeEdge = 1)
        assertEquals(PopTransitionMode.PREDICTIVE_RIGHT_CARD, tracker.activePopMode)
        assertEquals(OneUiMotion.PREDICTIVE_PAGE_POP_MS, tracker.activePageSlideDurationMs)
        assertEquals(1, tracker.backGestureEdge)

        tracker.notePush(dimBackground = false)
        assertEquals(PopTransitionMode.NONE, tracker.activePopMode)
        assertFalse(tracker.lastNavWasPop)
    }

    @Test
    fun storyMorphMath_openPredictiveDragAndCloseLandPixelExactWithoutStretch() {
        val cw = 1080f
        val ch = 2400f
        val fullRect = Rect(0f, 0f, cw, ch)
        // Compact story card (156dp x 192dp scaled ~3x -> 468x576)
        val cardRect = Rect(60f, 1100f, 528f, 1676f)
        val cardCornerPx = 66f

        // 1. Open t = 0f maps visible clipped bounds EXACTLY onto cardRect with uniform cover scale
        val openStart = StoryMorphMath.computeRectMorphTransform(
            containerW = cw,
            containerH = ch,
            fromRect = cardRect,
            toRect = fullRect,
            fromCornerPx = cardCornerPx,
            toCornerPx = 0f,
            progress = 0f,
            isClosing = false,
            hasOrigin = true
        )
        assertEquals(cardRect.left, openStart.translationX + openStart.clipLeft * openStart.scale, 0.5f)
        assertEquals(cardRect.top, openStart.translationY + openStart.clipTop * openStart.scale, 0.5f)
        assertEquals(cardRect.right, openStart.translationX + openStart.clipRight * openStart.scale, 0.5f)
        assertEquals(cardRect.bottom, openStart.translationY + openStart.clipBottom * openStart.scale, 0.5f)
        assertEquals(cardCornerPx, openStart.localCornerRadiusPx * openStart.scale, 0.5f)
        assertEquals(0f, openStart.chromeAlpha, 0.001f)
        assertEquals(1f, openStart.contentAlpha, 0.001f)
        assertTrue(openStart.needsClip)

        // 2. Open t = 1f fills screen cleanly with no clip and full chrome
        val openEnd = StoryMorphMath.computeRectMorphTransform(
            containerW = cw,
            containerH = ch,
            fromRect = cardRect,
            toRect = fullRect,
            fromCornerPx = cardCornerPx,
            toCornerPx = 0f,
            progress = 1f,
            isClosing = false,
            hasOrigin = true
        )
        assertEquals(1f, openEnd.scale, 0.001f)
        assertEquals(0f, openEnd.translationX, 0.001f)
        assertEquals(0f, openEnd.translationY, 0.001f)
        assertEquals(1f, openEnd.chromeAlpha, 0.001f)
        assertFalse(openEnd.needsClip)

        // 3. Predictive back preview drifts away from swiped edge & shrinks smoothly
        val (leftPbRect, leftEased) = StoryMorphMath.computePredictiveBackRect(cw, ch, 0.5f, BackEventCompat.EDGE_LEFT)
        val (rightPbRect, _) = StoryMorphMath.computePredictiveBackRect(cw, ch, 0.5f, BackEventCompat.EDGE_RIGHT)
        assertTrue(leftEased > 0f)
        assertTrue(leftPbRect.width < cw)
        assertTrue(leftPbRect.center.x > cw * 0.5f)
        assertTrue(rightPbRect.center.x < cw * 0.5f)

        // 4. Close starting from dragged rect lands pixel-exact on cardRect with monotonic backdrop fade
        val (dragRect, dragFrac) = StoryMorphMath.computeDraggedRect(cw, ch, dragOffsetX = 40f, dragOffsetY = 210f)
        val releaseBackdrop = StoryMorphMath.MAX_BACKDROP_ALPHA * (1f - dragFrac * 0.88f)
        val closeStart = StoryMorphMath.computeRectMorphTransform(
            containerW = cw,
            containerH = ch,
            fromRect = dragRect,
            toRect = cardRect,
            fromCornerPx = 78f * dragFrac,
            toCornerPx = cardCornerPx,
            progress = 0f,
            isClosing = true,
            hasOrigin = true,
            fromBackdropAlpha = releaseBackdrop,
            fromChromeAlpha = 0f
        )
        val closeMid = StoryMorphMath.computeRectMorphTransform(
            containerW = cw,
            containerH = ch,
            fromRect = dragRect,
            toRect = cardRect,
            fromCornerPx = 78f * dragFrac,
            toCornerPx = cardCornerPx,
            progress = 0.5f,
            isClosing = true,
            hasOrigin = true,
            fromBackdropAlpha = releaseBackdrop,
            fromChromeAlpha = 0f
        )
        val closeEnd = StoryMorphMath.computeRectMorphTransform(
            containerW = cw,
            containerH = ch,
            fromRect = dragRect,
            toRect = cardRect,
            fromCornerPx = 78f * dragFrac,
            toCornerPx = cardCornerPx,
            progress = 1f,
            isClosing = true,
            hasOrigin = true,
            fromBackdropAlpha = releaseBackdrop,
            fromChromeAlpha = 0f
        )
        assertEquals(releaseBackdrop, closeStart.backdropAlpha, 0.001f)
        assertTrue(closeMid.backdropAlpha < closeStart.backdropAlpha)
        assertEquals(0f, closeEnd.backdropAlpha, 0.001f)
        assertEquals(0f, closeMid.chromeAlpha, 0.001f)
        assertEquals(1f, closeEnd.contentAlpha, 0.001f)
        assertEquals(cardRect.left, closeEnd.translationX + closeEnd.clipLeft * closeEnd.scale, 0.5f)
        assertEquals(cardRect.top, closeEnd.translationY + closeEnd.clipTop * closeEnd.scale, 0.5f)
        assertEquals(cardRect.right, closeEnd.translationX + closeEnd.clipRight * closeEnd.scale, 0.5f)
        assertEquals(cardRect.bottom, closeEnd.translationY + closeEnd.clipBottom * closeEnd.scale, 0.5f)
    }

    @Test
    fun faceOverlayGeometry_mapsBoxesHitTestsSmallestAndClampsEdgeNamePills() {
        val imageRect = Rect(0f, 400f, 1000f, 1200f) // landscape 1000x800 photo centered in 1000x1600 screen
        val faceBox = PersonMemoryEngine.FaceBox(0.20f, 0.25f, 0.40f, 0.50f)
        val screenRect = FaceOverlayGeometry.mapNormalizedBoxToScreen(faceBox, imageRect)
        assertEquals(200f, screenRect.left, 0.1f)
        assertEquals(600f, screenRect.top, 0.1f)
        assertEquals(400f, screenRect.right, 0.1f)
        assertEquals(800f, screenRect.bottom, 0.1f)

        // Screen tap inside image maps to normalized coords; tap in letterbox returns null
        val insideTap = FaceOverlayGeometry.mapScreenTapToNormalized(Offset(500f, 800f), imageRect)
        assertNotNull(insideTap)
        assertEquals(0.5f, insideTap?.x ?: -1f, 0.001f)
        assertEquals(0.5f, insideTap?.y ?: -1f, 0.001f)
        assertNull(FaceOverlayGeometry.mapScreenTapToNormalized(Offset(500f, 120f), imageRect))

        // Hit-testing ignores full-frame manual tags and prefers smaller tight face inside larger pet box
        val manualFullTag = OverlayFaceItem(
            faceId = "f_manual", personId = "p0", displayName = "Manual", isNamed = true,
            isPet = false, entityKind = "HUMAN", cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.05f, 0.05f, 0.95f, 0.95f)
        )
        val largePet = OverlayFaceItem(
            faceId = "f_pet", personId = "p1", displayName = "Max", isNamed = true,
            isPet = true, entityKind = "PET_DOG", cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.15f, 0.20f, 0.55f, 0.70f)
        )
        val smallHuman = OverlayFaceItem(
            faceId = "f_human", personId = "p2", displayName = "Alex", isNamed = true,
            isPet = false, entityKind = "HUMAN", cropPath = null,
            normalizedBox = faceBox
        )
        val hit = FaceOverlayGeometry.hitTestFaceBox(
            tap = Offset(300f, 700f),
            items = listOf(manualFullTag, largePet, smallHuman),
            imageRect = imageRect,
            touchPaddingPx = 24f
        )
        assertEquals("f_human", hit?.faceId)
        assertNull(
            FaceOverlayGeometry.hitTestFaceBox(
                tap = Offset(850f, 1050f),
                items = listOf(manualFullTag, largePet, smallHuman),
                imageRect = imageRect,
                touchPaddingPx = 24f
            )
        )

        // Contour-aware hit-testing: stale huge pet box (spanning owner + dog + pavement) shrinks
        // its tap hitbox to the tight YOLOv8n-seg dog contour so tapping empty pavement misses
        // while tapping inside the dog hits the dog and tapping the owner hits the owner!
        val staleBabs = OverlayFaceItem(
            faceId = "f_babs", personId = "p_babs", displayName = "Babs", isNamed = true,
            isPet = true, entityKind = "PET_DOG", cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.314f, 0.318f, 0.945f, 0.947f)
        )
        val corne = OverlayFaceItem(
            faceId = "f_corne", personId = "p_corne", displayName = "Corné", isNamed = true,
            isPet = false, entityKind = "HUMAN", cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.510f, 0.388f, 0.616f, 0.449f)
        )
        val tightDogContour = List(16) { i ->
            val a = (2.0 * Math.PI * i) / 16.0
            FaceClusteringEngine.Point2D(
                x = 0.71f + (0.11f * kotlin.math.cos(a)).toFloat(),
                y = 0.62f + (0.17f * kotlin.math.sin(a)).toFloat()
            )
        }
        val contourMap = mapOf("f_babs" to tightDogContour)
        // Tapping empty brick pavement at (0.38, 0.85) inside stale Babs box -> must NOT hit Babs!
        assertNull(
            FaceOverlayGeometry.hitTestFaceBox(
                tap = Offset(imageRect.left + 0.38f * imageRect.width, imageRect.top + 0.85f * imageRect.height),
                items = listOf(staleBabs, corne),
                imageRect = imageRect,
                touchPaddingPx = 24f,
                faceContoursByFaceId = contourMap
            )
        )
        // Tapping right on the dog (0.71, 0.62) -> hits Babs!
        assertEquals(
            "f_babs",
            FaceOverlayGeometry.hitTestFaceBox(
                tap = Offset(imageRect.left + 0.71f * imageRect.width, imageRect.top + 0.62f * imageRect.height),
                items = listOf(staleBabs, corne),
                imageRect = imageRect,
                touchPaddingPx = 24f,
                faceContoursByFaceId = contourMap
            )?.faceId
        )
        // Tapping right on Corné (0.56, 0.42) -> hits Corné!
        assertEquals(
            "f_corne",
            FaceOverlayGeometry.hitTestFaceBox(
                tap = Offset(imageRect.left + 0.56f * imageRect.width, imageRect.top + 0.42f * imageRect.height),
                items = listOf(staleBabs, corne),
                imageRect = imageRect,
                touchPaddingPx = 24f,
                faceContoursByFaceId = contourMap
            )?.faceId
        )

        // Edge pill clamping: face near right & bottom edges stays inside screen and flips above box
        val bottomRightFace = Rect(880f, 1420f, 990f, 1540f)
        val pillAnchor = FaceOverlayGeometry.computeNamePillAnchor(
            faceRect = bottomRightFace,
            pillWidthPx = 240f,
            pillHeightPx = 64f,
            viewportWidth = 1000f,
            viewportHeight = 1600f,
            gapPx = 12f,
            topSafePx = 120f,
            bottomSafePx = 140f,
            sideMarginPx = 16f
        )
        assertTrue("Pill must not clip past right edge: x=${pillAnchor.x}", pillAnchor.x + 240f <= 1000f - 16f + 0.5f)
        assertTrue("Pill must flip above near-bottom face: y=${pillAnchor.y}", pillAnchor.y < bottomRightFace.top)

        // Collision-free group-photo pill layout (3 side-by-side boys like brick arch photo):
        // all 3 pills stay inside safe bounds and have ZERO pill-on-pill overlap!
        val threeTightBoys = listOf(
            FaceOverlayGeometry.PillLayoutRequest("b1", Rect(430f, 650f, 515f, 750f), 190f, 56f, priority = 2),
            FaceOverlayGeometry.PillLayoutRequest("b2", Rect(545f, 675f, 625f, 770f), 190f, 56f, priority = 1),
            FaceOverlayGeometry.PillLayoutRequest("b3", Rect(615f, 660f, 695f, 755f), 190f, 56f, priority = 0)
        )
        val anchors = FaceOverlayGeometry.layoutNamePillAnchors(
            requests = threeTightBoys,
            viewportWidth = 1000f,
            viewportHeight = 1600f,
            gapPx = 12f,
            topSafePx = 120f,
            bottomSafePx = 140f,
            sideMarginPx = 16f,
            pillSpacingPx = 8f
        )
        assertEquals(3, anchors.size)
        val placedRects = threeTightBoys.map { req ->
            val a = anchors[req.faceId]!!
            assertTrue("Pill ${req.faceId} x within bounds", a.x >= 15.5f && a.x + req.pillWidthPx <= 1000f - 15.5f)
            assertTrue("Pill ${req.faceId} y within safe bounds", a.y >= 119.5f && a.y + req.pillHeightPx <= 1600f - 139.5f)
            Rect(a.x, a.y, a.x + req.pillWidthPx, a.y + req.pillHeightPx)
        }
        for (i in placedRects.indices) {
            for (j in i + 1 until placedRects.size) {
                val r1 = placedRects[i]
                val r2 = placedRects[j]
                val overlaps = r1.left < r2.right && r1.right > r2.left && r1.top < r2.bottom && r1.bottom > r2.top
                assertFalse("Group pills $i ($r1) and $j ($r2) must not overlap", overlaps)
            }
        }
    }

    @Test
    fun crowdedOverlayPrefersTheNearestFaceAndLeavesRoomForMissedFaceTaps() {
        val bounds = Rect(0f, 0f, 500f, 500f)
        val left = OverlayFaceItem("left", "1", "Unnamed", false, false, "HUMAN", null,
            PersonMemoryEngine.FaceBox(0.20f, 0.20f, 0.24f, 0.28f))
        val right = left.copy(faceId = "right", normalizedBox = PersonMemoryEngine.FaceBox(0.25f, 0.20f, 0.27f, 0.26f))
        assertEquals("left", FaceOverlayGeometry.hitTestFaceBox(Offset(121f, 130f), listOf(right, left), bounds, 7f,
            preferNearestCenter = true)?.faceId)
        assertNull(FaceOverlayGeometry.hitTestFaceBox(Offset(144f, 121f), listOf(left, right), bounds, 7f,
            preferNearestCenter = true))
    }

    @Test
    fun faceOverlayAdjustBox_movesResizesClampsAndHitsCornerHandles() {
        val imageRect = Rect(0f, 200f, 1000f, 1200f) // 1000x1000 image
        val initial = PersonMemoryEngine.FaceBox(0.30f, 0.30f, 0.50f, 0.50f)
        val screenRect = FaceOverlayGeometry.mapNormalizedBoxToScreen(initial, imageRect)

        // Corner hit testing detects all 4 handles & interior move
        assertEquals(
            FaceOverlayGeometry.BoxDragHandle.TOP_LEFT,
            FaceOverlayGeometry.hitTestAdjustHandle(Offset(screenRect.left + 4f, screenRect.top + 4f), screenRect, 36f)
        )
        assertEquals(
            FaceOverlayGeometry.BoxDragHandle.BOTTOM_RIGHT,
            FaceOverlayGeometry.hitTestAdjustHandle(Offset(screenRect.right - 2f, screenRect.bottom - 2f), screenRect, 36f)
        )
        assertEquals(
            FaceOverlayGeometry.BoxDragHandle.MOVE,
            FaceOverlayGeometry.hitTestAdjustHandle(screenRect.center, screenRect, 36f)
        )

        // Moving box right & down updates cleanly and clamps inside [0..1]
        val moved = FaceOverlayGeometry.applyBoxDragDelta(
            box = initial,
            handle = FaceOverlayGeometry.BoxDragHandle.MOVE,
            deltaScreen = Offset(900f, 900f),
            imageRect = imageRect
        )
        assertEquals(0.80f, moved.left, 0.001f)
        assertEquals(1.00f, moved.right, 0.001f)
        assertEquals(0.80f, moved.top, 0.001f)
        assertEquals(1.00f, moved.bottom, 0.001f)

        // Corner drag never collapses below minimum span (0.035f)
        val shrunk = FaceOverlayGeometry.applyBoxDragDelta(
            box = initial,
            handle = FaceOverlayGeometry.BoxDragHandle.TOP_LEFT,
            deltaScreen = Offset(500f, 500f),
            imageRect = imageRect
        )
        assertTrue(shrunk.width >= 0.034f)
        assertTrue(shrunk.height >= 0.034f)

        // Centered scale expands & shrinks around the exact box center
        val scaledUp = FaceOverlayGeometry.scaleBoxCentered(initial, 1.25f)
        assertEquals(initial.centerX, scaledUp.centerX, 0.001f)
        assertEquals(initial.centerY, scaledUp.centerY, 0.001f)
        assertEquals(0.25f, scaledUp.width, 0.001f)

        // "+ Add" click-to-place square centers cleanly on tap and returns null outside imageRect
        val tappedBox = FaceOverlayGeometry.createBoxCenteredAtTap(Offset(500f, 700f), imageRect)
        assertNotNull(tappedBox)
        assertEquals(0.50f, tappedBox?.centerX ?: -1f, 0.001f)
        assertEquals(0.50f, tappedBox?.centerY ?: -1f, 0.001f)
        assertNull(FaceOverlayGeometry.createBoxCenteredAtTap(Offset(500f, 50f), imageRect))

        // "+ Add" drag-to-draw square maps both forward and reversed corner drags cleanly
        val drawnForward = FaceOverlayGeometry.createBoxFromDragPoints(Offset(200f, 400f), Offset(450f, 650f), imageRect)
        val drawnReverse = FaceOverlayGeometry.createBoxFromDragPoints(Offset(450f, 650f), Offset(200f, 400f), imageRect)
        assertNotNull(drawnForward)
        assertEquals(0.20f, drawnForward?.left ?: -1f, 0.001f)
        assertEquals(0.45f, drawnForward?.right ?: -1f, 0.001f)
        assertEquals(0.20f, drawnForward?.top ?: -1f, 0.001f)
        assertEquals(0.45f, drawnForward?.bottom ?: -1f, 0.001f)
        assertEquals(drawnForward, drawnReverse)

        // Point-on-box hit check distinguishes box interior/handles vs outside photo area
        assertTrue(FaceOverlayGeometry.isPointOnBoxOrHandles(screenRect.center, screenRect, 30f))
        assertTrue(FaceOverlayGeometry.isPointOnBoxOrHandles(Offset(screenRect.left - 18f, screenRect.top - 18f), screenRect, 30f))
        assertFalse(FaceOverlayGeometry.isPointOnBoxOrHandles(Offset(900f, 1100f), screenRect, 30f))
    }

    @Test
    fun liveTextGeometry_hitTestsWordsTracksMultilineDragBuildsParagraphTextAndExtractsUrls() {
        val imageRect = Rect(0f, 100f, 1000f, 1100f) // 1000x1000 fitted image
        val words = listOf(
            LiveTextWord(0, blockIndex = 0, lineIndex = 0, wordIndexInLine = 0, text = "Hello", left = 0.10f, top = 0.20f, right = 0.25f, bottom = 0.25f),
            LiveTextWord(1, blockIndex = 0, lineIndex = 0, wordIndexInLine = 1, text = "world", left = 0.28f, top = 0.20f, right = 0.44f, bottom = 0.25f),
            LiveTextWord(2, blockIndex = 0, lineIndex = 1, wordIndexInLine = 0, text = "Visit", left = 0.10f, top = 0.28f, right = 0.22f, bottom = 0.33f),
            LiveTextWord(3, blockIndex = 0, lineIndex = 1, wordIndexInLine = 1, text = "www.lumina.app.", left = 0.25f, top = 0.28f, right = 0.55f, bottom = 0.33f),
            LiveTextWord(4, blockIndex = 1, lineIndex = 2, wordIndexInLine = 0, text = "Footer", left = 0.10f, top = 0.60f, right = 0.26f, bottom = 0.65f)
        )

        // 1. Direct word hit, padded hit, and blank-area miss
        assertEquals(1, LiveTextGeometry.hitTestWord(Offset(350f, 325f), words, imageRect, paddingPx = 20f))
        assertEquals(0, LiveTextGeometry.hitTestWord(Offset(88f, 325f), words, imageRect, paddingPx = 20f))
        assertNull(LiveTextGeometry.hitTestWord(Offset(850f, 950f), words, imageRect, paddingPx = 20f))

        // 2. Dragging across lines resolves reading-order word cleanly
        assertEquals(3, LiveTextGeometry.findNearestWordForDrag(Offset(420f, 405f), words, imageRect))
        assertEquals(4, LiveTextGeometry.findNearestWordForDrag(Offset(180f, 725f), words, imageRect))

        // 3. Selected text preserves spaces within line, \n between lines, and \n\n between blocks
        assertEquals("Hello world", LiveTextGeometry.buildSelectedText(words, 0..1))
        assertEquals("Hello world\nVisit www.lumina.app.\n\nFooter", LiveTextGeometry.buildSelectedText(words, 0..4))
        assertEquals("world\nVisit", LiveTextGeometry.buildSelectedText(words, 2..1)) // handles reversed range too!

        // 4. Start & end teardrop handles hit-test accurately
        val firstR = LiveTextGeometry.mapWordToScreen(words[0], imageRect)
        val lastR = LiveTextGeometry.mapWordToScreen(words[3], imageRect)
        val (startH, endH) = LiveTextGeometry.computeHandleCenters(firstR, lastR, handleOffsetPx = 24f)
        assertEquals(
            LiveTextGeometry.SelectionDragMode.START_HANDLE,
            LiveTextGeometry.hitTestSelectionHandle(startH + Offset(4f, 2f), startH, endH, hitRadiusPx = 40f)
        )
        assertEquals(
            LiveTextGeometry.SelectionDragMode.END_HANDLE,
            LiveTextGeometry.hitTestSelectionHandle(endH - Offset(3f, 4f), startH, endH, hitRadiusPx = 40f)
        )
        assertNull(LiveTextGeometry.hitTestSelectionHandle(Offset(900f, 900f), startH, endH, hitRadiusPx = 40f))

        // 5. Smart URL extraction normalizes www. links and strips trailing punctuation
        assertEquals("https://www.lumina.app", LiveTextGeometry.extractFirstUrl("Visit www.lumina.app."))
        assertEquals("https://example.org/docs", LiveTextGeometry.extractFirstUrl("See https://example.org/docs, thanks!"))
        assertNull(LiveTextGeometry.extractFirstUrl("Just plain photo text"))
    }

    @Test
    fun liveTextLensUpgrade_orientedQuadsColorContrastTypographySpansAndSmartEntities() {
        // 1. Oriented quad extraction on 30° tilted text inside a non-square 1600x900 photo
        val imgW = 1600f
        val imgH = 900f
        val cx = 600f
        val cy = 450f
        val halfW = 160f // true width = 320px
        val halfH = 22f  // true height = 44px
        val rad = Math.toRadians(30.0)
        val ux = kotlin.math.cos(rad).toFloat()
        val uy = kotlin.math.sin(rad).toFloat()
        val vx = -uy
        val vy = ux
        fun pt(lx: Float, ly: Float) = (cx + ux * lx + vx * ly) to (cy + uy * lx + vy * ly)
        val corners30 = listOf(pt(-halfW, -halfH), pt(halfW, -halfH), pt(halfW, halfH), pt(-halfW, halfH))

        val extracted = LiveTextStyleAnalyzer.extractQuadAndAngle(
            cornerPoints = corners30,
            leftPx = 440f,
            topPx = 350f,
            rightPx = 760f,
            bottomPx = 550f, // axis-aligned bbox is massively inflated to 200px tall!
            fallbackAngleDeg = 30f,
            imgW = imgW,
            imgH = imgH
        )
        assertEquals(30f, extracted.angleDeg, 0.2f)
        assertEquals(320f, extracted.orientedWidthPx, 1f)
        assertEquals(44f, extracted.orientedHeightPx, 1f)

        // Vertical 90° text is NOT clamped to 45°!
        val verticalCorners = listOf(520f to 100f, 520f to 360f, 480f to 360f, 480f to 100f)
        val extractedVert = LiveTextStyleAnalyzer.extractQuadAndAngle(
            cornerPoints = verticalCorners,
            leftPx = 480f, topPx = 100f, rightPx = 520f, bottomPx = 360f,
            fallbackAngleDeg = 0f,
            imgW = imgW, imgH = imgH
        )
        assertEquals(90f, extractedVert.angleDeg, 0.5f)
        assertEquals(260f, extractedVert.orientedWidthPx, 1f)
        assertEquals(40f, extractedVert.orientedHeightPx, 1f)

        // 2. Mapping 30° quad to a 16:9 screen rect preserves exact isotropic angle, size, and tilted hit-testing
        val screenRect = Rect(0f, 50f, 800f, 500f) // exact 0.5x scale of 1600x900
        val tiltedWord = LiveTextWord(
            globalIndex = 0, blockIndex = 0, lineIndex = 0, wordIndexInLine = 0,
            text = "OPEN",
            left = 440f / imgW, top = 350f / imgH, right = 760f / imgW, bottom = 550f / imgH,
            angleDeg = extracted.angleDeg,
            quad = extracted.quad
        )
        val oriented = LiveTextGeometry.mapWordToOrientedBox(tiltedWord, screenRect)
        assertEquals(30f, oriented.angleDeg, 0.3f)
        assertEquals(160f, oriented.widthPx, 1.5f)
        assertEquals(22f, oriented.heightPx, 1.5f)

        // Tap inside the tilted band hits; tap in empty top-right corner of the axis-aligned bbox misses!
        assertEquals(0, LiveTextGeometry.hitTestWord(oriented.center, listOf(tiltedWord), screenRect, paddingPx = 4f))
        assertNull(
            LiveTextGeometry.hitTestWord(
                Offset(screenRect.left + 740f * 0.5f, screenRect.top + 365f * 0.5f),
                listOf(tiltedWord),
                screenRect,
                paddingPx = 4f
            )
        )

        // Oriented selection handles follow the tilted corners cleanly
        val handles = LiveTextGeometry.computeOrientedHandles(oriented, oriented, padXPx = 3f, padYPx = 2f, handleOffsetPx = 14f)
        assertTrue(handles.endCaretBottom.y > handles.startCaretBottom.y) // sloped downward to the right at +30°

        // 3. Color sampling preserves legible colored ink and boosts low-contrast glare to WCAG-readable contrast
        val whitePaper = LiveTextStyleAnalyzer.argb(248, 245, 238)
        val crimsonSale = LiveTextStyleAnalyzer.argb(185, 24, 28)
        val borderSamples = IntArray(12) { whitePaper }
        val interiorSamples = IntArray(40) { idx -> if (idx < 16) crimsonSale else whitePaper }
        val sampled = LiveTextStyleAnalyzer.analyzeColorsFromSamples(borderSamples, 12, interiorSamples, 40)
        assertEquals(whitePaper, sampled.bgArgb)
        assertTrue("Expected contrast >= 5.0", LiveTextStyleAnalyzer.contrastRatio(sampled.fgArgb, sampled.bgArgb) >= 5.0f)
        // Red channel stays dominant for crimson ink on white
        assertTrue(((sampled.fgArgb ushr 16) and 0xFF) > ((sampled.fgArgb and 0xFF) + 60))

        val lowContrastGray = LiveTextStyleAnalyzer.argb(215, 215, 215)
        val rescuedFg = LiveTextStyleAnalyzer.ensureReadableForeground(lowContrastGray, whitePaper, minContrast = 5.2f)
        assertTrue(LiveTextStyleAnalyzer.contrastRatio(rescuedFg, whitePaper) >= 5.2f)

        // 4. Typography inference classifies codes/prices as MONO, warm-paper prose as SERIF, and headlines as bold
        val (_, monoFont) = LiveTextStyleAnalyzer.inferFontStyle("€14.95", 22f, 22f, 0.22f, whitePaper)
        assertEquals(LiveTextFontFamily.MONO, monoFont)
        val (_, serifFont) = LiveTextStyleAnalyzer.inferFontStyle(
            "The quiet garden waited beneath morning mist.",
            22f, 22f, 0.20f,
            LiveTextStyleAnalyzer.argb(244, 236, 216)
        )
        assertEquals(LiveTextFontFamily.SERIF, serifFont)
        val (headlineBold, _) = LiveTextStyleAnalyzer.inferFontStyle("SUMMER SALE", 42f, 22f, 0.28f, whitePaper)
        assertTrue(headlineBold)

        // 5. Line pill span builder merges normal words and splits wide 2-column receipt gutters + colored badges
        val receiptWords = listOf(
            LiveTextWord(0, 0, 0, 0, "Flat", 0.05f, 0.10f, 0.14f, 0.14f, bgColorArgb = whitePaper),
            LiveTextWord(1, 0, 0, 1, "White", 0.155f, 0.10f, 0.27f, 0.14f, bgColorArgb = whitePaper),
            LiveTextWord(2, 0, 0, 2, "€4.50", 0.80f, 0.10f, 0.92f, 0.14f, bgColorArgb = whitePaper)
        )
        val rect1000 = Rect(0f, 0f, 1000f, 1000f)
        val rBoxes = receiptWords.map { LiveTextGeometry.mapWordToOrientedBox(it, rect1000) }
        val spans = LiveTextGeometry.buildLinePillSpans(receiptWords, rBoxes)
        assertEquals(2, spans.size)
        assertEquals(0..1, spans[0].wordIndices)
        assertEquals(2..2, spans[1].wordIndices)

        // 6. Fitted text metrics clamp scale cleanly so wide text shrinks smoothly instead of squashing ugly
        val tightFit = LiveTextGeometry.computeFittedTextMetrics(
            targetWidthPx = 80f,
            targetHeightPx = 30f,
            measuredWidthAtRefSize = 300f,
            refTextSizePx = 48f,
            charCount = 12
        )
        assertTrue(tightFit.textScaleX >= 0.81f)
        assertTrue(tightFit.textSizePx < 30f * 0.84f)

        // 7. Smart email & phone entity detection (rejects ISO/numeric dates!)
        assertEquals("support@lumina.app", LiveTextGeometry.extractFirstEmail("Reach us at support@lumina.app."))
        assertEquals("+31 6 1234 5678", LiveTextGeometry.extractFirstPhone("Call +31 6 1234 5678 anytime"))
        assertNull(LiveTextGeometry.extractFirstPhone("Receipt date: 2026-12-06"))
    }

    @Test
    fun faceMaskSilhouetteAndContourValidation_stayInBoundsTaperJawAndRejectNeighborContours() {
        val imageRect = Rect(0f, 100f, 1000f, 1100f)
        val faceRect = Rect(300f, 300f, 500f, 560f) // 200x260 face

        // 1. Anatomical human silhouette covers full forehead cleanly above eyebrow-level box top and tapers toward chin
        val humanPts = FaceOverlayGeometry.generateAnatomicalFaceSilhouette(faceRect, isPet = false, sampleCount = 24)
        assertEquals(24, humanPts.size)
        for (p in humanPts) {
            assertTrue("Point x=${p.x} out of horizontal bounds", p.x in faceRect.left..faceRect.right)
            assertTrue(
                "Point y=${p.y} out of forehead-extended vertical bounds",
                p.y in (faceRect.top - faceRect.height * 0.12f)..(faceRect.bottom + faceRect.height * 0.05f)
            )
        }
        assertTrue(
            "Fallback human silhouette crown (${humanPts[0].y}) must rise above eyebrow-level box top (${faceRect.top})",
            humanPts[0].y < faceRect.top
        )
        val midHalfSpan = kotlin.math.abs(humanPts[6].x - faceRect.center.x) // 90° cheek
        val lowerJawHalfSpan = kotlin.math.abs(humanPts[9].x - faceRect.center.x) // 135° lower jaw
        assertTrue(
            "Anatomical face mask must taper smoothly from cheekbones ($midHalfSpan) toward jawline ($lowerJawHalfSpan)",
            lowerJawHalfSpan < midHalfSpan
        )

        val petPts = FaceOverlayGeometry.generateAnatomicalFaceSilhouette(faceRect, isPet = true, sampleCount = 24)
        assertEquals(24, petPts.size)
        for (p in petPts) {
            assertTrue(p.x in faceRect.left..faceRect.right)
            assertTrue(p.y in faceRect.top..faceRect.bottom)
        }

        // 2. Normalized ML Kit contour mapping & neighbor-hijack guard
        val targetBox = PersonMemoryEngine.FaceBox(0.30f, 0.20f, 0.50f, 0.46f)
        val validContour = List(36) { i ->
            val a = (2.0 * Math.PI * i) / 36.0
            FaceClusteringEngine.Point2D(
                x = targetBox.centerX + (kotlin.math.sin(a) * targetBox.width * 0.46).toFloat(),
                y = targetBox.centerY - (kotlin.math.cos(a) * targetBox.height * 0.46).toFloat()
            )
        }
        assertTrue(FaceClusteringEngine.isValidFaceContourForBox(validContour, targetBox))

        val mapped = FaceOverlayGeometry.mapNormalizedContourToScreen(validContour, imageRect)
        assertEquals(36, mapped.size)
        assertEquals(400f, mapped.map { it.x }.average().toFloat(), 2f)
        assertEquals(430f, mapped.map { it.y }.average().toFloat(), 2f)

        // Neighbor's contour shifted to the right must be rejected so cheek-to-cheek photos never swap masks!
        val neighborContour = validContour.map { it.copy(x = it.x + 0.24f) }
        assertFalse(FaceClusteringEngine.isValidFaceContourForBox(neighborContour, targetBox))
        val overlappingNeighbor = validContour.map { it.copy(x = it.x + targetBox.width * 0.4f) }
        assertFalse(FaceClusteringEngine.isValidFaceContourForBox(overlappingNeighbor, targetBox))
        assertFalse(FaceClusteringEngine.isValidFaceContourForBox(validContour.take(6), targetBox))

        // 3. Full-forehead anatomical reconstruction lifts ML Kit's clipped brow-level top to hairline
        //    both upright and on tilted heads while keeping chin locked
        val rawPxFace = List(36) { i ->
            val a = (2.0 * Math.PI * i) / 36.0
            FaceClusteringEngine.Point2D(
                x = 500f + (kotlin.math.sin(a) * 90.0).toFloat(),
                y = 500f - (kotlin.math.cos(a) * 100.0).toFloat() // top = 400, chin = 600
            )
        }
        val leftBrow = listOf(FaceClusteringEngine.Point2D(465f, 415f), FaceClusteringEngine.Point2D(485f, 412f))
        val rightBrow = listOf(FaceClusteringEngine.Point2D(515f, 412f), FaceClusteringEngine.Point2D(535f, 415f))
        val refinedUpright = FaceClusteringEngine.refineFaceContourWithFullForehead(rawPxFace, leftBrow, rightBrow)
        assertEquals(36, refinedUpright.size)
        assertTrue(
            "Forehead crown (${refinedUpright[0].y}) must extend substantially higher than ML Kit brow-level top (${rawPxFace[0].y})",
            refinedUpright[0].y < rawPxFace[0].y - 35f
        )
        assertEquals("Chin point must stay anchored", rawPxFace[18].y, refinedUpright[18].y, 6f)

        // 4. Animal silhouette mask tracer follows non-convex cat/dog ears and fills interior holes!
        val w = 80
        val h = 80
        val animalMask = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dx = (x - 40f) / 22f
                val dy = (y - 46f) / 20f
                val inHead = dx * dx + dy * dy <= 1f
                // Pointy left & right ears sticking above the head
                val inLeftEar = y in 12..32 && x in (22 + (32 - y) / 4)..(32 - (32 - y) / 5)
                val inRightEar = y in 12..32 && x in (48 + (32 - y) / 5)..(58 - (32 - y) / 4)
                // Interior eye holes should be automatically sealed by hole filling
                val isEyeHole = (y in 40..44 && x in 32..36) || (y in 40..44 && x in 44..48)
                animalMask[y * w + x] = if ((inHead || inLeftEar || inRightEar) && !isEyeHole) 0.95f else 0.05f
            }
        }
        val tracedAnimal = FaceClusteringEngine.traceMaskOuterContour(
            mask = animalMask,
            width = w,
            height = h,
            threshold = 0.48f,
            seedX = 40,
            seedY = 46,
            targetVertexCount = 56
        )
        assertEquals(56, tracedAnimal.size)
        val minY = tracedAnimal.minOf { it.y }
        val maxY = tracedAnimal.maxOf { it.y }
        assertTrue("Animal silhouette must trace up to ear tips (minY=$minY)", minY <= 18f)
        assertTrue("Animal silhouette must trace down to bottom of chin/body (maxY=$maxY)", maxY >= 62f)
        // Verify top-center dip between the two ears is preserved (non-convex animal outline!)
        val topCenterY = tracedAnimal.filter { it.x in 37f..43f && it.y < 40f }.minOfOrNull { it.y } ?: 0f
        assertTrue("Non-convex dip between ears ($topCenterY) must sit lower than ear tips ($minY)", topCenterY > minY + 5f)

        // 5. Offline fallback subject contour extractor segments a distinct colored animal against background
        fun pack(r: Int, g: Int, b: Int): Int = (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
        val px = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val dx = (x - 40f) / 18f
            val dy = (y - 42f) / 20f
            if (dx * dx + dy * dy <= 1f) pack(195, 130, 72) else pack(42, 128, 60) // brown dog on green grass
        }
        val fallbackAnimal = FaceClusteringEngine.extractFallbackSubjectContour(
            pixels = px, width = w, height = h,
            innerLeft = 18, innerTop = 18, innerRight = 62, innerBottom = 64,
            targetVertexCount = 48
        )
        assertEquals(48, fallbackAnimal.size)

        // 6. Close-up pet filling 90% of photo MUST NOT be hidden as a full-frame manual tag!
        val closeUpPet = com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem(
            faceId = "photo1_pet0",
            personId = "pet_1",
            displayName = "Luna",
            isNamed = true,
            isPet = true,
            entityKind = "DOG",
            cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.04f, 0.05f, 0.96f, 0.94f)
        )
        assertFalse("Close-up pet must NOT be hidden as a full-frame manual tag", closeUpPet.isFullFrameManualTag)
        val legacyManualTag = closeUpPet.copy(
            faceId = "photo1_manual_abc",
            isPet = false,
            normalizedBox = PersonMemoryEngine.FaceBox(0.05f, 0.05f, 0.95f, 0.95f)
        )
        assertTrue("Legacy manual whole-photo tag stays a bottom chip", legacyManualTag.isFullFrameManualTag)
    }

    @Test
    fun liftSubjectLongPress_combinesSecondHeldObjectAndProtectsActiveSelection() {
        // Holding an unselected 2nd person/object while cutout 1 is lifted combines them into 1 cutout
        assertEquals(
            SubjectLiftOverlayGeometry.LiftLongPressAction.COMBINE_INTO_ACTIVE,
            SubjectLiftOverlayGeometry.resolveLongPressAction(
                hasActiveCutout = true,
                canRefineActiveCutout = true,
                isRefineMode = false,
                isBusy = false,
                isTapOnAlreadySelectedPixel = false
            )
        )
        // Holding on an already-selected pixel of the lifted cutout does not wipe or re-lift it
        assertEquals(
            SubjectLiftOverlayGeometry.LiftLongPressAction.IGNORE,
            SubjectLiftOverlayGeometry.resolveLongPressAction(
                hasActiveCutout = true,
                canRefineActiveCutout = true,
                isRefineMode = false,
                isBusy = false,
                isTapOnAlreadySelectedPixel = true
            )
        )
        // Inside Refine mode, long-press behaves identically to tapping in Refine mode
        assertEquals(
            SubjectLiftOverlayGeometry.LiftLongPressAction.REFINE_IN_MODE,
            SubjectLiftOverlayGeometry.resolveLongPressAction(
                hasActiveCutout = true,
                canRefineActiveCutout = true,
                isRefineMode = true,
                isBusy = false,
                isTapOnAlreadySelectedPixel = false
            )
        )
        // When no full-frame refine mask is available, falls back to lifting a new subject
        assertEquals(
            SubjectLiftOverlayGeometry.LiftLongPressAction.LIFT_NEW_SUBJECT,
            SubjectLiftOverlayGeometry.resolveLongPressAction(
                hasActiveCutout = true,
                canRefineActiveCutout = false,
                isRefineMode = false,
                isBusy = false,
                isTapOnAlreadySelectedPixel = false
            )
        )
        // Busy / dismissing state ignores holds cleanly
        assertEquals(
            SubjectLiftOverlayGeometry.LiftLongPressAction.IGNORE,
            SubjectLiftOverlayGeometry.resolveLongPressAction(
                hasActiveCutout = true,
                canRefineActiveCutout = true,
                isRefineMode = false,
                isBusy = true,
                isTapOnAlreadySelectedPixel = false
            )
        )
    }

    @Test
    fun subjectLiftOverlayGeometry_backdropTapAndBrushPresets() {
        assertTrue(
            SubjectLiftOverlayGeometry.shouldDismissOnBackdropTap(
                hasEdits = false,
                isRefineActive = false
            )
        )
        assertFalse(
            SubjectLiftOverlayGeometry.shouldDismissOnBackdropTap(
                hasEdits = true,
                isRefineActive = false
            )
        )
        assertFalse(
            SubjectLiftOverlayGeometry.shouldDismissOnBackdropTap(
                hasEdits = false,
                isRefineActive = true
            )
        )
        val r0 = SubjectLiftOverlayGeometry.brushRadiusNormForSizeIndex(0)
        val r1 = SubjectLiftOverlayGeometry.brushRadiusNormForSizeIndex(1)
        val r2 = SubjectLiftOverlayGeometry.brushRadiusNormForSizeIndex(2)
        val r3 = SubjectLiftOverlayGeometry.brushRadiusNormForSizeIndex(3)
        assertTrue("Brush sizes must increase strictly: $r0 < $r1 < $r2 < $r3", r0 < r1 && r1 < r2 && r2 < r3)
    }

    @Test
    fun subjectLiftOverlayGeometry_translateRectAndBrushFraction() {
        val base = Rect(10f, 40f, 410f, 640f)
        val shifted = SubjectLiftOverlayGeometry.translateRectByOffset(base, Offset(12f, 88f))
        assertEquals(22f, shifted.left, 0.001f)
        assertEquals(128f, shifted.top, 0.001f)
        assertEquals(base.width, shifted.width, 0.001f)
        assertEquals(base.height, shifted.height, 0.001f)

        val fBelow = SubjectLiftOverlayGeometry.brushRadiusNormForFraction(-0.5f)
        val fMin = SubjectLiftOverlayGeometry.brushRadiusNormForFraction(0f)
        val fMid = SubjectLiftOverlayGeometry.brushRadiusNormForFraction(0.5f)
        val fMax = SubjectLiftOverlayGeometry.brushRadiusNormForFraction(1f)
        val fAbove = SubjectLiftOverlayGeometry.brushRadiusNormForFraction(1.5f)
        assertEquals(fMin, fBelow, 0.0001f)
        assertEquals(fMax, fAbove, 0.0001f)
        assertTrue("Continuous brush radius must increase monotonically", fMin < fMid && fMid < fMax)
        assertTrue("Brush radius must stay within normalized [0.01..0.09] range", fMin >= 0.01f && fMax <= 0.09f)
    }

    @Test
    fun backNavigationGuard_popsImmediatelyWithoutDoublePoppingOrQueueing() {
        val guard = BackNavigationGuard(sameEntryCooldownMs = 350L, minInterPopMs = 140L)

        // Cannot pop root route with no previous entry
        assertFalse(guard.tryPop(currentEntryId = "home", hasPrevious = false, nowUptimeMs = 1_000L))

        // First deliberate back pop on Viewer succeeds immediately (0 ms wait)
        assertTrue(
            guard.tryPop(
                currentEntryId = "viewer_1",
                hasPrevious = true,
                nowUptimeMs = 1_000L,
                expectedEntryId = "viewer_1"
            )
        )

        // Accidental rapid 2nd tap on Viewer's own back button while Folder is now current is rejected!
        assertFalse(
            guard.tryPop(
                currentEntryId = "folder_1",
                hasPrevious = true,
                nowUptimeMs = 1_200L,
                expectedEntryId = "viewer_1"
            )
        )

        // Accidental duplicate tap on the exact same entry within cooldown is rejected
        assertFalse(
            guard.tryPop(
                currentEntryId = "viewer_1",
                hasPrevious = true,
                nowUptimeMs = 1_180L,
                expectedEntryId = "viewer_1"
            )
        )

        // Accidental sub-140ms double-bounce on the parent screen right after pop is rejected
        assertFalse(
            guard.tryPop(
                currentEntryId = "folder_1",
                hasPrevious = true,
                nowUptimeMs = 1_080L,
                expectedEntryId = "folder_1"
            )
        )

        // Deliberate next back press after 140ms pops Folder immediately!
        assertTrue(
            guard.tryPop(
                currentEntryId = "folder_1",
                hasPrevious = true,
                nowUptimeMs = 1_160L,
                expectedEntryId = "folder_1"
            )
        )

        // External pop via system back gesture also sets only the brief 140ms bounce guard
        guard.recordExternalPop(poppedEntryId = "people_1", nowUptimeMs = 2_000L)
        assertFalse(guard.tryPop(currentEntryId = "home", hasPrevious = true, nowUptimeMs = 2_060L))
        assertTrue(guard.tryPop(currentEntryId = "home", hasPrevious = true, nowUptimeMs = 2_160L))
    }

    @Test
    fun systemEdgeBackGuard_blocksEdgeStripSwipesAndNeverBlocksInteriorSwipes() {
        val widthPx = 1080f
        val edgePx = 84f // 28dp @ 3x density

        assertTrue(isInSystemEdgeBackZone(touchX = 0f, viewportWidthPx = widthPx, edgeWidthPx = edgePx))
        assertTrue(isInSystemEdgeBackZone(touchX = 72f, viewportWidthPx = widthPx, edgeWidthPx = edgePx))
        assertTrue(isInSystemEdgeBackZone(touchX = 1010f, viewportWidthPx = widthPx, edgeWidthPx = edgePx))
        assertFalse(isInSystemEdgeBackZone(touchX = 150f, viewportWidthPx = widthPx, edgeWidthPx = edgePx))
        assertFalse(isInSystemEdgeBackZone(touchX = 540f, viewportWidthPx = widthPx, edgeWidthPx = edgePx))
        assertFalse(isInSystemEdgeBackZone(touchX = 960f, viewportWidthPx = widthPx, edgeWidthPx = edgePx))

        val state = EdgeBackTouchGuardState(releaseGraceMs = 120L)
        assertFalse(state.isBlockingHorizontal(nowUptimeMs = 100L))

        // Edge touch blocks scroll during drag + brief release grace so fling doesn't slip through
        state.onEdgeDown()
        assertTrue(state.isBlockingHorizontal(nowUptimeMs = 120L))
        state.onEdgeEnd(nowUptimeMs = 200L)
        assertTrue(state.isBlockingHorizontal(nowUptimeMs = 240L))
        assertFalse(state.isBlockingHorizontal(nowUptimeMs = 350L))

        // Touching the interior immediately clears the release grace window for zero-latency paging
        state.onEdgeDown()
        state.onEdgeEnd(nowUptimeMs = 500L)
        assertTrue(state.isBlockingHorizontal(nowUptimeMs = 520L))
        state.onInteriorDown()
        assertFalse(state.isBlockingHorizontal(nowUptimeMs = 525L))
    }

    @Test
    fun hyperOsDepthStackMath_scalesAndRoundsSmoothlyWithoutEndpointSnaps() {
        // Underlying page: uncovered = 1.0x & 0px corners, fully covered = 0.958x & max corners
        assertEquals(1f, HyperOsDepthStackMath.backgroundScale(0f), 0.0001f)
        assertEquals(HyperOsDepthStackMath.BACKGROUND_MIN_SCALE, HyperOsDepthStackMath.backgroundScale(1f), 0.0001f)
        assertEquals(0f, HyperOsDepthStackMath.backgroundCornerPx(0f, 54f), 0.0001f)
        assertEquals(54f, HyperOsDepthStackMath.backgroundCornerPx(1f, 54f), 0.0001f)

        // Monotonic recession from 0 -> 1
        var prevScale = 1.1f
        for (i in 0..10) {
            val s = HyperOsDepthStackMath.backgroundScale(i / 10f)
            assertTrue("Background scale must monotonically decrease (step $i)", s <= prevScale)
            prevScale = s
        }

        // Foreground leading corner bell: 0px at both start & settled end, smooth peak mid-flight
        assertEquals(0f, HyperOsDepthStackMath.foregroundCornerPx(0f, 72f), 0.001f)
        assertEquals(72f, HyperOsDepthStackMath.foregroundCornerPx(0.5f, 72f), 0.01f)
        assertEquals(0f, HyperOsDepthStackMath.foregroundCornerPx(1f, 72f), 0.001f)
    }

    @Test
    fun luminaControlMath_computesExactSlidingPillGeometryAndConfidenceTiers() {
        // 5-segment Editor mode dock (total 358dp, 4dp horizontal inset -> 350dp inner -> 70dp per slot)
        val (left0, width0) = LuminaControlMath.computeSlidingPillOffsetDp(
            totalWidthDp = 358f,
            horizontalInsetDp = 4f,
            segmentCount = 5,
            selectedIndex = 0
        )
        assertEquals(4f, left0, 0.001f)
        assertEquals(70f, width0, 0.001f)

        val (left2, width2) = LuminaControlMath.computeSlidingPillOffsetDp(
            totalWidthDp = 358f,
            horizontalInsetDp = 4f,
            segmentCount = 5,
            selectedIndex = 2
        )
        assertEquals(144f, left2, 0.001f)
        assertEquals(70f, width2, 0.001f)

        // Out-of-range selectedIndex clamps safely to first/last slot
        val (leftHigh, _) = LuminaControlMath.computeSlidingPillOffsetDp(358f, 4f, 5, 99)
        assertEquals(284f, leftHigh, 0.001f)
        val (leftNeg, _) = LuminaControlMath.computeSlidingPillOffsetDp(358f, 4f, 5, -3)
        assertEquals(4f, leftNeg, 0.001f)

        // Degenerate container widths / segment counts guard cleanly to (0, 0)
        assertEquals(0f to 0f, LuminaControlMath.computeSlidingPillOffsetDp(8f, 4f, 5, 0))
        assertEquals(0f to 0f, LuminaControlMath.computeSlidingPillOffsetDp(300f, 4f, 0, 0))

        // Match confidence tiers classify cleanly across boundaries and out-of-range floats
        assertEquals(LuminaControlMath.MatchConfidenceTier.HIGH, LuminaControlMath.classifyMatchConfidence(0.95f))
        assertEquals(LuminaControlMath.MatchConfidenceTier.HIGH, LuminaControlMath.classifyMatchConfidence(0.72f))
        assertEquals(LuminaControlMath.MatchConfidenceTier.HIGH, LuminaControlMath.classifyMatchConfidence(1.40f))
        assertEquals(LuminaControlMath.MatchConfidenceTier.MEDIUM, LuminaControlMath.classifyMatchConfidence(0.719f))
        assertEquals(LuminaControlMath.MatchConfidenceTier.MEDIUM, LuminaControlMath.classifyMatchConfidence(0.56f))
        assertEquals(LuminaControlMath.MatchConfidenceTier.LOW, LuminaControlMath.classifyMatchConfidence(0.559f))
        assertEquals(LuminaControlMath.MatchConfidenceTier.LOW, LuminaControlMath.classifyMatchConfidence(-0.20f))
    }

    @Test
    fun sidebarNavigationMath_drillsCleanlyWithoutNestedBoxesAndHandlesWrappersAndMixedFolders() {
        fun albumNode(
            id: String,
            name: String,
            mediaCount: Int,
            isLocal: Boolean = true,
            children: List<SidebarAlbumNode> = emptyList()
        ) = SidebarAlbumNode(
            gridItem = AlbumGridItem.AlbumEntry(
                folder = DriveFolder(
                    id = id,
                    parentId = null,
                    name = name,
                    subfolderCount = children.size,
                    mediaCount = mediaCount,
                    coverThumbnailLink = null,
                    coverItemId = null,
                    modifiedTimeEpochMs = 0L,
                    isLocal = isLocal
                ),
                sortOrder = 0
            ),
            children = children
        )

        fun collectionNode(
            id: String,
            name: String,
            children: List<SidebarAlbumNode>
        ) = SidebarAlbumNode(
            gridItem = AlbumGridItem.CollectionEntry(
                id = id,
                name = name,
                parentCollectionId = null,
                childCount = children.size,
                totalMediaCount = children.sumOf { SidebarNavigationMath.totalMediaCountOf(it) },
                previewCovers = emptyList(),
                hasDriveChild = false,
                sortOrder = 0
            ),
            children = children
        )

        val camera = albumNode("camera", "Camera", 120)
        val italy = albumNode("italy", "Italy", 45)
        val spain = albumNode("spain", "Spain", 30)
        val europe = collectionNode("europe", "Europe", listOf(italy, spain))
        val japan = albumNode("japan", "Japan", 60)
        val travel = collectionNode("travel", "Travel", listOf(europe, japan))

        // Pure single-child Drive wrapper chain: XT5 (0 direct) -> fotos xt5 (0 direct) -> [Day 1, Day 2]
        val day1 = albumNode("day1", "Day 1", 20, isLocal = false)
        val day2 = albumNode("day2", "Day 2", 15, isLocal = false)
        val fotosXt5 = albumNode("fotos_xt5", "fotos xt5", 35, isLocal = false, children = listOf(day1, day2))
        val xt5 = albumNode("xt5", "XT5", 35, isLocal = false, children = listOf(fotosXt5))

        // Mixed Drive parent folder with BOTH 12 direct photos AND 2 subfolders (50 + 30 = 80; total 92)
        val subA = albumNode("sub_a", "Sub A", 50, isLocal = false)
        val subB = albumNode("sub_b", "Sub B", 30, isLocal = false)
        val mixedDrive = albumNode("mixed", "Holiday", 92, isLocal = false, children = listOf(subA, subB))

        val tree = listOf(camera, travel, xt5, mixedDrive)

        // 1. Root & deeply nested active album path resolution
        assertEquals(emptyList<String>(), SidebarNavigationMath.findBrowsePathForAlbum(tree, "camera"))
        assertEquals(listOf("travel", "europe"), SidebarNavigationMath.findBrowsePathForAlbum(tree, "italy"))
        assertEquals(listOf("mixed"), SidebarNavigationMath.findBrowsePathForAlbum(tree, "mixed"))

        // 2. Resolving a 2-level nested folder shows ONLY siblings at that level (zero nested boxes)
        val europeLevel = SidebarNavigationMath.resolveLevel(tree, listOf("travel", "europe"), "italy")
        assertEquals("Europe", europeLevel.parentNode?.gridItem?.displayName)
        assertEquals(listOf("italy", "spain"), europeLevel.items.map { it.gridItem.itemId })
        assertNull(europeLevel.parentSelfAlbum)

        // 3. Stepping up from Europe lands in Travel, then stepping up from Travel lands in Root
        val upToTravel = SidebarNavigationMath.stepUpPath(tree, listOf("travel", "europe"))
        assertEquals(listOf("travel"), upToTravel)
        val upToRoot = SidebarNavigationMath.stepUpPath(tree, upToTravel)
        assertEquals(emptyList<String>(), upToRoot)

        // 4. Pure wrapper chain auto-unwraps on drill-in AND skips back cleanly on step-up!
        val drilledXt5 = SidebarNavigationMath.drillIntoPath(tree, emptyList(), "xt5")
        assertEquals(listOf("xt5", "fotos_xt5"), drilledXt5)
        assertEquals(emptyList<String>(), SidebarNavigationMath.stepUpPath(tree, drilledXt5))

        // 5. Mixed Drive folder exposes its 12 direct photos cleanly alongside subfolders; pure wrapper does not
        assertEquals(12, SidebarNavigationMath.directMediaCountOf(mixedDrive))
        assertEquals(0, SidebarNavigationMath.directMediaCountOf(fotosXt5))
        val mixedLevel = SidebarNavigationMath.resolveLevel(tree, listOf("mixed"), "sub_a")
        assertEquals("mixed", mixedLevel.parentSelfAlbum?.folder?.id)
        assertEquals(12, mixedLevel.parentSelfDirectCount)
        val xt5Level = SidebarNavigationMath.resolveLevel(tree, listOf("xt5", "fotos_xt5"), "day1")
        assertNull(xt5Level.parentSelfAlbum)

        // 6. Active ancestor detection works at root after stepping up out of Travel
        assertTrue(SidebarNavigationMath.nodeContainsAlbum(travel, "italy"))
        assertFalse(SidebarNavigationMath.nodeContainsAlbum(camera, "italy"))

        // 7. Stale IDs in browsePathIds degrade safely to valid prefix
        val staleResolved = SidebarNavigationMath.resolveLevel(tree, listOf("travel", "deleted_group"), "italy")
        assertEquals(listOf("travel"), staleResolved.pathNodes.map { it.gridItem.itemId })
    }

    @Test
    fun mapPinHitTest_respectsZOrderSelectedPriorityAndTouchSlopWithoutBlockingGestures() {
        fun dummyGeo(id: String, lat: Double, lon: Double) = GeoTaggedMediaItem(
            item = MediaItem(
                id = id,
                parentId = "p",
                name = "$id.jpg",
                mimeType = "image/jpeg",
                mediaType = MediaType.PHOTO,
                sizeBytes = 1000L,
                createdTimeEpochMs = 1L,
                monthYearLabel = "Dec 2026",
                fullDateLabel = "Dec 7, 2026",
                thumbnailLink = null,
                width = 1000,
                height = 1000,
                rotation = 0,
                durationMillis = null,
                exif = ExifMetadata(null, null, null, null, null, null, null, null),
                isLocal = true
            ),
            latitude = lat,
            longitude = lon
        )

        val clusterA = MapPhotoCluster("pin_a", 52.37, 4.89, listOf(dummyGeo("a1", 52.37, 4.89)))
        val clusterB = MapPhotoCluster("pin_b", 52.38, 4.90, listOf(dummyGeo("b1", 52.38, 4.90)))
        // Pin A centered horizontally at x=200, bottom anchor at y=400 (covers x=[146..254], y=[276..400])
        // Pin B overlaps Pin A on the right: anchor at x=230, y=400 (drawn after A -> front-most when unselected)
        val pins = listOf(
            MapPinHitTest.ProjectedPin(clusterA, anchorX = 200f, anchorY = 400f),
            MapPinHitTest.ProjectedPin(clusterB, anchorX = 230f, anchorY = 400f)
        )
        val pinW = 108f
        val pinH = 124f

        // Empty map miss returns null
        assertNull(MapPinHitTest.findTappedCluster(50f, 50f, pins, pinW, pinH, selectedClusterId = null, slopPx = 12f))

        // Touch slop just outside Pin A's left edge still resolves Pin A cleanly
        assertEquals(
            "pin_a",
            MapPinHitTest.findTappedCluster(138f, 340f, pins, pinW, pinH, selectedClusterId = null, slopPx = 12f)?.id
        )

        // In the overlap zone (x=215, y=340): front-most painted pin B wins when neither is selected
        assertEquals(
            "pin_b",
            MapPinHitTest.findTappedCluster(215f, 340f, pins, pinW, pinH, selectedClusterId = null, slopPx = 12f)?.id
        )

        // When Pin A is selected (zIndex = 10f), Pin A wins inside the overlap zone!
        assertEquals(
            "pin_a",
            MapPinHitTest.findTappedCluster(215f, 340f, pins, pinW, pinH, selectedClusterId = "pin_a", slopPx = 12f)?.id
        )
    }

    @Test
    fun luminaStaggerMathAndState_staggerInitialWaveOnceAndNeverLagOnScrollOrReturn() {
        // Delays stay crisp and strictly bounded by maxSteps
        assertEquals(0L, LuminaStaggerMath.computeDelayMs(-2, stepMs = 22L, maxSteps = 6))
        assertEquals(0L, LuminaStaggerMath.computeDelayMs(0, stepMs = 22L, maxSteps = 6))
        assertEquals(66L, LuminaStaggerMath.computeDelayMs(3, stepMs = 22L, maxSteps = 6))
        assertEquals(132L, LuminaStaggerMath.computeDelayMs(6, stepMs = 22L, maxSteps = 6))
        assertEquals(132L, LuminaStaggerMath.computeDelayMs(25, stepMs = 22L, maxSteps = 6))

        val state = LuminaStaggerState(windowMs = 500L)

        // Initial visible batch (t = 1000ms..1120ms) claims entrance cleanly
        assertTrue(state.claimEntrance(key = "item_0", index = 0, maxAnimatedIndex = 8, nowUptimeMs = 1_000L))
        assertTrue(state.claimEntrance(key = "item_1", index = 1, maxAnimatedIndex = 8, nowUptimeMs = 1_020L))
        assertTrue(state.claimEntrance(key = "item_5", index = 5, maxAnimatedIndex = 8, nowUptimeMs = 1_120L))

        // Re-claiming already-revealed keys (scroll recycle or return from detail morph) NEVER re-animates
        assertFalse(state.claimEntrance(key = "item_0", index = 0, maxAnimatedIndex = 8, nowUptimeMs = 1_150L))
        assertFalse(state.claimEntrance(key = "item_1", index = 1, maxAnimatedIndex = 8, nowUptimeMs = 2_500L))

        // Items beyond maxAnimatedIndex never animate
        assertFalse(state.claimEntrance(key = "item_9", index = 9, maxAnimatedIndex = 8, nowUptimeMs = 1_050L))

        // After the 500ms initial reveal window expires, newly scrolled-in items appear immediately at alpha=1
        assertFalse(state.claimEntrance(key = "item_6", index = 6, maxAnimatedIndex = 8, nowUptimeMs = 1_650L))
    }

    @Test
    fun faceOverlayGeometry_zoomTransformClampAndCenteredStripIndex() {
        val vw = 1080f
        val vh = 2400f
        val baseRect = androidx.compose.ui.geometry.Rect(0f, 896f, 1080f, 1504f)
        val zoomedRect = FaceOverlayGeometry.transformImageRectForZoom(
            baseImageRect = baseRect,
            viewportWidth = vw,
            viewportHeight = vh,
            scale = 2.6f,
            offsetX = -140f,
            offsetY = 90f
        )
        val ladyItem = com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem(
            faceId = "lady_14",
            personId = "p14",
            displayName = "Lady",
            isNamed = true,
            isPet = false,
            entityKind = com.luminagallery.drive.data.local.entity.PersonClusterEntity.KIND_HUMAN,
            cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.574f, 0.305f, 0.591f, 0.343f)
        )
        val ladyZoomedBox = FaceOverlayGeometry.mapNormalizedBoxToScreen(ladyItem.normalizedBox, zoomedRect)
        val recoveredNorm = FaceOverlayGeometry.mapScreenTapToNormalized(ladyZoomedBox.center, zoomedRect)
        assertNotNull(recoveredNorm)
        assertEquals(0.5825f, recoveredNorm!!.x, 0.002f)
        assertEquals(0.324f, recoveredNorm.y, 0.002f)
        assertEquals(
            "lady_14",
            FaceOverlayGeometry.hitTestFaceBox(
                tap = ladyZoomedBox.center,
                items = listOf(ladyItem),
                imageRect = zoomedRect,
                touchPaddingPx = 10f
            )?.faceId
        )

        val neutralClamp = FaceOverlayGeometry.clampZoomOffset(baseRect, vw, vh, scale = 1f, x = 200f, y = -200f)
        assertEquals(0f, neutralClamp.x, 0.01f)
        assertEquals(0f, neutralClamp.y, 0.01f)
        val zoomedClamp = FaceOverlayGeometry.clampZoomOffset(baseRect, vw, vh, scale = 2.5f, x = 5000f, y = -5000f)
        assertTrue(zoomedClamp.x in 809f..811f)
        assertEquals(0f, zoomedClamp.y, 0.01f) // 608 * 2.5 = 1520 < 2400

        // Centered strip index selection across first, middle, and last items
        assertEquals(
            0,
            FaceOverlayGeometry.findCenteredStripIndex(
                listOf(Triple(0, 450, 100), Triple(1, 560, 100), Triple(2, 670, 100)),
                viewportStart = 0,
                viewportEnd = 1000
            )
        )
        assertEquals(
            2,
            FaceOverlayGeometry.findCenteredStripIndex(
                listOf(Triple(0, 230, 100), Triple(1, 340, 100), Triple(2, 450, 100)),
                viewportStart = 0,
                viewportEnd = 1000
            )
        )
    }

    @Test
    fun luminaStaggerState_persistsRevealedFlagAcrossNavBackStackRestore() {
        val saver = LuminaStaggerState.saver(windowMs = 500L)
        val saveScope = androidx.compose.runtime.saveable.SaverScope { true }

        // Fresh state starts unrevealed; once the first item claims entrance, hasStartedReveal latches true
        val initial = LuminaStaggerState(windowMs = 500L)
        assertFalse(initial.hasStartedReveal)
        assertTrue(initial.claimEntrance(key = "p1", index = 0, maxAnimatedIndex = 11, nowUptimeMs = 1_000L))
        assertTrue(initial.claimEntrance(key = "p2", index = 1, maxAnimatedIndex = 11, nowUptimeMs = 1_020L))
        assertTrue(initial.hasStartedReveal)

        // Simulating NavHost back-stack save -> restore when returning from PersonDetailScreen:
        val savedOnce = with(saver) { saveScope.save(initial) }
        assertEquals(true, savedOnce)
        val restored = saver.restore(savedOnce!!)!!
        assertTrue(restored.hasStartedReveal)
        // Every visible card (even new keys at index 0..11) must stay rock-solid still on return
        assertFalse(restored.claimEntrance(key = "p1", index = 0, maxAnimatedIndex = 11, nowUptimeMs = 2_000L))
        assertFalse(restored.claimEntrance(key = "p2", index = 1, maxAnimatedIndex = 11, nowUptimeMs = 2_000L))
        assertFalse(restored.claimEntrance(key = "p9", index = 4, maxAnimatedIndex = 11, nowUptimeMs = 2_000L))

        // Repeated open -> back cycles keep saving & restoring as revealed
        val savedTwice = with(saver) { saveScope.save(restored) }
        assertEquals(true, savedTwice)
        val restoredTwice = saver.restore(savedTwice!!)!!
        assertFalse(restoredTwice.claimEntrance(key = "p3", index = 2, maxAnimatedIndex = 11, nowUptimeMs = 3_000L))

        // An empty screen that never revealed any items before save still animates cleanly once items arrive
        val emptyState = LuminaStaggerState(windowMs = 500L)
        val savedEmpty = with(saver) { saveScope.save(emptyState) }
        assertEquals(false, savedEmpty)
        val restoredEmpty = saver.restore(savedEmpty!!)!!
        assertTrue(restoredEmpty.claimEntrance(key = "p1", index = 0, maxAnimatedIndex = 11, nowUptimeMs = 4_000L))
    }

    @Test
    fun mapGlobeMath_projectsFrontAndBackHemispheresRotatesBearingAndHandlesEdgeSwipeZoom() {
        // 1. Flat <-> 3D Globe blend curve and interactive threshold
        assertEquals(0f, MapGlobeMath.globeBlend(5.0), 1e-4f)
        assertEquals(0f, MapGlobeMath.globeBlend(MapGlobeMath.GLOBE_ENTER_ZOOM), 1e-4f)
        assertTrue(MapGlobeMath.globeBlend(3.0) in 0.45f..0.55f)
        assertEquals(1f, MapGlobeMath.globeBlend(MapGlobeMath.GLOBE_FULL_ZOOM), 1e-4f)
        assertEquals(1f, MapGlobeMath.globeBlend(0.0), 1e-4f)
        assertFalse(MapGlobeMath.isGlobeInteractive(3.5))
        assertTrue(MapGlobeMath.isGlobeInteractive(3.0))
        assertTrue(MapGlobeMath.crossedGlobeBoundary(3.4, 3.0))
        assertFalse(MapGlobeMath.crossedGlobeBoundary(5.0, 4.0))

        // 2. Sphere radius fits both fullscreen (1080x2000) and compact Photo Details mini-map (1000x588) at zoom 0
        val fullR0 = MapGlobeMath.computeGlobeRadiusPx(0.0, 1080f, 2000f, density = 3f)
        val miniR0 = MapGlobeMath.computeGlobeRadiusPx(0.0, 1000f, 588f, density = 3f)
        assertTrue("Fullscreen zoom-0 planet must fit with outer space margin", fullR0 in 400f..480f)
        assertTrue("Mini-map zoom-0 planet must fit inside 196dp height with outer halo", miniR0 in 210f..260f)
        val fullR3 = MapGlobeMath.computeGlobeRadiusPx(3.15, 1080f, 2000f, density = 3f)
        assertTrue("Zooming in must smoothly grow globe radius toward Mercator handoff", fullR3 > fullR0 * 2.0f)

        // 3. Exact orthographic 3D projection: center -> screen center, north -> up, east -> right, antipode -> culled
        val cx = 500f
        val cy = 500f
        val r = 300f
        val centerPt = MapGlobeMath.projectLatLonToGlobe(52.37, 4.89, 52.37, 4.89, 0.0, cx, cy, r)
        assertEquals(cx, centerPt.screenX, 0.05f)
        assertEquals(cy, centerPt.screenY, 0.05f)
        assertEquals(1f, centerPt.zDepth, 1e-4f)
        assertTrue(centerPt.isVisible)

        val northPt = MapGlobeMath.projectLatLonToGlobe(62.37, 4.89, 52.37, 4.89, 0.0, cx, cy, r)
        assertTrue("Point north of center must project above centerY", northPt.screenY < cy - 20f && northPt.isVisible)
        val eastPt = MapGlobeMath.projectLatLonToGlobe(52.37, 24.89, 52.37, 4.89, 0.0, cx, cy, r)
        assertTrue("Point east of center must project right of centerX", eastPt.screenX > cx + 20f && eastPt.isVisible)

        // Antipode on back hemisphere must be hidden
        val backPt = MapGlobeMath.projectLatLonToGlobe(-52.37, -175.11, 52.37, 4.89, 0.0, cx, cy, r)
        assertFalse("Antipode on far side of planet must be hidden", backPt.isVisible)
        assertTrue(backPt.zDepth < -0.9f)

        // Clockwise 90-deg bearing (camera facing East): North rotates left (-X), East rotates up (-Y)
        val northAt90 = MapGlobeMath.projectLatLonToGlobe(10.0, 0.0, 0.0, 0.0, 90.0, cx, cy, r)
        assertTrue("At +90 deg bearing, North must rotate left", northAt90.screenX < cx - 30f)
        assertEquals(cy, northAt90.screenY, 0.5f)
        val eastAt90 = MapGlobeMath.projectLatLonToGlobe(0.0, 10.0, 0.0, 0.0, 90.0, cx, cy, r)
        assertTrue("At +90 deg bearing, East must rotate up", eastAt90.screenY < cy - 30f)
        assertEquals(cx, eastAt90.screenX, 0.5f)

        // 4. 1-finger globe drag: dragging right moves center west, dragging down moves center north, wraps +-180
        val (latAfterRight, lonAfterRight) = MapGlobeMath.applyGlobeDrag(0.0, 0.0, 0.0, dragDxPx = 100f, dragDyPx = 0f, radiusPx = 300f)
        assertEquals(0.0, latAfterRight, 1e-3)
        assertTrue("Dragging finger right must spin globe right (center moves west)", lonAfterRight < -10.0)

        val (latAfterDown, _) = MapGlobeMath.applyGlobeDrag(0.0, 0.0, 0.0, dragDxPx = 0f, dragDyPx = 100f, radiusPx = 300f)
        assertTrue("Dragging finger down must pull northern hemisphere down (center moves north)", latAfterDown > 10.0)

        val (_, wrappedLon) = MapGlobeMath.applyGlobeDrag(0.0, 175.0, 0.0, dragDxPx = -120f, dragDyPx = 0f, radiusPx = 300f)
        assertTrue("Longitude must wrap seamlessly across antimeridian into [-180, 180]", wrappedLon in -180.0..180.0 && wrappedLon < -150.0)

        // 5. Snapchat-style vertical side-edge swipe-to-zoom: UP zooms IN, DOWN zooms OUT into 3D Globe, clamped cleanly
        val zoomedIn = MapGlobeMath.applyEdgeSwipeZoom(currentZoom = 6.0, dragDyPx = -100f, trackSpanPx = 300f)
        assertTrue("Swiping UP must zoom IN", zoomedIn > 9.0)
        val zoomedOut = MapGlobeMath.applyEdgeSwipeZoom(currentZoom = 6.0, dragDyPx = 150f, trackSpanPx = 300f)
        assertTrue("Swiping DOWN must zoom OUT into 3D Globe mode", zoomedOut < MapGlobeMath.GLOBE_INTERACTIVE_ZOOM)
        assertEquals(MapGlobeMath.MAX_ZOOM, MapGlobeMath.applyEdgeSwipeZoom(17.0, -500f, 300f), 1e-6)
        assertEquals(MapGlobeMath.MIN_ZOOM, MapGlobeMath.applyEdgeSwipeZoom(1.0, 500f, 300f), 1e-6)

        // 6. Latitude-aware Mercator handoff radius at 52.1°N (Netherlands) matches Web Mercator scale!
        val rNl = MapGlobeMath.computeGlobeRadiusPx(
            zoom = MapGlobeMath.GLOBE_INTERACTIVE_ZOOM,
            viewportWidthPx = 1080f,
            viewportHeightPx = 2000f,
            density = 3f,
            centerLatDeg = 52.1
        )
        val mercWorldPx = 512.0 * 3.0 * Math.pow(2.0, MapGlobeMath.GLOBE_INTERACTIVE_ZOOM)
        val expectedOneDegLonPx = mercWorldPx / 360.0
        val p0 = MapGlobeMath.projectLatLonToGlobe(52.1, 5.3, 52.1, 5.3, 0.0, 540f, 1000f, rNl)
        val pEast = MapGlobeMath.projectLatLonToGlobe(52.1, 6.3, 52.1, 5.3, 0.0, 540f, 1000f, rNl)
        val actualOneDegLonPx = (pEast.screenX - p0.screenX).toDouble()
        assertEquals(
            "1 deg East on 3D globe at 52.1°N handoff must match flat Web Mercator pixel width",
            expectedOneDegLonPx,
            actualOneDegLonPx,
            expectedOneDegLonPx * 0.02
        )

        // 7. AGSL RuntimeShader syntax guard: NEVER allow invalid SkSL `h` float literal suffixes (e.g. `1.0h`)
        assertFalse(
            "AGSL shader must not contain invalid SkSL 'h' float suffixes",
            Regex("""\b\d+\.\d+h\b""").containsMatchIn(EARTH_GLOBE_AGSL_SHADER)
        )
        assertTrue(
            "AGSL shader must bind live OpenFreeMap vector TextureView sampler",
            EARTH_GLOBE_AGSL_SHADER.contains("uniform shader liveMapTex;") &&
                EARTH_GLOBE_AGSL_SHADER.contains("uniform float capWorldPx;")
        )

        // 8. Hidden full-right-edge Snapchat vertical swipe-to-zoom state machine
        val tracker = HiddenRightEdgeZoomTracker()
        val vw = 1080f
        val vh = 2200f
        val edgeW = 114f
        val slop = 18f

        // Works across the ENTIRE right side (top, middle, AND bottom!)
        for (startY in listOf(40f, 1100f, 2140f)) {
            assertTrue("Right edge at y=$startY must arm tracker", tracker.onDown(vw - 20f, startY, vw, edgeW, 8.0))
            val out = tracker.onMove(vw - 18f, startY + 260f, vh, slop)
            assertTrue("Vertical swipe down along full right edge at y=$startY must lock & zoom out", out.consumed && out.justLocked && (out.nextZoom ?: 99.0) < 8.0)
            assertTrue("Releasing locked edge swipe must consume UP", tracker.onUp())
        }

        // Swiping DOWN continuously from zoom 6 -> 0 enters 3D Globe cleanly
        tracker.onDown(vw - 15f, 300f, vw, edgeW, 5.0)
        val step1 = tracker.onMove(vw - 15f, 550f, vh, slop)
        assertTrue(step1.consumed && step1.justLocked)
        val step2 = tracker.onMove(vw - 15f, 1250f, vh, slop)
        assertTrue("Continuous swipe down must zoom all the way into 3D Globe", (step2.nextZoom ?: 99.0) < MapGlobeMath.GLOBE_FULL_ZOOM)
        tracker.onUp()

        // Horizontal pan from the right edge must NOT be hijacked!
        assertTrue(tracker.onDown(vw - 15f, 900f, vw, edgeW, 8.0))
        val horiz = tracker.onMove(vw - 85f, 905f, vh, slop)
        assertFalse("Horizontal drag from right edge must pass through to map pan", horiz.consumed)
        assertFalse("Horizontal drag must disarm edge zoom", tracker.armed)
        assertFalse("Release after horizontal drag must not consume UP", tracker.onUp())

        // Single tap on the right edge (e.g. tapping a photo pin) must NOT be consumed!
        assertTrue(tracker.onDown(vw - 25f, 900f, vw, edgeW, 8.0))
        assertFalse("Tap release on right edge must pass through to pin hit-test", tracker.onUp())

        // Center-screen drag must never arm right-edge zoom
        assertFalse(tracker.onDown(540f, 900f, vw, edgeW, 8.0))
    }
}
