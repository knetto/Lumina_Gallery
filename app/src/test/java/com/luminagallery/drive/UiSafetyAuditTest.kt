package com.luminagallery.drive

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Automated regression guardrails preventing viewer crashes, negative-padding spring overshoots,
 * and SurfaceView black-box glitches from ever re-entering the codebase.
 */
class UiSafetyAuditTest {

    private fun projectSrcRoot(): File {
        val candidates = listOf(
            File("src/main"),
            File("app/src/main")
        )
        return candidates.firstOrNull { it.exists() }
            ?: error("Could not locate app/src/main from ${File(".").absolutePath}")
    }

    @Test
    fun viewerFiles_containNoUnsafeNotNullAssertions() {
        val mainDir = projectSrcRoot()
        val viewerDir = File(mainDir, "java/com/luminagallery/drive/ui/screens/viewer")
        assertTrue("viewer directory must exist", viewerDir.exists())

        val filesToCheck = listOf("ViewerScreen.kt", "VideoPlayerPage.kt", "ViewerViewModel.kt")
        for (fileName in filesToCheck) {
            val file = File(viewerDir, fileName)
            assertTrue("$fileName must exist", file.exists())
            val lines = file.readLines()
            val unsafeLines = lines.mapIndexedNotNull { idx, line ->
                val trimmed = line.trim()
                if (!trimmed.startsWith("//") && !trimmed.startsWith("*") && line.contains("!!")) {
                    "$fileName:${idx + 1}: $trimmed"
                } else {
                    null
                }
            }
            assertTrue(
                "Unsafe '!!' found in $fileName:\n${unsafeLines.joinToString("\n")}",
                unsafeLines.isEmpty()
            )
        }
    }

    @Test
    fun filmstripMargin_usesNonBouncySpringAndNonNegativeClamp() {
        val viewerFile = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/viewer/ViewerScreen.kt"
        )
        val text = viewerFile.readText()
        assertTrue(
            "Filmstrip sideMargin must clamp with coerceAtLeast(0.dp) to prevent negative-padding crash",
            text.contains("sideMargin.coerceAtLeast(0.dp)")
        )
        assertTrue(
            "Viewer bottomDockClearance must clamp with coerceAtLeast(0.dp)",
            text.contains("bottomDockClearance.coerceAtLeast(0.dp)")
        )
    }

    @Test
    fun videoPlayers_useTextureViewLayoutToPreventBlackBoxGlitches() {
        val mainDir = projectSrcRoot()
        val layoutFile = File(mainDir, "res/layout/view_exo_texture_player.xml")
        assertTrue("view_exo_texture_player.xml must exist", layoutFile.exists())
        assertTrue(
            "view_exo_texture_player.xml must configure texture_view",
            layoutFile.readText().contains("texture_view")
        )

        val videoPlayer = File(mainDir, "java/com/luminagallery/drive/ui/screens/viewer/VideoPlayerPage.kt").readText()
        assertFalse(
            "VideoPlayerPage must inflate TextureView PlayerView instead of raw SurfaceView PlayerView(ctx)",
            videoPlayer.contains("PlayerView(ctx)")
        )
    }

    @Test
    fun motionPhotoDetector_neverUsesUnboundedReadBytes() {
        val detector = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/data/repository/MotionPhotoDetector.kt"
        ).readText()
        assertFalse(
            "MotionPhotoDetector must stream with bounded buffers instead of stream.readBytes()",
            detector.contains("readBytes()")
        )
    }

    @Test
    fun navGraph_backQueueCanNeverSwallowBackPressesForever() {
        val navGraph = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        assertFalse(
            "BackHandler gated only on visibleEntries.size swallows back forever when a transition gets stuck",
            navGraph.contains("BackHandler(enabled = visibleEntries.size > 1)")
        )
        assertTrue(
            "Global back interceptor must bypass stuck transitions",
            navGraph.contains("!navTransitionStuck")
        )
        assertFalse(
            "fadeOut(targetAlpha = 0.99f) holds force full-page offscreen layers (janky morphs)",
            navGraph.contains("targetAlpha = 0.99f")
        )
    }

    @Test
    fun navGraph_hasNoDelayedAlbumPopFadeOut() {
        val navGraph = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        assertFalse(
            "Delayed fadeOut on popExitTransition causes floating black blocks during predictive back",
            navGraph.contains("delayMillis = 55")
        )
    }

    @Test
    fun navGraph_morphParentRoutesOverridePopEnterTransitionSoChildCloseNeverZoomsPage() {
        val navGraph = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        val folderBlock = navGraph.substringAfter("composable<FolderRoute>(").substringBefore(") { backStackEntry ->")
        val collectionBlock = navGraph.substringAfter("composable<CollectionRoute>(").substringBefore(") { backStackEntry ->")
        val personDetailBlock = navGraph.substringAfter("composable<PersonDetailRoute>(").substringBefore(") { backStackEntry ->")
        assertTrue(
            "FolderRoute must explicitly set popEnterTransition = null so closing Viewer doesn't re-run album enter morph",
            folderBlock.contains("popEnterTransition = null")
        )
        assertTrue(
            "CollectionRoute must explicitly set popEnterTransition = null so closing a child album doesn't re-run collection enter morph",
            collectionBlock.contains("popEnterTransition = null")
        )
        assertTrue(
            "PersonDetailRoute must explicitly set popEnterTransition = null so closing Viewer doesn't re-run person enter morph",
            personDetailBlock.contains("popEnterTransition = null")
        )
    }

    @Test
    fun navGraph_overridesPredictivePopTransitionsAndUsesPerEntryViewerState() {
        val navGraph = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        assertTrue(
            "NavHost must explicitly define predictivePopEnterTransition so Navigation 2.10+ never injects DefaultNavTransitions.fadeIn()",
            navGraph.contains("predictivePopEnterTransition =")
        )
        assertTrue(
            "NavHost must explicitly define predictivePopExitTransition so Navigation 2.10+ never injects DefaultNavTransitions.scaleOut(0.7f)",
            navGraph.contains("predictivePopExitTransition =")
        )
        assertTrue(
            "PersonDetailRoute must use circular HyperOsRectMorphFrame so closing a person's album shrinks back into their circular avatar",
            navGraph.contains("circularTarget = true")
        )
        assertFalse(
            "ViewerRoute must store active item per backStackEntry instead of a single global activeViewerItemId",
            navGraph.contains("var activeViewerItemId")
        )
    }

    @Test
    fun morphSourceCards_measureSettledScreenBoundsAndUseScopedHiding() {
        val trackedFiles = listOf(
            "java/com/luminagallery/drive/ui/components/MediaGridItem.kt",
            "java/com/luminagallery/drive/ui/components/FolderCard.kt",
            "java/com/luminagallery/drive/ui/components/CollectionCard.kt",
            "java/com/luminagallery/drive/ui/screens/people/PeopleScreen.kt"
        )
        for (relPath in trackedFiles) {
            val text = File(projectSrcRoot(), relPath).readText()
            assertTrue(
                "$relPath must use computeSettledScreenBounds so ancestor morph/slide transforms never corrupt tile rects",
                text.contains("computeSettledScreenBounds(")
            )
            assertTrue(
                "$relPath must use scoped originTracker.isSourceHidden(...) to avoid hiding items on other screens",
                text.contains("isSourceHidden(")
            )
        }
    }

    @Test
    fun galleryDatabase_definesExplicitMigrationAndNeverDropsUserData() {
        val dbText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/data/local/GalleryDatabase.kt"
        ).readText()
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_10_11",
            dbText.contains("MIGRATION_10_11")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_12_13",
            dbText.contains("MIGRATION_12_13")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_13_14",
            dbText.contains("MIGRATION_13_14")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_14_15",
            dbText.contains("MIGRATION_14_15")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_15_16",
            dbText.contains("MIGRATION_15_16")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_16_17",
            dbText.contains("MIGRATION_16_17")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_19_20",
            dbText.contains("MIGRATION_19_20")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_20_21",
            dbText.contains("MIGRATION_20_21")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_23_24",
            dbText.contains("MIGRATION_23_24")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_24_25",
            dbText.contains("MIGRATION_24_25")
        )
        assertTrue(
            "GalleryDatabase must define explicit MIGRATION_25_26",
            dbText.contains("MIGRATION_25_26")
        )
        assertFalse(
            "GalleryDatabase must never use fallbackToDestructiveMigration",
            dbText.contains("fallbackToDestructiveMigration")
        )
    }

    @Test
    fun settingsReset_neverDisablesPrivacyLockForHiddenAlbums() {
        val settingsVm = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/settings/SettingsViewModel.kt"
        ).readText()
        val resetBlock = settingsVm.substringAfter("fun resetSettingsToDefaults")
            .substringBefore("fun signOut")
        assertFalse(
            "Resetting settings must never turn off lockHiddenAlbums without authentication",
            resetBlock.contains("setLockHiddenAlbums")
        )
    }

    @Test
    fun viewerViewModel_respectsExcludedAlbumIdsFlow() {
        val viewerVm = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/viewer/ViewerViewModel.kt"
        ).readText()
        assertTrue(
            "ViewerViewModel must filter excluded/locked/hidden albums via excludedAlbumIdsFlow",
            viewerVm.contains("excludedAlbumIdsFlow")
        )
    }

    @Test
    fun dragHandlers_neverCheckPositionChangedAfterConsumingEvent() {
        val dragFiles = listOf(
            "java/com/luminagallery/drive/ui/components/DragSelectGridModifier.kt",
            "java/com/luminagallery/drive/ui/screens/people/PeopleScreen.kt"
        )
        for (relPath in dragFiles) {
            val text = File(projectSrcRoot(), relPath).readText()
            assertFalse(
                "$relPath must use positionChangedIgnoreConsumed() instead of positionChanged() after consuming events",
                text.contains(".positionChanged()")
            )
            assertTrue(
                "$relPath must read positionChangedIgnoreConsumed() so dragging moves smoothly",
                text.contains("positionChangedIgnoreConsumed()")
            )
        }
    }

    @Test
    fun pinchZoomGridContainer_neverCollapsesToZeroWidthInsideWeightedColumn() {
        val containerText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/components/PinchZoomGridContainer.kt"
        ).readText()
        assertFalse(
            "PinchZoomGridContainer must use fillMaxSize() on its content Box instead of matchParentSize(), which collapses width to 0px inside Column.weight(1f)",
            containerText.contains(".matchParentSize()")
        )
        assertTrue(
            "PinchZoomGridContainer must size its content Box with fillMaxSize()",
            containerText.contains(".fillMaxSize()")
        )

        val specialText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/special/SpecialScreens.kt"
        ).readText()
        val pinchBlock = specialText.substringAfter("PinchZoomGridContainer(").substringBefore(") {")
        assertTrue(
            "SpecialCollectionScreen's PinchZoomGridContainer must explicitly fillMaxWidth() inside Column",
            pinchBlock.contains(".fillMaxWidth()")
        )
    }

    @Test
    fun backNavigation_neverQueuesDelayedMultiPopsOrDragsPageUnderEdgeArrow() {
        val navGraph = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        assertFalse(
            "LuminaNavGraph must not queue pendingBackPops (causes unresponsive back followed by multi-pop bursts)",
            navGraph.contains("pendingBackPops")
        )
        val manifest = File(projectSrcRoot(), "AndroidManifest.xml").readText()
        assertFalse(
            "AndroidManifest must disable live predictive back page dragging while pulling the Android edge arrow",
            manifest.contains("android:enableOnBackInvokedCallback=\"true\"")
        )
    }

    @Test
    fun edgeSamDecoder_andDynamicOnnxSessions_neverAttachXnnpack() {
        val ortSupport = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/data/repository/ai/OnnxRuntimeSupport.kt"
        ).readText()
        val xnnGateBlock = ortSupport.substringAfter("internal fun shouldAttachXnnpack(")
            .substringBefore("internal fun shouldTryNnapi(")
        assertTrue(
            "OnnxRuntimeSupport.shouldAttachXnnpack must gate on hasStaticShape to prevent native SIGSEGV in XNNPACK Softmax/Resize",
            xnnGateBlock.contains("hasStaticShape")
        )

        val maskEngine = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/data/repository/ai/SubjectHighlightMaskEngine.kt"
        ).readText()
        val decBlock = maskEngine.substringAfter("val createdDec = dec ?: OnnxRuntimeSupport.createSessionWithFallback(")
            .substringBefore(").also { samDecoder = it }")
        assertTrue(
            "EdgeSAM decoder (opset-11 dynamic Softmax) must explicitly keep enableXnnpack = false",
            decBlock.contains("enableXnnpack = false")
        )
        assertFalse(
            "EdgeSAM decoder must never set enableXnnpack = true",
            decBlock.contains("enableXnnpack = true")
        )
    }

    @Test
    fun peopleBackReturn_neverReplaysStaggerOrFlashesEmptyMergeSuggestions() {
        val motionText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/components/OneUiMotion.kt"
        ).readText()
        val staggerFnBlock = motionText.substringAfter("fun rememberLuminaStaggerState(")
            .substringBefore("fun Modifier.luminaStaggeredReveal(")
        assertTrue(
            "rememberLuminaStaggerState must persist across NavHost back-stack disposal via rememberSaveable",
            staggerFnBlock.contains("rememberSaveable(")
        )

        val peopleVmText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/people/PeopleViewModel.kt"
        ).readText()
        val rawMergeBlock = peopleVmText.substringAfter("private val rawMergeSuggestionsFlow =")
            .substringBefore("private val mergeSuggestionsFlow =")
        assertFalse(
            "rawMergeSuggestionsFlow must not emit a fake empty Triple via onStart (wipes mergeQueueStateRef and bounces person circles on return)",
            rawMergeBlock.contains(".onStart")
        )
    }

    @Test
    fun peopleAndAuditOverlays_boundBitmapDecodeSizeAndGuardPagerIndexing() {
        val personDetailText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/people/PersonDetailScreen.kt"
        ).readText()
        val reviewPreviewBlock = personDetailText.substringAfter("internal fun ReviewPhotoFacePreviewBox(")
            .substringBefore("var intrinsicSize by remember")
        assertTrue(
            "ReviewPhotoFacePreviewBox must bound Coil decode via .size(1080) to prevent 12-200MP OOM inside AnimatedContent",
            reviewPreviewBlock.contains(".size(1080)")
        )
        assertTrue(
            "ReviewPhotoFacePreviewBox must observe BLOB-free FaceBoxRow via observeFaceBoxesForPhoto",
            reviewPreviewBlock.contains("observeFaceBoxesForPhoto(")
        )

        val faceOverlayBlock = personDetailText.substringAfter("private fun FaceHighlightedPhotoOverlay(")
            .substringBefore("var intrinsicSize by remember")
        assertTrue(
            "FaceHighlightedPhotoOverlay must guard !item.isVideo so raw video files are never passed to Coil",
            faceOverlayBlock.contains("!item.isVideo")
        )
        assertTrue(
            "FaceHighlightedPhotoOverlay must bound Coil decode via .size(decodeMaxPx)",
            faceOverlayBlock.contains(".size(decodeMaxPx)")
        )

        val facePortraitBlock = personDetailText.substringAfter("private fun FacePortraitGridTile(")
            .substringBefore("Box(")
        assertTrue(
            "FacePortraitGridTile must bound avatar crop decode via .size(256)",
            facePortraitBlock.contains(".size(256)")
        )

        val inspectorPagerBlock = personDetailText.substringAfter("private fun FaceBoxPhotoInspectorDialog(")
            .substringBefore("val scaleAnim = remember")
        assertTrue(
            "FaceBoxPhotoInspectorDialog HorizontalPager must use safe photos.getOrNull(page) indexing",
            inspectorPagerBlock.contains("photos.getOrNull(page)")
        )

        val peopleScreenText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/people/PeopleScreen.kt"
        ).readText()
        val boxAvatarBlock = peopleScreenText.substringAfter("private fun BoxFaceCropAvatar(")
            .substringBefore("val box = PersonMemoryEngine.FaceBox")
        assertTrue(
            "BoxFaceCropAvatar must bound Coil decode via .size(256)",
            boxAvatarBlock.contains(".size(256)")
        )

        val previewDialogBlock = peopleScreenText.substringAfter("internal fun PersonFullPhotoPreviewDialog(")
            .substringBefore("val pageScope = rememberCoroutineScope()")
        assertTrue(
            "PersonFullPhotoPreviewDialog must key HorizontalPager on activePerson.personId to prevent OOB when switching people",
            previewDialogBlock.contains("key(activePerson.personId)")
        )
        assertTrue(
            "PersonFullPhotoPreviewDialog must use safe photos.getOrNull(pageIdx) indexing",
            previewDialogBlock.contains("photos.getOrNull(pageIdx)")
        )

        val personAvatarText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/components/PersonAvatar.kt"
        ).readText()
        assertFalse(
            "PersonAvatar must never call blocking File.exists() on the Main thread during Compose composition",
            personAvatarText.contains(".exists()")
        )
        assertFalse(
            "PersonAvatar must never call blocking File.lastModified() on the Main thread during Compose composition",
            personAvatarText.contains(".lastModified()")
        )
    }

    @Test
    fun peopleAndAuditFlows_avoidMainThreadAnrsAndCursorWindowOom() {
        val peopleVmText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/screens/people/PeopleViewModel.kt"
        ).readText()
        assertTrue(
            "PeopleViewModel must pause background library scans while PeopleScreen is stopped via isPeopleScreenActiveFlow",
            peopleVmText.contains("isPeopleScreenActiveFlow")
        )
        val rankPhotosBlock = peopleVmText.substringAfter("suspend fun rankReassignCandidatesForSelectedPhotos(")
            .substringBefore("suspend fun rankReassignCandidatesForFace(")
        assertTrue(
            "rankReassignCandidatesForSelectedPhotos must execute off the Main thread via withContext(Dispatchers.Default)",
            rankPhotosBlock.contains("withContext(Dispatchers.Default)")
        )
        val rankFaceBlock = peopleVmText.substringAfter("suspend fun rankReassignCandidatesForFace(")
            .substringBefore("private fun rankReassignCandidatesForEmbeddings(")
        assertTrue(
            "rankReassignCandidatesForFace must execute off the Main thread via withContext(Dispatchers.Default)",
            rankFaceBlock.contains("withContext(Dispatchers.Default)")
        )

        val mgrText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt"
        ).readText()
        val uncertainSingleBlock = mgrText.substringAfter("suspend fun getUncertainFacesForPerson(")
            .substringBefore("suspend fun getPersonIdsWithUncertainFaces(")
        assertTrue(
            "getUncertainFacesForPerson must load BLOB-free UncertainAuditFaceRow via getUncertainAuditFacesForPersons",
            uncertainSingleBlock.contains("getUncertainAuditFacesForPersons(")
        )
        val uncertainBatchBlock = mgrText.substringAfter("suspend fun getPersonIdsWithUncertainFaces(")
            .substringBefore("suspend fun confirmUncertainFaceForPerson(")
        assertFalse(
            "getPersonIdsWithUncertainFaces must use face-count-budgeted batches instead of fixed eligible.chunked(24)",
            uncertainBatchBlock.contains("eligible.chunked(24)")
        )
        val teachNotFaceBlock = mgrText.substringAfter("suspend fun teachNotAFaceAndIgnoreSimilar(")
            .substringBefore("suspend fun removeIgnoredSignature(")
        assertFalse(
            "teachNotAFaceAndIgnoreSimilar must page background_face_memory instead of unpaged getAllBackgroundFaceMemories()",
            teachNotFaceBlock.contains("getAllBackgroundFaceMemories()")
        )

        val navGraphText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        val openPersonBlock = navGraphText.substringAfter("onOpenPerson = { personId ->")
            .substringBefore("lastViewedPersonId =")
        assertTrue(
            "LuminaNavGraph onOpenPerson must dispatch thumbnail prefetch asynchronously off Main thread",
            openPersonBlock.contains("Dispatchers.Default")
        )
    }

    @Test
    fun closingMorphFrames_bypassHitTestingAndNavCallbacksRequireActiveRoute() {
        val motionText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/components/OneUiMotion.kt"
        ).readText()
        assertTrue(
            "HyperOsRectMorphFrame must wire shouldBypassMorphContentHitTest so invisible closing screens never steal taps",
            motionText.contains("shouldBypassMorphContentHitTest(") &&
                motionText.contains("if (bypassContentHitTest)")
        )
        assertTrue(
            "HyperOsRectMorphFrame must block accidental taps during the invisible start of an open bloom",
            motionText.contains("shouldBlockInvisibleOpenMorphClicks(")
        )

        val navGraphText = File(
            projectSrcRoot(),
            "java/com/luminagallery/drive/ui/navigation/LuminaNavGraph.kt"
        ).readText()
        val collectionBlock = navGraphText.substringAfter("composable<CollectionRoute>(")
            .substringBefore("composable<FolderRoute>(")
        val folderBlock = navGraphText.substringAfter("composable<FolderRoute>(")
            .substringBefore("composable<SearchRoute>(")
        assertTrue(
            "CollectionRoute forward callbacks must guard against already-popped routes via runIfRouteActive",
            collectionBlock.contains("runIfRouteActive(backStackEntry.id)")
        )
        assertTrue(
            "FolderRoute forward callbacks must guard against already-popped routes via runIfRouteActive",
            folderBlock.contains("runIfRouteActive(backStackEntry.id)")
        )
    }
}
