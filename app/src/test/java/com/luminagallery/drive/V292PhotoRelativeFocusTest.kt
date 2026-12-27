package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.SalientSoftGroupBlurRescueTier
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V292PhotoRelativeFocusTest {

    private fun vogelRokFocusContext(): FaceClusteringEngine.PhotoFocusContext =
        FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(3.6f, 2.9f, 3.7f, 3.7f),
            faceEdgeAcuities = listOf(17.8f, 15.5f, 18.7f, 25.8f),
            faceRelWidths = listOf(0.068f, 0.050f, 0.056f, 0.072f),
            faceDepths = listOf(0.66f, 0.63f, 0.56f, 0.79f),
            wholePhotoMedianSharpness = 5.2f,
            wholePhotoP75Sharpness = 8.1f
        )

    @Test
    fun `PhotoFocusContext distinguishes uniformly soft photos from sharp bokeh backgrounds`() {
        val softGroup = vogelRokFocusContext()
        assertTrue(softGroup.isUniformlySoftPhoto)
        assertEquals(1.0f, softGroup.relativeSharpness(3.7f), 1e-4f)
        assertTrue(softGroup.isInFocusRelativeToPhoto(3.7f, 25.8f))
        assertTrue(softGroup.isInFocusRelativeToPhoto(2.9f, 15.5f))

        // Sharp photo with bokeh background bystander (3.7 vs max 26.0)
        val sharpPhoto = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(26.0f, 21.5f, 3.7f),
            faceEdgeAcuities = listOf(58.0f, 49.0f, 25.8f),
            faceRelWidths = listOf(0.16f, 0.14f, 0.06f),
            faceDepths = listOf(0.85f, 0.80f, 0.22f),
            wholePhotoMedianSharpness = 18.5f,
            wholePhotoP75Sharpness = 24.0f
        )
        assertFalse(sharpPhoto.isUniformlySoftPhoto)
        assertFalse(sharpPhoto.isInFocusRelativeToPhoto(3.7f, 25.8f))

        // Soft photo where a background face is still much blurrier than the peer group (2.5 vs max 8.0)
        val softWithBokehBystander = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(8.0f, 7.5f, 2.5f),
            faceEdgeAcuities = listOf(22.0f, 20.5f, 10.0f),
            faceRelWidths = listOf(0.08f, 0.075f, 0.04f),
            faceDepths = listOf(0.75f, 0.72f, 0.25f),
            wholePhotoMedianSharpness = 7.2f,
            wholePhotoP75Sharpness = 9.0f
        )
        assertTrue(softWithBokehBystander.isUniformlySoftPhoto)
        assertFalse(softWithBokehBystander.isInFocusRelativeToPhoto(2.5f, 10.0f))

        // Solo soft vintage portrait vs solo bokeh bystander inside a sharp exhibit
        val soloSoft = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(4.0f),
            faceEdgeAcuities = listOf(18.0f),
            faceRelWidths = listOf(0.18f),
            wholePhotoMedianSharpness = 4.2f
        )
        assertTrue(soloSoft.isInFocusRelativeToPhoto(4.0f, 18.0f))

        val soloSharpExhibit = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(4.0f),
            faceEdgeAcuities = listOf(18.0f),
            faceRelWidths = listOf(0.08f),
            wholePhotoMedianSharpness = 22.0f
        )
        assertFalse(soloSharpExhibit.isInFocusRelativeToPhoto(4.0f, 18.0f))
    }

    @Test
    fun `Snapdragon Vogel Rok idx3 non-flat uncorroborated no-YOLO face rescues cleanly`() {
        val ctx = vogelRokFocusContext()
        for (corrob in listOf(false, true)) {
            for (printCue in listOf(false, true)) {
                val tier = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
                    confirmedHumanGroupScene = true,
                    confirmedFace = true,
                    isConfirmedForegroundSubject = true,
                    faceIsOnFlatSurface = false,
                    hasPrintCue = printCue,
                    hasExplicitPosterOrPrintSceneCue = printCue,
                    deferredDepictedVeto = false,
                    hasToyCue = false,
                    isHairOnlyCrop = false,
                    yoloPersonScore = 0.00f,
                    matchedPersonHeight = 0.00f,
                    aiSubjectSaliency = 1.00f,
                    juryRealHumanProb = 0.93f,
                    juryTopNonHumanProb = 0.02f,
                    landmarkCompletenessCount = 4,
                    scrfdConfidence = 0.84f,
                    absEulerY = 62f,
                    minSidePx = 178f,
                    sharpnessScore = 3.7f,
                    contrastScore = 32.0f,
                    edgeAcuityScore = 25.8f,
                    minAxisEdgeAcuity = 14.6f,
                    maxAxisEdgeAcuity = 21.8f,
                    dualDetectorCorroborated = corrob,
                    siglipPrintedScene = false,
                    maxExplicitPosterLabelScore = if (printCue) 0.63f else 0f,
                    photoFocusContext = ctx,
                    faceRelWidth = 0.072f,
                    aiDepthScore = 0.79f
                )
                assertEquals(
                    "Expected PHOTO_RELATIVE_IN_FOCUS_GROUP for corrob=$corrob printCue=$printCue",
                    SalientSoftGroupBlurRescueTier.PHOTO_RELATIVE_IN_FOCUS_GROUP,
                    tier
                )
            }
        }
    }

    @Test
    fun `isStrongClearFaceCorroborated supports soft-photo in-focus face while blocking crowd and pareidolia`() {
        // Passes with isInFocusRelativeToSoftPhoto=true even when dualDetectorCorroborated=false
        assertTrue(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.82f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.64f,
                dominantOccProb = 0.20f,
                tightRealHumanScore = 0.088f,
                dualDetectorCorroborated = false,
                isInFocusRelativeToSoftPhoto = true,
                aiSubjectSaliency = 1.0f
            )
        )
        // Dark Disney crowd (clear=0.59, domOcc=0.25) remains strictly blocked
        assertFalse(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.81f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.92f,
                topNonHumanProb = 0.03f,
                clearFaceOccProb = 0.59f,
                dominantOccProb = 0.25f,
                tightRealHumanScore = 0.109f,
                dualDetectorCorroborated = true,
                isInFocusRelativeToSoftPhoto = true,
                aiSubjectSaliency = 0.95f
            )
        )
        // Low-SCRFD pareidolia remains strictly blocked
        assertFalse(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.61f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.88f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.80f,
                dominantOccProb = 0.10f,
                tightRealHumanScore = 0.11f,
                dualDetectorCorroborated = false,
                isInFocusRelativeToSoftPhoto = true,
                aiSubjectSaliency = 0.95f
            )
        )
    }

    @Test
    fun `shouldShowUnlinkedBackgroundFace keeps photo-relative in-focus soft group faces up to 62deg`() {
        assertTrue(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.90f,
                aiDepthScore = 0.79f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 62f,
                rawFeatureNorm = 21.4f,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.93f,
                roleProb = 0.89f,
                isPhotoRelativeInFocus = true
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.90f,
                aiDepthScore = 0.79f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 62f,
                rawFeatureNorm = 21.4f,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.93f,
                roleProb = 0.89f,
                isPhotoRelativeInFocus = true
            )
        )
        // Background passerby, low saliency, and low norm remain hidden
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.90f,
                aiDepthScore = 0.79f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 62f,
                rawFeatureNorm = 21.4f,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.93f,
                roleProb = 0.89f,
                isPhotoRelativeInFocus = true
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.30f,
                aiDepthScore = 0.79f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 62f,
                rawFeatureNorm = 21.4f,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.93f,
                roleProb = 0.89f,
                isPhotoRelativeInFocus = true
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.90f,
                aiDepthScore = 0.79f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 62f,
                rawFeatureNorm = 14.0f,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.93f,
                roleProb = 0.89f,
                isPhotoRelativeInFocus = true
            )
        )
    }

    @Test
    fun `hard negative guards block posters, bokeh bystanders, crowd spectators, and motion smear`() {
        val softCtx = vogelRokFocusContext()
        val sharpCtx = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(25.0f, 3.7f),
            faceEdgeAcuities = listOf(55.0f, 25.8f),
            faceRelWidths = listOf(0.14f, 0.06f),
            faceDepths = listOf(0.85f, 0.25f),
            wholePhotoMedianSharpness = 18.0f
        )

        fun eval(
            ctx: FaceClusteringEngine.PhotoFocusContext = softCtx,
            siglipPrintedScene: Boolean = false,
            maxExplicitPosterLabelScore: Float = 0f,
            deferredDepictedVeto: Boolean = false,
            aiSubjectSaliency: Float = 1.0f,
            aiDepthScore: Float = 0.79f,
            minSidePx: Float = 178f,
            relW: Float = 0.072f,
            minAxisEdge: Float = 14.6f,
            maxAxisEdge: Float = 21.8f,
            faceIsOnFlatSurface: Boolean = false
        ) = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = faceIsOnFlatSurface,
            hasPrintCue = maxExplicitPosterLabelScore > 0f,
            hasExplicitPosterOrPrintSceneCue = maxExplicitPosterLabelScore >= 0.50f,
            deferredDepictedVeto = deferredDepictedVeto,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.00f,
            matchedPersonHeight = 0.00f,
            aiSubjectSaliency = aiSubjectSaliency,
            juryRealHumanProb = 0.93f,
            juryTopNonHumanProb = 0.02f,
            landmarkCompletenessCount = 4,
            scrfdConfidence = 0.84f,
            absEulerY = 50f,
            minSidePx = minSidePx,
            sharpnessScore = 3.7f,
            contrastScore = 32.0f,
            edgeAcuityScore = 25.8f,
            minAxisEdgeAcuity = minAxisEdge,
            maxAxisEdgeAcuity = maxAxisEdge,
            dualDetectorCorroborated = false,
            siglipPrintedScene = siglipPrintedScene,
            maxExplicitPosterLabelScore = maxExplicitPosterLabelScore,
            photoFocusContext = ctx,
            faceRelWidth = relW,
            aiDepthScore = aiDepthScore
        )

        assertEquals(SalientSoftGroupBlurRescueTier.NONE, eval(siglipPrintedScene = true))
        assertEquals(SalientSoftGroupBlurRescueTier.NONE, eval(maxExplicitPosterLabelScore = 0.85f))
        assertEquals(SalientSoftGroupBlurRescueTier.NONE, eval(deferredDepictedVeto = true))
        assertEquals(SalientSoftGroupBlurRescueTier.NONE, eval(ctx = sharpCtx))
        assertEquals(
            SalientSoftGroupBlurRescueTier.NONE,
            eval(aiSubjectSaliency = 0.30f, aiDepthScore = 0.20f, minSidePx = 44f, relW = 0.03f)
        )
        assertEquals(
            SalientSoftGroupBlurRescueTier.NONE,
            eval(minAxisEdge = 4.0f, maxAxisEdge = 24.0f)
        )
    }
}
