package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.SemanticGroupRoleAction
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraGazeAndLandmarkBystanderTest {

    @Test
    fun decodeGazeAngleDeg_handlesBinsExtremesStabilityAndInvalidInput() {
        val peak0 = FloatArray(90) { -10f }.apply { this[45] = 20f }
        assertEquals(0f, FaceGazeScorer.decodeGazeAngleDeg(peak0), 0.05f)

        val peakMin = FloatArray(90) { -10f }.apply { this[0] = 20f }
        assertEquals(-180f, FaceGazeScorer.decodeGazeAngleDeg(peakMin), 0.05f)

        val peakMax = FloatArray(90) { -10f }.apply { this[89] = 20f }
        assertEquals(176f, FaceGazeScorer.decodeGazeAngleDeg(peakMax), 0.05f)

        val hugeLogits = FloatArray(90) { 1000f }.apply { this[45] = 1040f }
        assertEquals(0f, FaceGazeScorer.decodeGazeAngleDeg(hugeLogits), 0.05f)

        assertTrue(FaceGazeScorer.decodeGazeAngleDeg(FloatArray(0)).isNaN())
        val withNaN = FloatArray(90) { 0f }.apply { this[10] = Float.NaN }
        assertTrue(FaceGazeScorer.decodeGazeAngleDeg(withNaN).isNaN())
    }

    @Test
    fun computePaddedSquareCropBounds_applies120PercentSquareAndClampsToImage() {
        val center = PersonMemoryEngine.FaceBox(0.45f, 0.40f, 0.55f, 0.60f)
        val bounds = FaceGazeScorer.computePaddedSquareCropBounds(center, imgW = 1000, imgH = 1000)
        // max(100, 200) * 0.60 = 120 px half-size around (500, 500)
        assertEquals(380, bounds[0])
        assertEquals(380, bounds[1])
        assertEquals(620, bounds[2])
        assertEquals(620, bounds[3])

        val edge = PersonMemoryEngine.FaceBox(0.90f, 0.90f, 1.00f, 1.00f)
        val edgeBounds = FaceGazeScorer.computePaddedSquareCropBounds(edge, imgW = 1000, imgH = 1000)
        assertTrue(edgeBounds[0] >= 0)
        assertTrue(edgeBounds[1] >= 0)
        assertEquals(1000, edgeBounds[2])
        assertEquals(1000, edgeBounds[3])
    }

    @Test
    fun scoreCameraEyeContact_matchesMobileOneSignConventionAndSoftBlink() {
        val (centerScore, centerAng) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 0f,
            gazePitchDeg = 0f,
            centerX = 0.5f,
            centerY = 0.5f
        )
        assertEquals(1f, centerScore, 0.01f)
        assertEquals(0f, centerAng, 0.01f)

        // Sagrada Familia bottom-right man looking outward to viewer's right (yaw = -24.6°)
        val (sagradaScore, sagradaAng) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = -24.6f,
            gazePitchDeg = -8.9f,
            centerX = 0.818f,
            centerY = 0.846f
        )
        assertTrue("Expected low eye contact for outward gaze, got $sagradaScore", sagradaScore < 0.20f)
        assertTrue("Expected >35° off lens axis, got $sagradaAng", sagradaAng > 35f)

        // Same bottom-right position looking inward toward camera lens (positive yaw = viewer's LEFT)
        val (inwardScore, _) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 12f,
            gazePitchDeg = 8f,
            centerX = 0.818f,
            centerY = 0.846f
        )
        assertTrue("Expected high eye contact looking into lens, got $inwardScore", inwardScore > 0.90f)

        // Closed eyes softly attenuate without zeroing
        val (blinkScore, _) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 0f,
            gazePitchDeg = 0f,
            centerX = 0.5f,
            centerY = 0.5f,
            eyeOpenProb = 0.05f
        )
        assertTrue("Blink must attenuate softly (>0.60), got $blinkScore", blinkScore in 0.60f..0.90f)
    }

    @Test
    fun estimateHeadLensEyeContact_usesMlKitSignConventionAndFallback() {
        // Right side of frame: ML Kit negative yaw = looking viewer's LEFT (toward lens)
        val towardLens = FaceGazeScorer.estimateHeadLensEyeContact(
            signedEulerY = -14f,
            absEulerY = 14f,
            eulerX = 0f,
            centerX = 0.85f,
            centerY = 0.5f
        )
        val awayFromLens = FaceGazeScorer.estimateHeadLensEyeContact(
            signedEulerY = 18f,
            absEulerY = 18f,
            eulerX = 0f,
            centerX = 0.85f,
            centerY = 0.5f
        )
        assertTrue("Expected inward head yaw ($towardLens) > outward ($awayFromLens)", towardLens > awayFromLens)

        val fallback = FaceGazeScorer.estimateHeadLensEyeContact(
            signedEulerY = Float.NaN,
            absEulerY = 5f,
            eulerX = 0f,
            centerX = 0.5f,
            centerY = 0.5f
        )
        assertTrue("Expected neutral-high fallback for near-frontal head, got $fallback", fallback > 0.70f)
    }

    @Test
    fun sagradaFamilia_filtersBottomRightTouristsAndBlocksZoomedRescue() {
        val woman = FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.879f, 0.859f, 0.931f, 0.907f),
            sharpnessScore = 18f,
            ageBand = FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.155f,
            absEulerY = 6.5f,
            aiSubjectSaliency = 0.082f,
            maskForegroundFraction = 0.042f,
            relMaxDim = 0.050f,
            hasNoForegroundSubject = false,
            scenePersonCount = 4,
            aiDepthScore = 0.413f,
            rawFeatureNorm = 24f,
            yoloPersonScore = 0.902f,
            sceneForegroundDepth = 1.000f,
            maxScenePersonHeight = 0.200f,
            isLandmarkOrScenicNonPortraitScene = true,
            cameraEyeContactScore = 0.164f
        )
        val man = FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.790f, 0.820f, 0.846f, 0.872f),
            sharpnessScore = 20f,
            ageBand = FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.200f,
            absEulerY = 17.7f,
            aiSubjectSaliency = 0.083f,
            maskForegroundFraction = 0.042f,
            relMaxDim = 0.054f,
            hasNoForegroundSubject = false,
            scenePersonCount = 4,
            aiDepthScore = 0.356f,
            rawFeatureNorm = 25f,
            yoloPersonScore = 0.902f,
            sceneForegroundDepth = 1.000f,
            maxScenePersonHeight = 0.200f,
            isLandmarkOrScenicNonPortraitScene = true,
            cameraEyeContactScore = 0.116f
        )
        val faces = listOf(woman, man)
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions[0]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions[1]?.tier)
        assertEquals(PhotoSceneType.NON_FACE_MAIN_SUBJECT, decisions[1]?.sceneType)
        assertFalse(
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(man, decisions.getValue(1), maxPhotoRelWidth = 0.056f)
        )
        assertFalse(
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(woman, decisions.getValue(0), maxPhotoRelWidth = 0.056f)
        )
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(man, decisions.getValue(1), 0.056f, roleMargin = 0.0187f)
        )

        // Even if fgCov drops below 0.03f (disabling NON_FACE_MAIN_SUBJECT), the landmark/scenic
        // corner rule STILL filters both tourists and blocks 3.5× zoomed-in rescue!
        val noNonFaceMask = listOf(
            woman.copy(maskForegroundFraction = 0.02f, isLandmarkOrScenicNonPortraitScene = true),
            man.copy(maskForegroundFraction = 0.02f, isLandmarkOrScenicNonPortraitScene = true)
        )
        val scenicDec = FaceClusteringEngine.classifyFaceSalienceDetailed(noNonFaceMask)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, scenicDec[0]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, scenicDec[1]?.tier)
        assertFalse(
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(noNonFaceMask[1], scenicDec.getValue(1), 0.056f)
        )
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(noNonFaceMask[1], scenicDec.getValue(1), 0.056f, roleMargin = 0.0187f)
        )
    }

    @Test
    fun vogelRokCoaster_keepsAllFourRidersPrimaryDespiteOffCameraGaze() {
        val riders = listOf(
            FaceSalienceInput(
                index = 0,
                box = PersonMemoryEngine.FaceBox(0.51f, 0.31f, 0.59f, 0.42f),
                sharpnessScore = 16f,
                matchedPersonHeight = 0.36f,
                absEulerY = 14f,
                aiSubjectSaliency = 0.72f,
                maskForegroundFraction = 0.38f,
                scenePersonCount = 4,
                aiDepthScore = 0.62f,
                rawFeatureNorm = 23f,
                yoloPersonScore = 0.88f,
                cameraEyeContactScore = 0.25f
            ),
            FaceSalienceInput(
                index = 1,
                box = PersonMemoryEngine.FaceBox(0.66f, 0.38f, 0.75f, 0.49f),
                sharpnessScore = 17f,
                matchedPersonHeight = 0.38f,
                absEulerY = 26f,
                aiSubjectSaliency = 0.75f,
                maskForegroundFraction = 0.38f,
                scenePersonCount = 4,
                aiDepthScore = 0.68f,
                rawFeatureNorm = 24f,
                yoloPersonScore = 0.90f,
                cameraEyeContactScore = 0.05f
            ),
            FaceSalienceInput(
                index = 2,
                box = PersonMemoryEngine.FaceBox(0.32f, 0.36f, 0.41f, 0.47f),
                sharpnessScore = 15f,
                matchedPersonHeight = 0.34f,
                absEulerY = 24f,
                aiSubjectSaliency = 0.69f,
                maskForegroundFraction = 0.38f,
                scenePersonCount = 4,
                aiDepthScore = 0.66f,
                rawFeatureNorm = 22f,
                yoloPersonScore = 0.86f,
                cameraEyeContactScore = 0.14f
            ),
            FaceSalienceInput(
                index = 3,
                box = PersonMemoryEngine.FaceBox(0.45f, 0.45f, 0.54f, 0.57f),
                sharpnessScore = 15f,
                matchedPersonHeight = 0.35f,
                absEulerY = 38f,
                aiSubjectSaliency = 0.74f,
                maskForegroundFraction = 0.38f,
                scenePersonCount = 4,
                aiDepthScore = 0.74f,
                rawFeatureNorm = 22f,
                yoloPersonScore = 0.87f,
                cameraEyeContactScore = 0.01f
            )
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(riders)
        for (rider in riders) {
            val dec = decisions.getValue(rider.index)
            assertEquals("Rider ${rider.index} must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, dec.tier)
            assertFalse(
                "Rider ${rider.index} must not be vetoed by SetContext despite off-camera gaze",
                FaceClusteringEngine.evaluateSetContextBystanderVeto(
                    face = rider,
                    allFaces = riders,
                    decision = dec,
                    roleMargin = 0.0f,
                    incidentalMargin = -0.02f,
                    crowdMargin = -0.02f
                )
            )
        }
    }

    @Test
    fun softGazeSignals_areStrictlyMonotonicAndNeutralWhenMissing() {
        assertEquals(0f, FaceClusteringEngine.computeSoftGazeSetContextDelta(-1f), 1e-6f)
        assertEquals(0f, FaceClusteringEngine.computeSoftGazeRoleMarginDelta(-1f), 1e-6f)
        assertTrue(FaceClusteringEngine.computeSoftGazeSetContextDelta(0.05f) < 0f)
        assertTrue(FaceClusteringEngine.computeSoftGazeSetContextDelta(0.95f) > 0f)

        val peer = FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.35f, 0.25f, 0.55f, 0.50f),
            sharpnessScore = 25f,
            matchedPersonHeight = 0.55f,
            aiSubjectSaliency = 0.90f,
            aiDepthScore = 0.90f,
            yoloPersonScore = 0.92f
        )
        val targetBase = FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.10f, 0.55f, 0.16f, 0.62f),
            sharpnessScore = 15f,
            matchedPersonHeight = 0.28f,
            absEulerY = 12f,
            aiSubjectSaliency = 0.35f,
            aiDepthScore = 0.45f,
            yoloPersonScore = 0.72f
        )
        val baseLogit = FaceClusteringEngine.computeSetContextBystanderBaseLogit(
            targetBase,
            listOf(peer, targetBase),
            incidentalMargin = 0.005f,
            crowdMargin = 0.0f
        )
        // Pick roleMargin so neutral totalLogit == -0.90 (just above -1.046 threshold)
        val neutralRoleMargin = ((-0.90f - baseLogit) / (3.422456f * 10f))
        val primDec = FaceSalienceDecision(
            tier = FaceSalienceTier.PRIMARY_SUBJECT,
            isPosedGroupMember = false,
            isDistantBystander = false,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertFalse(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                targetBase.copy(cameraEyeContactScore = -1f),
                listOf(peer, targetBase),
                primDec,
                neutralRoleMargin,
                incidentalMargin = 0.005f,
                crowdMargin = 0.0f
            )
        )
        assertTrue(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                targetBase.copy(cameraEyeContactScore = 0.05f),
                listOf(peer, targetBase),
                primDec,
                neutralRoleMargin,
                incidentalMargin = 0.005f,
                crowdMargin = 0.0f
            )
        )
        assertFalse(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                targetBase.copy(cameraEyeContactScore = 0.95f),
                listOf(peer, targetBase),
                primDec,
                neutralRoleMargin,
                incidentalMargin = 0.005f,
                crowdMargin = 0.0f
            )
        )

        // High-saliency candid foreground subject looking away in a non-landmark photo must NOT
        // be demoted solely for off-camera gaze.
        val candidTarget = targetBase.copy(aiSubjectSaliency = 0.92f, cameraEyeContactScore = 0.02f)
        val candidBase = FaceClusteringEngine.computeSetContextBystanderBaseLogit(
            candidTarget,
            listOf(peer, candidTarget),
            incidentalMargin = -0.02f,
            crowdMargin = -0.01f
        )
        val candidRoleMargin = ((-0.90f - candidBase) / (3.422456f * 10f)).coerceAtLeast(0.002f)
        assertFalse(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                candidTarget,
                listOf(peer, candidTarget),
                primDec,
                candidRoleMargin,
                incidentalMargin = -0.02f,
                crowdMargin = -0.01f
            )
        )

        // Tie-breaker soft rescue monotonicity
        val rescueFace = FaceSalienceInput(
            index = 2,
            box = PersonMemoryEngine.FaceBox(0.45f, 0.42f, 0.51f, 0.50f),
            sharpnessScore = 18f,
            matchedPersonHeight = 0.34f,
            absEulerY = 10f,
            aiSubjectSaliency = 0.28f,
            aiDepthScore = 0.50f,
            rawFeatureNorm = 24f,
            yoloPersonScore = 0.80f
        )
        val passDec = FaceSalienceDecision(
            tier = FaceSalienceTier.BACKGROUND_PASSERBY,
            isPosedGroupMember = false,
            isDistantBystander = true,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertEquals(
            SemanticGroupRoleAction.RESCUE_AS_PRIMARY,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                rescueFace.copy(cameraEyeContactScore = 0.92f),
                passDec,
                maxPhotoRelWidth = 0.12f,
                roleMargin = 0.010f
            )
        )
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                rescueFace.copy(cameraEyeContactScore = 0.05f),
                passDec,
                maxPhotoRelWidth = 0.12f,
                roleMargin = 0.010f
            )
        )
    }

    @Test
    fun sagradaFamiliaOverlayFreeHighSaliency_filtersBothTouristsWithAndWithoutLandmarkCue() {
        val woman = FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.879f, 0.861f, 0.932f, 0.909f),
            sharpnessScore = 18f,
            ageBand = FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.155f,
            absEulerY = 2.5f,
            aiSubjectSaliency = 0.532f,
            maskForegroundFraction = 0.0675f,
            relMaxDim = 0.050f,
            hasNoForegroundSubject = false,
            scenePersonCount = 4,
            aiDepthScore = 0.386f,
            rawFeatureNorm = 24f,
            yoloPersonScore = 0.883f,
            sceneForegroundDepth = 0.999f,
            maxScenePersonHeight = 0.196f,
            isLandmarkOrScenicNonPortraitScene = true,
            cameraEyeContactScore = 0.171f
        )
        val man = FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.789f, 0.821f, 0.845f, 0.874f),
            sharpnessScore = 20f,
            ageBand = FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.196f,
            absEulerY = 12.9f,
            aiSubjectSaliency = 0.680f, // above legacy 0.65f ceiling!
            maskForegroundFraction = 0.0675f,
            relMaxDim = 0.054f,
            hasNoForegroundSubject = false,
            scenePersonCount = 4,
            aiDepthScore = 0.330f,
            rawFeatureNorm = 25f,
            yoloPersonScore = 0.902f,
            sceneForegroundDepth = 0.999f,
            maxScenePersonHeight = 0.196f,
            isLandmarkOrScenicNonPortraitScene = true,
            cameraEyeContactScore = 0.217f
        )

        // Case A: Scenic landmark cue + high U2-Net-P saliency (0.68) + off-camera gaze (0.217)
        val scenicDec = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(woman, man))
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, scenicDec[0]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, scenicDec[1]?.tier)
        assertTrue(scenicDec[1]?.isDistantBystander == true)
        assertFalse(FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(man, scenicDec.getValue(1), 0.056f))
        assertFalse(FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(woman, scenicDec.getValue(0), 0.056f))
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(man, scenicDec.getValue(1), 0.056f, roleMargin = 0.01884f)
        )

        // Case B: No SigLIP 2 landmark cue & no Depth (-1f) — bottomCornerOffCameraPhotobomber STILL catches both!
        val noModelFaces = listOf(
            woman.copy(isLandmarkOrScenicNonPortraitScene = false, aiDepthScore = -1f, scenePersonCount = 3),
            man.copy(isLandmarkOrScenicNonPortraitScene = false, aiDepthScore = -1f, scenePersonCount = 3)
        )
        val noModelDec = FaceClusteringEngine.classifyFaceSalienceDetailed(noModelFaces)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, noModelDec[0]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, noModelDec[1]?.tier)
        assertTrue(noModelDec[1]?.isDistantBystander == true)
        assertFalse(FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(noModelFaces[1], noModelDec.getValue(1), 0.056f))

        // Case C (positive protection): Same bottom-corner geometry & sal=0.72, but looking directly into the lens!
        val lookingAtCamera = man.copy(
            aiSubjectSaliency = 0.72f,
            isLandmarkOrScenicNonPortraitScene = false,
            cameraEyeContactScore = 0.85f
        )
        val lensDec = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(lookingAtCamera))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, lensDec[1]?.tier)
    }

    @Test
    fun rescanUnnamedClusterAdjustment_preventsBystanderSelfReattachment() {
        fun mkCluster(
            name: String = "",
            sampleCount: Int = 2,
            isFavorite: Boolean = false,
            memoryId: String? = null,
            entityKind: String = PersonClusterEntity.KIND_HUMAN
        ) = PersonClusterEntity(
            personId = "p1",
            name = name,
            isHidden = false,
            isFavorite = isFavorite,
            coverFaceId = "f1",
            coverPhotoId = "img1",
            coverCropPath = null,
            centroidBlob = ByteArray(0),
            sampleCount = sampleCount,
            updatedAtEpochMs = 1L,
            memoryId = memoryId,
            entityKind = entityKind
        )

        assertEquals(0, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(sampleCount = 1), 1))
        assertEquals(1, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(sampleCount = 2), 1))
        assertEquals(null, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(name = "Dad"), 1))
        assertEquals(null, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(isFavorite = true), 1))
        assertEquals(null, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(memoryId = "mem_1"), 1))
        assertEquals(null, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(entityKind = PersonClusterEntity.KIND_PET_CAT), 1))
        assertEquals(null, SmartRecognitionManager.adjustedUnnamedClusterSampleCountForRescan(mkCluster(sampleCount = 2), 0))
    }

    @Test
    fun qwenPrompts_includeSoftCameraLensAndCandidProtectionCues() {
        val base = QwenRoleReasonerCore.buildUserPrompt(4)
        val dense = QwenRoleReasonerCore.buildDenseCrowdUserPrompt(6)
        for (prompt in listOf(base, dense)) {
            assertTrue(prompt.contains("\"S\""))
            assertTrue(prompt.contains("\"B\""))
            assertTrue(prompt.contains("eye contact"))
            assertTrue(prompt.contains("candid"))
            assertTrue(prompt.contains("different camera"))
            assertTrue(prompt.contains("{\"scene\":\"...\",\"roles\":{\"1\":\"S\",\"2\":\"B\"}}"))
        }
    }
}
