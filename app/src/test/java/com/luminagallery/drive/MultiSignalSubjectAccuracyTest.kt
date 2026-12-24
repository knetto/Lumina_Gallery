package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.BodyPoseOrientationScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.BurstFrameSnapshot
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.SemanticGroupRoleAction
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MultiSignalSubjectAccuracyTest {

    private fun box(cx: Float, cy: Float, w: Float = 0.06f, h: Float = 0.07f) =
        PersonMemoryEngine.FaceBox(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f)

    @Test
    fun groupGazeContrast_flagsOutsiderInPosedGroupButNotCandidGroup() {
        val posedGroup = listOf(
            FaceSalienceInput(0, box(0.25f, 0.50f), aiSubjectSaliency = 0.8f, cameraEyeContactScore = 0.85f),
            FaceSalienceInput(1, box(0.40f, 0.50f), aiSubjectSaliency = 0.8f, cameraEyeContactScore = 0.88f),
            FaceSalienceInput(2, box(0.55f, 0.50f), aiSubjectSaliency = 0.8f, cameraEyeContactScore = 0.82f),
            FaceSalienceInput(3, box(0.75f, 0.50f), aiSubjectSaliency = 0.25f, cameraEyeContactScore = 0.08f)
        )
        val outsiderDelta = FaceClusteringEngine.computeSoftGroupGazeContrastSetContextDelta(
            posedGroup[3], posedGroup, allowNegative = true
        )
        assertTrue("Expected strong negative contrast delta for outsider, got $outsiderDelta", outsiderDelta <= -0.35f)
        assertEquals(
            0f,
            FaceClusteringEngine.computeSoftGroupGazeContrastSetContextDelta(posedGroup[3], posedGroup, allowNegative = false),
            1e-6f
        )

        // Candid group where nobody looks at the camera -> strictly zero penalty!
        val candidGroup = posedGroup.map { it.copy(cameraEyeContactScore = 0.12f) }
        assertEquals(
            0f,
            FaceClusteringEngine.computeSoftGroupGazeContrastSetContextDelta(candidGroup[3], candidGroup, allowNegative = true),
            1e-6f
        )

        // Positive contrast boost in role tie-breaker when a subject looks straight at the lens
        val rescueFace = posedGroup[0].copy(cameraEyeContactScore = 0.90f)
        val lowPeers = listOf(
            posedGroup[0].copy(cameraEyeContactScore = 0.30f),
            posedGroup[1].copy(cameraEyeContactScore = 0.25f),
            posedGroup[2].copy(cameraEyeContactScore = 0.28f)
        )
        assertTrue(FaceClusteringEngine.computeSoftGroupGazeContrastRoleMarginDelta(rescueFace, lowPeers) > 0f)
    }

    @Test
    fun sharedOffCameraAndMutualInFrameGazeConvergence_distinguishesBystandersFromCouples() {
        // Sagrada-style pair both looking viewer's RIGHT (negative MobileOne gaze yaw)
        val man = FaceSalienceInput(0, box(0.817f, 0.848f, 0.055f, 0.053f), cameraEyeContactScore = 0.217f, cameraGazeYawDeg = -14.9f)
        val woman = FaceSalienceInput(1, box(0.905f, 0.885f, 0.052f, 0.048f), cameraEyeContactScore = 0.171f, cameraGazeYawDeg = -16.2f)
        assertTrue(FaceGazeScorer.hasSharedOffCameraGazeConvergence(0, man.box, man.cameraEyeContactScore, man.cameraGazeYawDeg, listOf(man, woman)))

        // Couple looking inward toward each other: left looks RIGHT (-24°), right looks LEFT (+24°)
        val left = FaceSalienceInput(
            index = 10,
            box = box(0.38f, 0.50f, 0.09f, 0.11f),
            aiSubjectSaliency = 0.70f,
            aiDepthScore = 0.70f,
            signedEulerY = 0f,
            cameraEyeContactScore = 0.20f,
            cameraGazeYawDeg = -24f
        )
        val right = FaceSalienceInput(
            index = 11,
            box = box(0.60f, 0.50f, 0.09f, 0.11f),
            aiSubjectSaliency = 0.70f,
            aiDepthScore = 0.70f,
            signedEulerY = 0f,
            cameraEyeContactScore = 0.20f,
            cameraGazeYawDeg = 24f
        )
        assertFalse(FaceGazeScorer.hasSharedOffCameraGazeConvergence(10, left.box, left.cameraEyeContactScore, left.cameraGazeYawDeg, listOf(left, right)))
        assertEquals(setOf(10, 11), FaceClusteringEngine.computeFFormationCohesionIds(listOf(left, right)))
    }

    @Test
    fun burstMotionPass1_flagsEdgeTransientAndRewardsSteadySubjects() {
        val hash = 0x0F0F_0F0F_0F0F_0F0FL
        val hist = listOf(
            BurstFrameSnapshot(epochMs = 1_000L, albumId = "trip", dHash64 = hash, faceBoxes = listOf(box(0.50f, 0.50f)), absEulerY = listOf(4f)),
            BurstFrameSnapshot(epochMs = 2_000L, albumId = "trip", dHash64 = hash, faceBoxes = listOf(box(0.50f, 0.50f)), absEulerY = listOf(5f))
        )
        // Edge tourist appearing in ONLY 1 of 3 stationary shots -> transient (-1)
        val transient = FaceClusteringEngine.assessBurstFaceMotion(
            targetBox = box(0.90f, 0.85f, 0.055f, 0.06f),
            targetAbsEulerY = 12f,
            targetAlbumId = "trip",
            targetEpochMs = 3_000L,
            targetDHash64 = hash,
            history = hist
        )
        assertEquals(-1, transient.burstMotionState)
        assertTrue(FaceClusteringEngine.computeSoftBurstMotionSetContextDelta(-1, allowNegative = true) < -0.4f)
        assertTrue(FaceClusteringEngine.computeSoftBurstMotionSetContextDelta(1, allowNegative = true) > 0.2f)
        assertEquals(0f, FaceClusteringEngine.computeSoftBurstMotionSetContextDelta(0, allowNegative = true), 1e-6f)
    }

    @Test
    fun smileEyeSyncAndPersonMaskCoverage_areSoftAndNeverPenalizeNonSmilers() {
        assertTrue(FaceClusteringEngine.computeSoftSmileEyeContactSetContextBonus(0.92f, 0.90f) > 0.15f)
        assertTrue(FaceClusteringEngine.computeSoftSmileEyeContactRoleMarginBonus(0.92f, 0.90f) > 0.002f)
        // Non-smiling or looking away -> strictly zero (never penalized!)
        assertEquals(0f, FaceClusteringEngine.computeSoftSmileEyeContactSetContextBonus(0.05f, 0.90f), 1e-6f)
        assertEquals(0f, FaceClusteringEngine.computeSoftSmileEyeContactSetContextBonus(0.90f, 0.20f), 1e-6f)
        assertEquals(0f, FaceClusteringEngine.computeSoftSmileEyeContactSetContextBonus(-1f, 0.90f), 1e-6f)

        assertTrue(FaceClusteringEngine.computeSoftPersonMaskCoverageSetContextDelta(0.18f, allowNegative = true) < 0f)
        assertEquals(0f, FaceClusteringEngine.computeSoftPersonMaskCoverageSetContextDelta(0.18f, allowNegative = false), 1e-6f)
        assertTrue(FaceClusteringEngine.computeSoftPersonMaskCoverageSetContextDelta(0.85f, allowNegative = true) > 0f)
        assertEquals(0f, FaceClusteringEngine.computeSoftPersonMaskCoverageSetContextDelta(-1f, allowNegative = true), 1e-6f)
    }

    @Test
    fun opticalFocusRatio_softlyPenalizesOutOfFocusBystanderOnlyInSharpPhotos() {
        val sharpPhoto = listOf(
            FaceSalienceInput(0, box(0.45f, 0.50f), sharpnessScore = 50f),
            FaceSalienceInput(1, box(0.75f, 0.50f), sharpnessScore = 8f)
        )
        val delta = FaceClusteringEngine.computeSoftOpticalFocusSetContextDelta(sharpPhoto[1], sharpPhoto, allowNegative = true)
        assertTrue("Expected negative bokeh delta, got $delta", delta < -0.10f)
        assertEquals(0f, FaceClusteringEngine.computeSoftOpticalFocusSetContextDelta(sharpPhoto[0], sharpPhoto, allowNegative = true), 1e-6f)

        // Soft low-light photo (maxSharp < 25) -> strictly zero!
        val dimPhoto = listOf(
            FaceSalienceInput(0, box(0.45f, 0.50f), sharpnessScore = 18f),
            FaceSalienceInput(1, box(0.75f, 0.50f), sharpnessScore = 5f)
        )
        assertEquals(0f, FaceClusteringEngine.computeSoftOpticalFocusSetContextDelta(dimPhoto[1], dimPhoto, allowNegative = true), 1e-6f)
    }

    @Test
    fun knownCompanionPrior_onlyHelpsAndProtectsBottomCornerSpouse() {
        assertEquals(0f, FaceClusteringEngine.computeSoftKnownCompanionSetContextDelta(0f), 1e-6f)
        assertTrue(FaceClusteringEngine.computeSoftKnownCompanionSetContextDelta(1f) >= 0.30f)
        assertTrue(FaceClusteringEngine.computeSoftKnownCompanionRoleMarginDelta(1f) >= 0.004f)

        // Named spouse at bottom corner looking away still stays PRIMARY_SUBJECT!
        val spouse = FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.789f, 0.821f, 0.845f, 0.874f),
            sharpnessScore = 20f,
            ageBand = FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.20f,
            aiSubjectSaliency = 0.72f,
            scenePersonCount = 3,
            cameraEyeContactScore = 0.20f,
            knownCompanionPrior = 1.0f
        )
        val dec = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(spouse))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, dec[0]?.tier)

        // Same bottom-corner geometry for an unknown stranger (prior = 0f) -> BACKGROUND_PASSERBY
        val stranger = spouse.copy(knownCompanionPrior = 0f)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(stranger))[0]?.tier)
    }

    @Test
    fun bodyPoseOrientationScorer_handlesCropClampingAndShoulderSignConvention() {
        val face = box(0.50f, 0.30f, 0.10f, 0.12f)
        val spec = BodyPoseOrientationScorer.computeUpperBodyCrop(face, null, 1000, 1000)
        assertTrue(spec.x0 in 0..spec.x1 && spec.x1 <= 1000)
        assertTrue(spec.y0 in 0..spec.y1 && spec.y1 <= 1000)
        assertTrue(spec.side >= maxOf(spec.x1 - spec.x0, spec.y1 - spec.y0))

        // Open front-facing shoulders (anatomical LEFT shoulder 5 on viewer's RIGHT -> positive span)
        val openFront = BodyPoseOrientationScorer.scoreTorsoEngagement(
            leftShoulderX = 0.60f, leftShoulderY = 0.45f, leftConf = 0.70f,
            rightShoulderX = 0.40f, rightShoulderY = 0.45f, rightConf = 0.70f,
            faceBox = face
        )
        assertTrue("Expected open front score >0.90, got ${openFront.torsoEngagementScore}", openFront.torsoEngagementScore > 0.90f)

        // Sideways walking (narrow span)
        val sideways = BodyPoseOrientationScorer.scoreTorsoEngagement(
            leftShoulderX = 0.52f, leftShoulderY = 0.45f, leftConf = 0.60f,
            rightShoulderX = 0.48f, rightShoulderY = 0.45f, rightConf = 0.60f,
            faceBox = face
        )
        assertTrue("Expected sideways <0.60, got ${sideways.torsoEngagementScore}", sideways.torsoEngagementScore < 0.60f)

        // Back-turned looking over shoulder (negative span)
        val backTurned = BodyPoseOrientationScorer.scoreTorsoEngagement(
            leftShoulderX = 0.40f, leftShoulderY = 0.45f, leftConf = 0.60f,
            rightShoulderX = 0.60f, rightShoulderY = 0.45f, rightConf = 0.60f,
            faceBox = face
        )
        assertTrue("Expected back-turned <=0.25, got ${backTurned.torsoEngagementScore}", backTurned.torsoEngagementScore <= 0.25f)

        // Low-confidence missing shoulders -> 0.0
        val occluded = BodyPoseOrientationScorer.scoreTorsoEngagement(
            leftShoulderX = 0.60f, leftShoulderY = 0.45f, leftConf = 0.08f,
            rightShoulderX = 0.40f, rightShoulderY = 0.45f, rightConf = 0.08f,
            faceBox = face
        )
        assertEquals(0f, occluded.torsoEngagementScore, 1e-4f)

        // Soft delta monotonicity & neutral missing (-1f)
        assertEquals(0f, FaceClusteringEngine.computeSoftTorsoEngagementSetContextDelta(-1f, true), 1e-6f)
        assertTrue(FaceClusteringEngine.computeSoftTorsoEngagementSetContextDelta(0.10f, true) < 0f)
        assertTrue(FaceClusteringEngine.computeSoftTorsoEngagementSetContextDelta(0.95f, true) > 0f)
        assertEquals(
            SemanticGroupRoleAction.RESCUE_AS_PRIMARY,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = FaceSalienceInput(
                    index = 2, box = box(0.50f, 0.50f, 0.06f, 0.08f),
                    sharpnessScore = 18f, matchedPersonHeight = 0.34f, absEulerY = 8f,
                    aiSubjectSaliency = 0.28f, aiDepthScore = 0.50f, rawFeatureNorm = 24f, yoloPersonScore = 0.80f,
                    knownCompanionPrior = 1.0f, torsoEngagementScore = 0.95f
                ),
                decision = FaceSalienceDecision(FaceSalienceTier.BACKGROUND_PASSERBY, false, true, PhotoSceneType.STANDARD_OR_CROWD),
                maxPhotoRelWidth = 0.12f,
                roleMargin = 0.008f
            )
        )
    }

    @Test
    fun qwenPrompts_includeShoulderPoseGuidance() {
        assertTrue(QwenRoleReasonerCore.buildUserPrompt(4).contains("open shoulders"))
        assertTrue(QwenRoleReasonerCore.buildDenseCrowdUserPrompt(6).contains("walking past"))
    }
}
