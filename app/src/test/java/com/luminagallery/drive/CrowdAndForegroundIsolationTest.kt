package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.OutingEventGraphEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class CrowdAndForegroundIsolationTest {

    private fun arcVec(vararg weights: Pair<Int, Float>): FloatArray {
        val v = FloatArray(512)
        for ((idx, w) in weights) v[idx] = w
        var norm = 0f
        for (x in v) norm += x * x
        val inv = 1f / sqrt(norm.coerceAtLeast(1e-12f))
        for (i in v.indices) v[i] *= inv
        return v
    }

    @Test
    fun scenario1_dutchFleaMarketCrowdOfBacksSuppressesStrangersButStillMatchesRecurringFriend() {
        // 12 YOLO bodies in a market plaza, only 1 random leaning person's face happens to be visible
        val leaningStranger = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.57f, 0.49f, 0.622f, 0.56f),
            sharpnessScore = 15f,
            edgeAcuityScore = 26f,
            matchedPersonHeight = 0.42f,
            absEulerY = 52f,
            aiSubjectSaliency = 0.30f,
            hasNoForegroundSubject = false,
            scenePersonCount = 12,
            aiDepthScore = 0.46f,
            yoloPersonScore = 0.85f
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(leaningStranger))
        val d = decisions.getValue(0)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
        assertTrue(d.isDistantBystander)

        // Viewer must hide unlinked random crowd face when not matched to a known person
        val shownInViewer = SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
            hasAssignedPerson = false,
            isVideo = false,
            isDistantBystander = d.isDistantBystander,
            sceneType = d.sceneType,
            isViewerOnlyRecovery = false,
            isBackgroundPasserby = true,
            confirmedFace = true,
            isSideProfileOnly = true,
            isUnclearBlurryOnly = false,
            aiSubjectSaliency = 0.30f,
            aiDepthScore = 0.46f,
            isDepictedIdentityOnly = false,
            isNonCameraClutterPhoto = false,
            isPrintedPortraitLayout = false
        )
        assertFalse(shownInViewer)

        // Yet if this exact person in the market is ALREADY a known (Named or 2+ photo recurring) friend,
        // background passerby identity matching STILL links them!
        val recurringFriend = ClusterCandidate(
            personId = "friend_recurring",
            centroid = arcVec(0 to 1f),
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("a", "b"),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            minPhotoEpochMs = 1_700_000_000_000L,
            maxPhotoEpochMs = 1_700_000_120_000L
        )
        assertTrue(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(recurringFriend))
    }

    @Test
    fun scenario2_denseUnposedFestivalCrowdWithSlightlyLargerStrangerSuppressesEveryone() {
        // 14 bodies in a festival/street crowd, 7 unposed faces including an 8.2% stranger (> old 6.4% cap)
        val crowdFaces = listOf(
            FaceSalienceInput(
                0, FaceBox(0.18f, 0.28f, 0.262f, 0.38f), sharpnessScore = 16f,
                absEulerY = 38f, aiSubjectSaliency = 0.24f, aiDepthScore = 0.38f,
                matchedPersonHeight = 0.36f, scenePersonCount = 14
            ),
            FaceSalienceInput(
                1, FaceBox(0.38f, 0.32f, 0.435f, 0.40f), sharpnessScore = 14f,
                absEulerY = 32f, aiSubjectSaliency = 0.16f, aiDepthScore = 0.32f,
                matchedPersonHeight = 0.30f, scenePersonCount = 14
            ),
            FaceSalienceInput(
                2, FaceBox(0.56f, 0.30f, 0.610f, 0.37f), sharpnessScore = 13f,
                absEulerY = 44f, aiSubjectSaliency = 0.12f, aiDepthScore = 0.28f,
                matchedPersonHeight = 0.28f, scenePersonCount = 14
            ),
            FaceSalienceInput(
                3, FaceBox(0.74f, 0.34f, 0.788f, 0.41f), sharpnessScore = 12f,
                absEulerY = 35f, aiSubjectSaliency = 0.10f, aiDepthScore = 0.24f,
                matchedPersonHeight = 0.25f, scenePersonCount = 14
            ),
            FaceSalienceInput(
                4, FaceBox(0.10f, 0.36f, 0.146f, 0.42f), sharpnessScore = 12f,
                absEulerY = 40f, aiSubjectSaliency = 0.08f, aiDepthScore = 0.22f,
                matchedPersonHeight = 0.24f, scenePersonCount = 14
            ),
            FaceSalienceInput(
                5, FaceBox(0.84f, 0.35f, 0.884f, 0.41f), sharpnessScore = 11f,
                absEulerY = 48f, aiSubjectSaliency = 0.06f, aiDepthScore = 0.18f,
                matchedPersonHeight = 0.22f, scenePersonCount = 14
            ),
            FaceSalienceInput(
                6, FaceBox(0.47f, 0.26f, 0.514f, 0.32f), sharpnessScore = 11f,
                absEulerY = 36f, aiSubjectSaliency = 0.14f, aiDepthScore = 0.25f,
                matchedPersonHeight = 0.22f, scenePersonCount = 14
            )
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(crowdFaces)
        crowdFaces.forEach { f ->
            val d = decisions.getValue(f.index)
            assertEquals("face ${f.index} in unposed festival crowd", FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertTrue("face ${f.index} isDistantBystander", d.isDistantBystander)
        }
    }

    @Test
    fun scenario3_zooCrocodileFarEdgeVisitorIsSuppressedWithAndWithoutAnimalCue() {
        // Exact zoo crocodile geometry: 1 small crisp face jammed at right doorway (centerX=0.91, bodyH=0.33)
        val visitorWithExhibitCue = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.891f, 0.36f, 0.929f, 0.415f), // relW = 0.038, relH = 0.055 (landscape)
            sharpnessScore = 18f,
            edgeAcuityScore = 30f,
            matchedPersonHeight = 0.33f,
            absEulerY = 6f,
            aiSubjectSaliency = 0.55f,
            maskForegroundFraction = 0.15f,
            relMaxDim = 0.046f,
            hasNoForegroundSubject = false,
            scenePersonCount = 4,
            aiDepthScore = 0.52f,
            sceneForegroundDepth = 0.58f,
            yoloPersonScore = 0.88f,
            isAnimalOrExhibitNonPortraitScene = true
        )
        val exhibitDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(visitorWithExhibitCue))
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, exhibitDecisions.getValue(0).tier)
        assertTrue(exhibitDecisions.getValue(0).isDistantBystander)

        // Even WITHOUT explicit animal/exhibit cue, far-border + 3+ bodies + 1..2 faces catches it cleanly
        val visitorNoExhibitCue = visitorWithExhibitCue.copy(
            isAnimalOrExhibitNonPortraitScene = false,
            aiSubjectSaliency = 0.22f
        )
        val fallbackDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(visitorNoExhibitCue))
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, fallbackDecisions.getValue(0).tier)
        assertTrue(fallbackDecisions.getValue(0).isDistantBystander)
    }

    @Test
    fun scenario4_portraitInFrontOfFleaMarketCrowdKeepsFriendAndSuppressesStranger() {
        val friend = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.42f, 0.22f, 0.54f, 0.38f), // relW = 0.12
            sharpnessScore = 24f,
            edgeAcuityScore = 34f,
            matchedPersonHeight = 0.64f,
            absEulerY = 8f,
            aiSubjectSaliency = 0.88f,
            hasNoForegroundSubject = false,
            scenePersonCount = 12,
            aiDepthScore = 0.84f,
            yoloPersonScore = 0.92f
        )
        val strangerInMarket = FaceSalienceInput(
            index = 1,
            box = FaceBox(0.72f, 0.42f, 0.768f, 0.49f), // relW = 0.048
            sharpnessScore = 15f,
            edgeAcuityScore = 24f,
            matchedPersonHeight = 0.36f,
            absEulerY = 42f,
            aiSubjectSaliency = 0.26f,
            hasNoForegroundSubject = false,
            scenePersonCount = 12,
            aiDepthScore = 0.30f,
            yoloPersonScore = 0.80f
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(friend, strangerInMarket))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions.getValue(0).tier)
        assertFalse(decisions.getValue(0).isDistantBystander)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions.getValue(1).tier)
        assertTrue(decisions.getValue(1).isDistantBystander)
    }

    @Test
    fun scenario5_coupleInFrontOfSunlitCrowdWithSaliencyBleedIsolatesCoupleCleanly() {
        // Simulates real Depth Anything V2 + bimodal Otsu plane split + sunlit U2-Net saliency bleed (0.24..0.34)
        val rawDepths = floatArrayOf(0.86f, 0.83f, 0.28f, 0.24f, 0.31f, 0.22f, 0.34f)
        val planeAnalysis = DepthSubjectScorer.analyzePersonRelativeDepthPlanes(rawDepths)
        assertTrue(planeAnalysis.planeGap >= 0.24f)

        val couple = listOf(
            FaceSalienceInput(
                0, FaceBox(0.28f, 0.22f, 0.39f, 0.38f), sharpnessScore = 25f,
                aiSubjectSaliency = 0.92f, aiDepthScore = rawDepths[0], matchedPersonHeight = 0.68f,
                scenePersonCount = 7, relativeDepthInGroup = planeAnalysis.relativeDepths[0],
                inForegroundDepthPlane = planeAnalysis.inForegroundPlane[0], depthPlaneGap = planeAnalysis.planeGap
            ),
            FaceSalienceInput(
                1, FaceBox(0.54f, 0.23f, 0.65f, 0.39f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.90f, aiDepthScore = rawDepths[1], matchedPersonHeight = 0.66f,
                scenePersonCount = 7, relativeDepthInGroup = planeAnalysis.relativeDepths[1],
                inForegroundDepthPlane = planeAnalysis.inForegroundPlane[1], depthPlaneGap = planeAnalysis.planeGap
            )
        )
        val sunlitStrangers = listOf(
            Triple(0.08f, 0.048f, 0.29f),
            Triple(0.18f, 0.046f, 0.33f),
            Triple(0.45f, 0.052f, 0.25f),
            Triple(0.75f, 0.056f, 0.31f),
            Triple(0.86f, 0.047f, 0.27f)
        ).mapIndexed { idx, (x, w, sal) ->
            val fi = idx + 2
            FaceSalienceInput(
                fi, FaceBox(x, 0.32f, x + w, 0.39f), sharpnessScore = 17f,
                absEulerY = if (sal > 0.22f && rawDepths[fi] > 0.28f) 28f else 14f,
                aiSubjectSaliency = sal, aiDepthScore = rawDepths[fi], matchedPersonHeight = 0.28f,
                scenePersonCount = 7, relativeDepthInGroup = planeAnalysis.relativeDepths[fi],
                inForegroundDepthPlane = planeAnalysis.inForegroundPlane[fi], depthPlaneGap = planeAnalysis.planeGap
            )
        }

        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(couple + sunlitStrangers)
        couple.forEach { fg ->
            val d = decisions.getValue(fg.index)
            assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, d.tier)
            assertEquals(PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS, d.sceneType)
        }
        sunlitStrangers.forEach { bg ->
            val d = decisions.getValue(bg.index)
            assertEquals("sunlit stranger ${bg.index}", FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertTrue("sunlit stranger ${bg.index} isDistantBystander", d.isDistantBystander)
        }
    }

    @Test
    fun scenario6_fivePersonFriendGroupInFrontOfSixPersonCrowdIsolatesGroupBeyondOldThreeAnchorCap() {
        val groupDepths = floatArrayOf(0.84f, 0.81f, 0.79f, 0.82f, 0.78f, 0.25f, 0.22f, 0.28f, 0.24f, 0.30f, 0.21f)
        val plane = DepthSubjectScorer.analyzePersonRelativeDepthPlanes(groupDepths)

        val friends = (0 until 5).map { i ->
            val x = 0.16f + i * 0.15f
            FaceSalienceInput(
                index = i,
                box = FaceBox(x, 0.24f, x + 0.095f, 0.38f),
                sharpnessScore = 22f,
                edgeAcuityScore = 30f,
                matchedPersonHeight = 0.58f,
                absEulerY = 10f,
                aiSubjectSaliency = 0.86f,
                aiDepthScore = groupDepths[i],
                scenePersonCount = 11,
                yoloPersonScore = 0.90f,
                relativeDepthInGroup = plane.relativeDepths[i],
                inForegroundDepthPlane = plane.inForegroundPlane[i],
                depthPlaneGap = plane.planeGap
            )
        }
        val backgroundCrowd = (5 until 11).map { i ->
            val x = 0.07f + (i - 5) * 0.15f
            FaceSalienceInput(
                index = i,
                box = FaceBox(x, 0.36f, x + 0.046f, 0.42f),
                sharpnessScore = 15f,
                edgeAcuityScore = 22f,
                matchedPersonHeight = 0.26f,
                absEulerY = 18f,
                aiSubjectSaliency = 0.20f,
                aiDepthScore = groupDepths[i],
                scenePersonCount = 11,
                yoloPersonScore = 0.72f,
                relativeDepthInGroup = plane.relativeDepths[i],
                inForegroundDepthPlane = plane.inForegroundPlane[i],
                depthPlaneGap = plane.planeGap
            )
        }

        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(friends + backgroundCrowd)
        friends.forEach { f ->
            val d = decisions.getValue(f.index)
            assertEquals("friend ${f.index} kept", FaceSalienceTier.PRIMARY_SUBJECT, d.tier)
            assertFalse("friend ${f.index} not bystander", d.isDistantBystander)
        }
        backgroundCrowd.forEach { bg ->
            val d = decisions.getValue(bg.index)
            assertEquals("crowd stranger ${bg.index} demoted", FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertTrue("crowd stranger ${bg.index} isDistantBystander", d.isDistantBystander)
        }
    }

    @Test
    fun scenario7and8and9_multiRowFamilyHeldBabyAndSoloCenteredTravelPortraitStayProtected() {
        // Scenario 7: Real 2-row posed 8-person family photo on steps (4 front + 4 huddled back row)
        val frontRow = (0 until 4).map { i ->
            val x = 0.20f + i * 0.17f
            FaceSalienceInput(
                i, FaceBox(x, 0.42f, x + 0.076f, 0.52f), sharpnessScore = 20f, edgeAcuityScore = 28f,
                absEulerY = 8f, aiSubjectSaliency = 0.85f, aiDepthScore = 0.78f,
                matchedPersonHeight = 0.48f, scenePersonCount = 8, yoloPersonScore = 0.88f
            )
        }
        val backRow = (4 until 8).map { i ->
            val x = 0.24f + (i - 4) * 0.15f
            FaceSalienceInput(
                i, FaceBox(x, 0.30f, x + 0.060f, 0.38f), sharpnessScore = 18f, edgeAcuityScore = 26f,
                absEulerY = 12f, aiSubjectSaliency = 0.72f, aiDepthScore = 0.62f,
                matchedPersonHeight = 0.36f, scenePersonCount = 8, yoloPersonScore = 0.82f
            )
        }
        val familyDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(frontRow + backRow)
        (frontRow + backRow).forEach { m ->
            assertEquals("family member ${m.index} kept", FaceSalienceTier.PRIMARY_SUBJECT, familyDecisions.getValue(m.index).tier)
        }

        // Scenario 8: Couple + held baby at foreground depth + 4 background crowd strangers
        val coupleWithBaby = listOf(
            FaceSalienceInput(
                0, FaceBox(0.28f, 0.24f, 0.39f, 0.40f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.92f, aiDepthScore = 0.84f, matchedPersonHeight = 0.65f, scenePersonCount = 7
            ),
            FaceSalienceInput(
                1, FaceBox(0.55f, 0.24f, 0.66f, 0.40f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.90f, aiDepthScore = 0.82f, matchedPersonHeight = 0.64f, scenePersonCount = 7
            ),
            FaceSalienceInput(
                2, FaceBox(0.43f, 0.42f, 0.48f, 0.49f), sharpnessScore = 20f,
                ageBand = FaceAgeBand.INFANT_OR_TODDLER,
                aiSubjectSaliency = 0.15f, aiDepthScore = 0.78f, matchedPersonHeight = 0.26f, scenePersonCount = 7
            )
        )
        val crowd = (3 until 7).map { i ->
            val x = 0.08f + (i - 3) * 0.24f
            FaceSalienceInput(
                i, FaceBox(x, 0.35f, x + 0.044f, 0.41f), sharpnessScore = 15f,
                aiSubjectSaliency = 0.10f, aiDepthScore = 0.22f, matchedPersonHeight = 0.24f, scenePersonCount = 7
            )
        }
        val babyDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(coupleWithBaby + crowd)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, babyDecisions.getValue(2).tier)
        crowd.forEach { bg ->
            assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, babyDecisions.getValue(bg.index).tier)
        }

        // Scenario 9: Solo centered full-body travel portrait
        val soloTravel = FaceSalienceInput(
            0, FaceBox(0.46f, 0.18f, 0.506f, 0.245f), sharpnessScore = 16f, edgeAcuityScore = 30f,
            absEulerY = 8f, aiSubjectSaliency = 0.82f, aiDepthScore = 0.70f,
            matchedPersonHeight = 0.46f, maskForegroundFraction = 0.16f, relMaxDim = 0.056f, scenePersonCount = 1
        )
        assertEquals(
            FaceSalienceTier.PRIMARY_SUBJECT,
            FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(soloTravel)).getValue(0).tier
        )
    }

    @Test
    fun scenario10_vlmGateFlagsSparseCrowdAndRecurringPolicyEnforcesTwoAppearanceRule() {
        // 1. Borderline sparse crowd face (`scenePersonCount = 10`, `totalFaces = 1`, `relW = 0.065`) is
        //    flagged UNCERTAIN for Qwen Set-of-Mark review even if saliency/sharpness look decent.
        val sparseCrowdGate = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = true,
            isPosedGroup = false,
            isDistantBystander = false,
            relW = 0.065f,
            aiSaliency = 0.80f,
            aiDepth = 0.60f,
            sharpness = 16f,
            matchedPersonHeight = 0.42f,
            hasNoFg = false,
            posterCue = false,
            isSparseCrowd = true
        )
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, sparseCrowdGate)

        // 2. Recurring policy allows Named (1+) and Unnamed recurring (2+ photos >= 30s apart),
        //    while blocking 1-photo strangers and rapid burst duplicates.
        val oneTimeStranger = ClusterCandidate(
            personId = "stranger_1",
            centroid = arcVec(0 to 1f),
            sampleCount = 1,
            isNamed = false,
            photoIds = setOf("p1")
        )
        val burstDuplicateStranger = ClusterCandidate(
            personId = "stranger_burst",
            centroid = arcVec(1 to 1f),
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p1", "p2"),
            minPhotoEpochMs = 1_700_000_000_000L,
            maxPhotoEpochMs = 1_700_000_005_000L // 5s burst < 30s minimum span
        )
        val recurringPerson = ClusterCandidate(
            personId = "friend_2_photos",
            centroid = arcVec(2 to 1f),
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p1", "p2"),
            minPhotoEpochMs = 1_700_000_000_000L,
            maxPhotoEpochMs = 1_700_000_060_000L // 60s span >= 30s
        )
        assertFalse(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(oneTimeStranger))
        assertFalse(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(burstDuplicateStranger))
        assertTrue(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(recurringPerson))

        // 3. Theoretical single-photo floor witness: an unknown shoulder-to-shoulder photobomber at
        //    identical depth (0.82 vs 0.84), identical scale (0.10 vs 0.105), and camera-facing pose
        //    has zero geometric/depth distinction from a friend in a single isolated photo — proving
        //    why 100.0% perfection on a single frame without recurrence/context is impossible.
        val identicalPlaneCouplePlusPhotobomber = listOf(
            FaceSalienceInput(
                0, FaceBox(0.30f, 0.25f, 0.405f, 0.40f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.84f, matchedPersonHeight = 0.60f, scenePersonCount = 3
            ),
            FaceSalienceInput(
                1, FaceBox(0.45f, 0.25f, 0.555f, 0.40f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.85f, aiDepthScore = 0.83f, matchedPersonHeight = 0.60f, scenePersonCount = 3
            ),
            FaceSalienceInput(
                2, FaceBox(0.60f, 0.25f, 0.700f, 0.40f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.84f, aiDepthScore = 0.82f, matchedPersonHeight = 0.59f, scenePersonCount = 3
            )
        )
        val samePlaneDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(identicalPlaneCouplePlusPhotobomber)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, samePlaneDecisions.getValue(2).tier)
    }

    @Test
    fun scenario11_topEdgeEyelessCropRejectedWhileNormalForeheadCloseupPasses() {
        // Eyeless chin/mouth clipped at top edge (eyes clamped near y <= 1.2% of image height)
        val eyelessTopCrop = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 260f,
            bboxTop = 0f,
            bboxRight = 460f,
            bboxBottom = 165f,
            imageWidthPx = 1413f,
            imageHeightPx = 1062f,
            eulerY = 20f,
            eulerX = 4f,
            eyeA = Point2D(310f, 8f),
            eyeB = Point2D(410f, 10f),
            nose = Point2D(365f, 52f),
            mouth = Point2D(360f, 118f),
            hasClassification = true,
            minFacePx = 28f,
            allowPartialForegroundLandmarks = true,
            allowNeuralProfileGeometry = true
        )
        assertFalse("Top-edge cropped chin with clamped eyes at y=0.8% must be rejected", eyelessTopCrop)

        // Normal close-up portrait whose hair/forehead touches y=0 still keeps both eyes inside frame
        val normalForeheadTouchCloseup = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 360f,
            bboxTop = 0f,
            bboxRight = 680f,
            bboxBottom = 360f,
            imageWidthPx = 1413f,
            imageHeightPx = 1062f,
            eulerY = 6f,
            eulerX = 2f,
            eyeA = Point2D(455f, 115f),
            eyeB = Point2D(585f, 116f),
            nose = Point2D(520f, 200f),
            mouth = Point2D(520f, 285f),
            hasClassification = true,
            minFacePx = 28f,
            allowPartialForegroundLandmarks = true,
            allowNeuralProfileGeometry = true
        )
        assertTrue("Normal close-up with eyes visible below top border must stay valid", normalForeheadTouchCloseup)
    }

    @Test
    fun scenario12_overheadTelephotoParadeCrowdsSuppressedAndRoleRescueBlocked() {
        // 1. Wide street parade crowd (<=5.1% faces) with SigLIP crowd cue must NOT impersonate a posed group
        val wideParadeFaces = (0 until 9).map { idx ->
            val cx = 0.14f + (idx % 5) * 0.18f
            val cy = 0.22f + (idx / 5) * 0.22f
            FaceSalienceInput(
                index = idx,
                box = FaceBox(cx - 0.021f, cy - 0.020f, cx + 0.021f, cy + 0.020f),
                sharpnessScore = 22f,
                edgeAcuityScore = 44f,
                matchedPersonHeight = 0.20f,
                absEulerY = if (idx < 5) 16f else 34f,
                aiSubjectSaliency = if (idx % 2 == 0) 0.78f else 0.18f,
                aiDepthScore = 0.24f,
                scenePersonCount = 13,
                yoloPersonScore = 0.75f,
                isAnonymousCrowdSceneCue = true
            )
        }
        val wideDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(wideParadeFaces)
        wideParadeFaces.forEach { f ->
            val d = wideDecisions.getValue(f.index)
            assertEquals("wide parade face ${f.index}", FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertTrue(d.isAnonymousCrowd)
            assertFalse(
                FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(f, d, maxPhotoRelWidth = 0.042f)
            )
        }

        // 2. Telephoto parade spectators + brick wall (5 faces, 7 bodies) + 1 close hero portrait stays safe
        val brickWallSpectators = listOf(
            FaceSalienceInput(
                0, FaceBox(0.24f, 0.15f, 0.315f, 0.224f), sharpnessScore = 23f, edgeAcuityScore = 41f,
                matchedPersonHeight = 0.46f, absEulerY = 7f, aiSubjectSaliency = 0.92f,
                aiDepthScore = 0.23f, scenePersonCount = 7, yoloPersonScore = 0.77f, rawFeatureNorm = 24.6f
            ),
            FaceSalienceInput(
                1, FaceBox(0.76f, 0.20f, 0.838f, 0.267f), sharpnessScore = 28f, edgeAcuityScore = 57f,
                matchedPersonHeight = 0.56f, absEulerY = 17f, aiSubjectSaliency = 0.97f,
                aiDepthScore = 0.35f, scenePersonCount = 7, yoloPersonScore = 0.88f
            ),
            FaceSalienceInput(
                2, FaceBox(0.37f, 0.70f, 0.451f, 0.775f), sharpnessScore = 6.9f, edgeAcuityScore = 22f,
                matchedPersonHeight = 0.35f, absEulerY = 23f, aiSubjectSaliency = 0.004f,
                aiDepthScore = 0.83f, scenePersonCount = 7, yoloPersonScore = 0.84f
            ),
            FaceSalienceInput(
                3, FaceBox(0.90f, 0.84f, 0.967f, 0.924f), sharpnessScore = 19.5f, edgeAcuityScore = 32f,
                matchedPersonHeight = 0.19f, absEulerY = 59.5f, aiSubjectSaliency = 0.001f,
                aiDepthScore = 0.93f, scenePersonCount = 7, yoloPersonScore = 0.73f
            ),
            FaceSalienceInput(
                4, FaceBox(0.57f, 0.05f, 0.627f, 0.124f), sharpnessScore = 33.9f, edgeAcuityScore = 47f,
                matchedPersonHeight = 0.69f, absEulerY = 60.0f, aiSubjectSaliency = 0.88f,
                aiDepthScore = 0.24f, scenePersonCount = 7, yoloPersonScore = 0.92f
            )
        )
        val brickDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(brickWallSpectators)
        brickWallSpectators.forEach { f ->
            val d = brickDecisions.getValue(f.index)
            assertEquals("parade spectator ${f.index}", FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertFalse(FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(f, d, maxPhotoRelWidth = 0.084f))
        }

        // 3. Hi-res parade regression: even if blurry foreground masked figure's yaw wobbles to 21.8°
        //    AND RMBG paints all 5 faces with >=0.91 saliency, depth-split street crowd still stays BACKGROUND_PASSERBY!
        val hiResRmbgBleedParade = listOf(
            FaceSalienceInput(
                0, FaceBox(0.25f, 0.15f, 0.314f, 0.223f), sharpnessScore = 16.6f, edgeAcuityScore = 40.2f,
                matchedPersonHeight = 0.47f, absEulerY = 7.7f, aiSubjectSaliency = 0.98f,
                aiDepthScore = 0.22f, scenePersonCount = 8, yoloPersonScore = 0.77f, rawFeatureNorm = 25.3f
            ),
            FaceSalienceInput(
                1, FaceBox(0.76f, 0.19f, 0.838f, 0.266f), sharpnessScore = 23.4f, edgeAcuityScore = 56.2f,
                matchedPersonHeight = 0.58f, absEulerY = 18.1f, aiSubjectSaliency = 0.99f,
                aiDepthScore = 0.37f, scenePersonCount = 8, yoloPersonScore = 0.88f, rawFeatureNorm = 23.8f
            ),
            FaceSalienceInput(
                2, FaceBox(0.37f, 0.70f, 0.452f, 0.778f), sharpnessScore = 6.1f, edgeAcuityScore = 23.1f,
                matchedPersonHeight = 0.35f, absEulerY = 21.8f, aiSubjectSaliency = 0.93f,
                aiDepthScore = 0.85f, scenePersonCount = 8, yoloPersonScore = 0.84f, rawFeatureNorm = 22.0f
            ),
            FaceSalienceInput(
                3, FaceBox(0.90f, 0.85f, 0.970f, 0.930f), sharpnessScore = 14.8f, edgeAcuityScore = 30.7f,
                matchedPersonHeight = 0.19f, absEulerY = 49.7f, aiSubjectSaliency = 0.94f,
                aiDepthScore = 0.97f, scenePersonCount = 8, yoloPersonScore = 0.77f, rawFeatureNorm = 20.1f
            ),
            FaceSalienceInput(
                4, FaceBox(0.57f, 0.04f, 0.632f, 0.123f), sharpnessScore = 24.1f, edgeAcuityScore = 48.1f,
                matchedPersonHeight = 0.70f, absEulerY = 61.1f, aiSubjectSaliency = 0.91f,
                aiDepthScore = 0.26f, scenePersonCount = 8, yoloPersonScore = 0.92f, rawFeatureNorm = 21.2f
            )
        )
        val hiResDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(hiResRmbgBleedParade)
        hiResRmbgBleedParade.forEach { f ->
            val d = hiResDecisions.getValue(f.index)
            assertEquals("hi-res RMBG parade spectator ${f.index}", FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertTrue("hi-res RMBG parade spectator ${f.index} isAnonymousCrowd", d.isAnonymousCrowd)
        }
    }

    @Test
    fun scenario13_distantStagePerformersSuppressedWhileCloseFrontSingerStaysPrimary() {
        val distantBand = listOf(
            FaceSalienceInput(
                0, FaceBox(0.30f, 0.32f, 0.335f, 0.39f), sharpnessScore = 14f, edgeAcuityScore = 26f,
                matchedPersonHeight = 0.54f, absEulerY = 41f, aiSubjectSaliency = 0.85f,
                aiDepthScore = 0.65f, scenePersonCount = 4, yoloPersonScore = 0.73f,
                rawFeatureNorm = 21f, isStagePerformerSceneCue = true
            ),
            FaceSalienceInput(
                1, FaceBox(0.60f, 0.32f, 0.638f, 0.39f), sharpnessScore = 16f, edgeAcuityScore = 28f,
                matchedPersonHeight = 0.57f, absEulerY = 35f, aiSubjectSaliency = 0.88f,
                aiDepthScore = 0.68f, scenePersonCount = 4, yoloPersonScore = 0.80f,
                rawFeatureNorm = 22f, isStagePerformerSceneCue = true
            )
        )
        val bandDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(distantBand)
        distantBand.forEach { f ->
            assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, bandDecisions.getValue(f.index).tier)
            assertTrue(bandDecisions.getValue(f.index).isDistantBystander)
        }
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 48f,
                relWidth = 0.042f,
                minSidePx = 50f,
                scrfdConfidence = 0.80f,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.54f,
                juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.85f,
                aiDepthScore = 0.65f,
                rawFeatureNorm = 21f,
                sharpnessScore = 16f,
                edgeAcuityScore = 28f,
                scenePersonCount = 4,
                isBackgroundPasserby = true,
                isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false,
                isFlagshipR50OrR100 = true,
                isCrowdOrStageScene = true
            )
        )

        val closeFrontSinger = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.42f, 0.18f, 0.54f, 0.35f),
            sharpnessScore = 24f,
            edgeAcuityScore = 44f,
            matchedPersonHeight = 0.65f,
            absEulerY = 8f,
            aiSubjectSaliency = 0.92f,
            aiDepthScore = 0.84f,
            scenePersonCount = 3,
            yoloPersonScore = 0.94f,
            rawFeatureNorm = 25f,
            isStagePerformerSceneCue = true
        )
        assertEquals(
            FaceSalienceTier.PRIMARY_SUBJECT,
            FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(closeFrontSinger)).getValue(0).tier
        )
    }

    @Test
    fun scenario14_anonymousCrowdBackgroundMemoryBlocksUnnamedSameOutingButAllowsNamedAndMultiDay() {
        val vec = arcVec(0 to 1f)
        val t0 = 1_700_000_000_000L
        val sameParadeUnnamed = ClusterCandidate(
            personId = "p_redhair_parade",
            centroid = vec,
            sampleCount = 2,
            isNamed = false,
            isFavorite = false,
            isUserMerged = false,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 45_000L
        )
        val namedPerson = sameParadeUnnamed.copy(personId = "p_named", isNamed = true)
        val favoritePerson = sameParadeUnnamed.copy(personId = "p_fav", isFavorite = true)
        val multiDayUnnamed = sameParadeUnnamed.copy(
            personId = "p_multiday",
            maxPhotoEpochMs = t0 + 10L * 3_600_000L
        )
        val recurring4Shots = sameParadeUnnamed.copy(personId = "p_four", sampleCount = 4)

        // Anonymous crowd background memory (`_bg_crowd_`) NEVER re-attaches into an unnamed same-outing cluster
        assertFalse(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("img1_bg_crowd_1", sameParadeUnnamed))
        // Named, favorited, multi-day (>=6h), and >=4-photo people STILL promote cleanly
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("img1_bg_crowd_1", namedPerson))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("img1_bg_crowd_1", favoritePerson))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("img1_bg_crowd_1", multiDayUnnamed))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("img1_bg_crowd_1", recurring4Shots))
        // Normal non-crowd background sightings (`_bg`) stay untouched
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("img1_bg1", sameParadeUnnamed))

        // Crowd discovery must also reject 2 same-parade sightings (<6h) while allowing multi-day sightings
        val s1 = FaceClusteringEngine.BackgroundMemorySighting(
            "p1_bg_crowd_0", "p1", vec, 0.2f, 0.2f, 0.3f, 0.3f, 0.8f, photoEpochMs = t0
        )
        val s2SameParade = s1.copy(bgFaceId = "p2_bg_crowd_0", itemId = "p2", photoEpochMs = t0 + 120_000L)
        val s2NextDay = s1.copy(bgFaceId = "p3_bg_crowd_0", itemId = "p3", photoEpochMs = t0 + 24L * 3_600_000L)
        assertFalse(SmartRecognitionManager.isAnonymousCrowdDiscoveryAllowed(listOf(s1, s2SameParade)))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdDiscoveryAllowed(listOf(s1, s2NextDay)))
    }

    @Test
    fun scenario15_quantizedYoloPersonAndEdgeNeighborStillGenerateCenterHeadTile() {
        // 1. FP16/INT8 quantized YOLO score 0.3984375f (< 0.40f) for a tall standing person must still get a head tile
        val quantizedStanding = SemanticSegmentationEngine.ScenePerson(
            box = FaceBox(0.06f, 0.34f, 0.48f, 0.99f),
            score = 0.3984375f
        )
        val pietInFront = FaceBox(0.368f, 0.696f, 0.451f, 0.775f)
        val tiles1 = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(quantizedStanding),
            existingFaceBoxes = listOf(pietInFront),
            imageWidth = 1920,
            imageHeight = 2560,
            maxTiles = 10
        )
        assertTrue("Expected head tile for 0.3984 quantized tall standing person", tiles1.isNotEmpty())

        // 2. Wide standing person box whose only matched face is a neighbor on the far right edge (>0.72)
        //    must still get a centered head tile so the main person inside isn't skipped
        val wideCostumed = SemanticSegmentationEngine.ScenePerson(
            box = FaceBox(0.33f, 0.21f, 0.95f, 0.94f),
            score = 0.50f
        )
        val rightEdgeNeighbor = SemanticSegmentationEngine.ScenePerson(
            box = FaceBox(0.91f, 0.45f, 0.99f, 0.88f),
            score = 0.3984375f
        )
        val neighborFace = FaceBox(0.94f, 0.49f, 0.998f, 0.61f)
        val tiles2 = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(wideCostumed, rightEdgeNeighbor),
            existingFaceBoxes = listOf(neighborFace),
            imageWidth = 768,
            imageHeight = 1024,
            maxTiles = 10
        )
        assertTrue(
            "Expected center head tile covering x=0.58, y=0.43 inside wide standing person",
            tiles2.any { t ->
                val l = t.tile.left / 768f
                val r = (t.tile.left + t.tile.width) / 768f
                val top = t.tile.top / 1024f
                val b = (t.tile.top + t.tile.height) / 1024f
                0.58f in l..r && 0.43f in top..b
            }
        )
    }

    @Test
    fun scenario16_maskedBackgroundMemoryOnlyPromotesOrPromptsEstablishedKnownPeople() {
        val vec = arcVec(0 to 1f)
        val t0 = 1_669_453_800_000L
        val namedSint = ClusterCandidate(
            personId = "p_sint",
            centroid = vec,
            sampleCount = 4,
            isNamed = true,
            isFavorite = false,
            photoIds = setOf("s1", "s2", "s3", "s4"),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 300_000L
        )
        val favSint = namedSint.copy(personId = "p_fav", isNamed = false, isFavorite = true)
        val unnamedEstablishedParade = namedSint.copy(
            personId = "p_unnamed_sint_4photos",
            isNamed = false,
            isFavorite = false,
            sampleCount = 4,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 5L * 60_000L
        )
        val unnamedMultiDay = namedSint.copy(
            personId = "p_unnamed_multiday",
            isNamed = false,
            isFavorite = false,
            sampleCount = 8,
            photoIds = (1..8).map { "m$it" }.toSet(),
            minPhotoEpochMs = t0 - 10L * 86_400_000L,
            maxPhotoEpochMs = t0
        )
        val unnamedSameParadeBystander = namedSint.copy(
            personId = "p_unnamed_bystander_2",
            isNamed = false,
            isFavorite = false,
            sampleCount = 2,
            photoIds = setOf("b1", "b2"),
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 45_000L
        )
        val unnamed3ShotSameParade = namedSint.copy(
            personId = "p_unnamed_bystander_3",
            isNamed = false,
            isFavorite = false,
            sampleCount = 3,
            photoIds = setOf("b1", "b2", "b3"),
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 4L * 60_000L
        )
        val unnamedRapidBurst4 = namedSint.copy(
            personId = "p_unnamed_burst_4",
            isNamed = false,
            isFavorite = false,
            sampleCount = 4,
            photoIds = setOf("r1", "r2", "r3", "r4"),
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 15_000L
        )

        // `_bg_masked_` sightings promote into Named, Favorited, and established unnamed people
        // (>=4 photos spanning >=2 min or >=2 photos spanning >=6h), while blocking ephemeral 1–3 photo
        // same-outing bystanders and rapid bursts!
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", namedSint))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", favSint))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", unnamedEstablishedParade))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", unnamedMultiDay))
        assertFalse(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", unnamedSameParadeBystander))
        assertFalse(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", unnamed3ShotSameParade))
        assertFalse(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("boat_bg_masked_3", unnamedRapidBurst4))

        // `_bg_masked_` sightings must NEVER spawn brand-new unnamed clusters in multi-day background discovery
        val m1 = FaceClusteringEngine.BackgroundMemorySighting(
            "p1_bg_masked_3", "p1", vec, 0.28f, 0.52f, 0.32f, 0.56f, 0.40f, photoEpochMs = t0
        )
        val m2NextWeek = m1.copy(bgFaceId = "p2_bg_masked_3", itemId = "p2", photoEpochMs = t0 + 7L * 86_400_000L)
        assertFalse(SmartRecognitionManager.isAnonymousCrowdDiscoveryAllowed(listOf(m1, m2NextWeek)))

        // Borderline ~43% masked background face surfaces in "Is this Sinterklaas?" prompts for Named STANDARD target
        val borderVec = arcVec(0 to 0.43f, 1 to sqrt(1f - 0.43f * 0.43f))
        val maskedCandidate = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "boat_bg_masked_3",
            itemId = "boat_photo",
            sourcePersonId = "",
            embedding = borderVec,
            qualityScore = 0.25f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = t0 + 120_000L,
            bboxLeft = 0.28f,
            bboxTop = 0.52f,
            bboxRight = 0.32f,
            bboxBottom = 0.56f
        )
        val matches = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = namedSint,
            allClusters = listOf(namedSint),
            candidateFaces = listOf(maskedCandidate)
        )
        assertEquals("Expected borderline 43% _bg_masked_ face to surface as prompt for Named Sinterklaas", 1, matches.size)
        assertEquals("boat_photo", matches.first().itemId)
    }

    @Test
    fun scenario17_siglipAdultProtectsBeardedCostumedFaceFromMlKitBabyFalseFire() {
        // Reproduces ML Kit labeling Sinterklaas's fluffy white beard as "Baby: 0.81" while SigLIP-2
        // clearly sees an adult (adultProb=0.88, infantProb=0.02, totalYouthProb=0.12).
        val band = FaceClusteringEngine.classifyFaceAgeBand(
            cropMlLabels = listOf("Skin" to 0.98f, "Eyelash" to 0.85f, "Mouth" to 0.83f, "Baby" to 0.81f),
            wholePhotoMlLabels = listOf("Event" to 0.77f, "Fun" to 0.80f),
            bboxWidth = 130f,
            bboxHeight = 165f,
            siglipAge = SubjectVerificationJury.FaceAgeAssessment(
                infantProb = 0.02f,
                toddlerPreschoolProb = 0.04f,
                youngChildProb = 0.06f,
                adultProb = 0.88f
            )
        )
        assertEquals(FaceAgeBand.STANDARD, band)
    }

    @Test
    fun scenario18_tallStandingCostumedPersonAt034YoloScoreStillGetsHeadTileWhileDistant034Skipped() {
        val tallCloaked = SemanticSegmentationEngine.ScenePerson(
            box = FaceBox(0.15f, 0.40f, 0.42f, 0.86f), // height=0.46 >= 0.38, width=0.27 >= 0.08
            score = 0.345f
        )
        val distantSmall = SemanticSegmentationEngine.ScenePerson(
            box = FaceBox(0.70f, 0.25f, 0.77f, 0.45f), // height=0.20 < 0.38
            score = 0.345f
        )
        val tiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(tallCloaked, distantSmall),
            existingFaceBoxes = emptyList(),
            imageWidth = 1920,
            imageHeight = 2560,
            maxTiles = 10
        )
        assertEquals("Only the tall standing 0.345-score person should produce a head tile", 1, tiles.size)
        val tileCenterX = (tiles.first().tile.left + tiles.first().tile.width * 0.5f) / 1920f
        assertTrue("Expected head tile centered on tall standing person (got $tileCenterX)", tileCenterX in 0.15f..0.42f)
    }

    @Test
    fun scenario19_crossDaySingletonToBackgroundBridgeWorksWithSharedMutualFriendInCannotLink() {
        val day1 = 1_700_000_000_000L
        val day10 = day1 + 9L * 86_400_000L
        val friendVec = arcVec(0 to 1f)
        val strangerVec = arcVec(1 to 1f)
        val strangerDay10Vec = arcVec(1 to 0.90f, 2 to 0.435f) // cos = 0.90 >> threshold

        val mutualFriend = ClusterCandidate(
            personId = "p_friend",
            centroid = friendVec,
            sampleCount = 10,
            isNamed = true,
            minPhotoEpochMs = day1,
            maxPhotoEpochMs = day10,
            photoIds = setOf("p_day1", "p_day10"),
            cannotLinkPersonIds = setOf("p_singleton")
        )
        // Singleton appeared with mutualFriend in p_day1, so p_friend is in singleton.cannotLinkPersonIds!
        val singleton = ClusterCandidate(
            personId = "p_singleton",
            centroid = strangerVec,
            sampleCount = 1,
            isNamed = false,
            minPhotoEpochMs = day1,
            maxPhotoEpochMs = day1,
            photoIds = setOf("p_day1"),
            cannotLinkPersonIds = setOf("p_friend")
        )
        // On day 10, the same person appears in background_face_memory alongside the same mutualFriend
        val bgDay10 = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "bg_day10_0",
            itemId = "p_day10",
            embedding = strangerDay10Vec,
            bboxLeft = 0.2f,
            bboxTop = 0.2f,
            bboxRight = 0.3f,
            bboxBottom = 0.3f,
            qualityScore = 0.60f,
            photoEpochMs = day10
        )

        val bridges = FaceClusteringEngine.findCrossDaySingletonToBackgroundBridges(
            allClusters = listOf(mutualFriend, singleton),
            sightings = listOf(bgDay10)
        )
        assertEquals("Expected cross-day singleton bridge to succeed despite shared mutual friend", 1, bridges.size)
        assertEquals("p_singleton", bridges.first().targetPersonId)
        assertEquals("bg_day10_0", bridges.first().sighting.bgFaceId)
    }

    @Test
    fun scenario20_perFaceExclusionInGroupPhotoDoesNotBlockOwnRealFaceInSamePhoto() {
        val t = 1_700_000_000_000L
        val targetVec = arcVec(0 to 1f)
        val probeVec = arcVec(0 to 0.58f, 1 to 0.814f) // cos = 0.58
        val boxExcludedStranger = FaceBox(0.10f, 0.20f, 0.22f, 0.38f)
        val boxRealPerson = FaceBox(0.65f, 0.22f, 0.77f, 0.40f)

        val target = ClusterCandidate(
            personId = "p_alice",
            centroid = targetVec,
            sampleCount = 6,
            isNamed = true,
            minPhotoEpochMs = t,
            maxPhotoEpochMs = t + 10L * 86_400_000L,
            excludedPhotoIds = setOf("group_photo_1"),
            excludedBoxesByPhotoId = mapOf("group_photo_1" to listOf(boxExcludedStranger))
        )

        // 1. Borderline prompts: face at boxExcludedStranger is blocked, face at boxRealPerson is returned!
        val promptCandidates = listOf(
            FaceClusteringEngine.RetroactiveFaceCandidate(
                faceId = "bg_excluded",
                itemId = "group_photo_1",
                sourcePersonId = "",
                embedding = probeVec,
                qualityScore = 0.65f,
                photoEpochMs = t + 5L * 86_400_000L,
                bboxLeft = boxExcludedStranger.left,
                bboxTop = boxExcludedStranger.top,
                bboxRight = boxExcludedStranger.right,
                bboxBottom = boxExcludedStranger.bottom
            ),
            FaceClusteringEngine.RetroactiveFaceCandidate(
                faceId = "bg_real",
                itemId = "group_photo_1",
                sourcePersonId = "",
                embedding = probeVec,
                qualityScore = 0.65f,
                photoEpochMs = t + 5L * 86_400_000L,
                bboxLeft = boxRealPerson.left,
                bboxTop = boxRealPerson.top,
                bboxRight = boxRealPerson.right,
                bboxBottom = boxRealPerson.bottom
            )
        )
        val prompts = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = target,
            allClusters = listOf(target),
            candidateFaces = promptCandidates
        )
        assertEquals(1, prompts.size)
        assertEquals("bg_real", prompts.first().faceId)

        // 2. Named background promotion: same per-face isolation!
        val bgSightings = listOf(
            FaceClusteringEngine.BackgroundMemorySighting(
                bgFaceId = "bg_excluded",
                itemId = "group_photo_1",
                embedding = arcVec(0 to 0.72f, 2 to 0.694f),
                bboxLeft = boxExcludedStranger.left,
                bboxTop = boxExcludedStranger.top,
                bboxRight = boxExcludedStranger.right,
                bboxBottom = boxExcludedStranger.bottom,
                qualityScore = 0.65f,
                photoEpochMs = t + 5L * 86_400_000L
            ),
            FaceClusteringEngine.BackgroundMemorySighting(
                bgFaceId = "bg_real",
                itemId = "group_photo_1",
                embedding = arcVec(0 to 0.72f, 3 to 0.694f),
                bboxLeft = boxRealPerson.left,
                bboxTop = boxRealPerson.top,
                bboxRight = boxRealPerson.right,
                bboxBottom = boxRealPerson.bottom,
                qualityScore = 0.65f,
                photoEpochMs = t + 5L * 86_400_000L
            )
        )
        val promos = FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(
            anchor = target,
            allClusters = listOf(target),
            sightings = bgSightings,
            excludedBoxesByPhotoId = mapOf("group_photo_1" to listOf(boxExcludedStranger))
        )
        assertEquals(1, promos.size)
        assertEquals("bg_real", promos.first().sighting.bgFaceId)
    }

    @Test
    fun scenario21_recurringBatchPromotionPicksEligibleNamedTargetWhenSplitFragmentIneligible() {
        val day1 = 1_700_000_000_000L
        val day8 = day1 + 7L * 86_400_000L
        val baseVec = arcVec(0 to 1f)
        // Two split fragments of the same person: one Named, one short-span unnamed (ineligible for _bg_crowd_)
        val namedMain = ClusterCandidate(
            personId = "p_named",
            centroid = arcVec(0 to 0.96f, 1 to 0.28f),
            sampleCount = 8,
            isNamed = true,
            minPhotoEpochMs = day1,
            maxPhotoEpochMs = day8
        )
        val unnamedSplit = ClusterCandidate(
            personId = "p_split",
            centroid = baseVec,
            sampleCount = 2,
            isNamed = false,
            minPhotoEpochMs = day8,
            maxPhotoEpochMs = day8 + 1_000L
        )
        val crowdSighting = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "photo_c_bg_crowd_0",
            itemId = "photo_c",
            embedding = arcVec(0 to 0.85f, 2 to 0.526f),
            bboxLeft = 0.4f,
            bboxTop = 0.3f,
            bboxRight = 0.5f,
            bboxBottom = 0.45f,
            qualityScore = 0.62f,
            photoEpochMs = day8 + 10_000L
        )
        val promos = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(namedMain, unnamedSplit),
            sightings = listOf(crowdSighting),
            isCandidateAllowed = { _, cand -> cand.isNamed }
        )
        assertEquals("Named target should still win when split fragment is filtered out by isCandidateAllowed", 1, promos.size)
        assertEquals("p_named", promos.first().targetPersonId)
    }

    @Test
    fun scenario22_namedBackgroundPromotionRescuesSameOutingMaskedOutfitAndMemberCorroboration() {
        val t0 = 1_700_000_000_000L
        val frontalVec = arcVec(0 to 1f)
        val costumedMemberVec = arcVec(0 to 0.42f, 5 to 0.907f)
        val maskedProbeVec = arcVec(0 to 0.34f, 5 to 0.80f, 6 to 0.494f)
        // Build a valid deep torso descriptor ("DVT1" marker header + 512-d unit vector)
        val deepTorso = FloatArray(1 + 512).apply {
            this[0] = Float.fromBits(0x44565431)
            this[1] = 1f
        }
        val namedSint = ClusterCandidate(
            personId = "p_sint",
            centroid = frontalVec,
            sampleCount = 4,
            isNamed = true,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 600_000L,
            memberReviewEmbeddings = listOf(costumedMemberVec),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = t0,
                    torsoDescriptor = deepTorso
                )
            )
        )
        val maskedSighting = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "boat_bg_masked_0",
            itemId = "boat_photo",
            embedding = maskedProbeVec,
            bboxLeft = 0.28f,
            bboxTop = 0.52f,
            bboxRight = 0.32f,
            bboxBottom = 0.56f,
            qualityScore = 0.45f,
            photoEpochMs = t0 + 180_000L,
            torsoDescriptor = deepTorso
        )
        val promos = FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(
            anchor = namedSint,
            allClusters = listOf(namedSint),
            sightings = listOf(maskedSighting)
        )
        assertEquals("Expected same-outing _bg_masked_ sighting to promote via deep outfit/member match", 1, promos.size)
        assertEquals("boat_bg_masked_0", promos.first().sighting.bgFaceId)
    }

    @Test
    fun scenario23_outingEventGraphBlocksUserRemovedAndMaskedUnnamedAndPrioritizesNewestOuting() {
        val oldDay = 1_700_000_000_000L
        val newDay = oldDay + 30L * 86_400_000L
        val aliceVec = arcVec(0 to 1f)
        val unnamedVec = arcVec(1 to 1f)
        val aliceCluster = ClusterCandidate(
            personId = "p_alice",
            centroid = aliceVec,
            sampleCount = 10,
            isNamed = true,
            minPhotoEpochMs = oldDay,
            maxPhotoEpochMs = newDay
        )
        val unnamedCluster = ClusterCandidate(
            personId = "p_unnamed",
            centroid = unnamedVec,
            sampleCount = 2,
            isNamed = false,
            minPhotoEpochMs = newDay,
            maxPhotoEpochMs = newDay + 60_000L
        )
        val photos = listOf(
            OutingEventGraphEngine.OutingPhotoMeta("old_1", oldDay),
            OutingEventGraphEngine.OutingPhotoMeta("old_2", oldDay + 300_000L),
            OutingEventGraphEngine.OutingPhotoMeta("new_1", newDay),
            OutingEventGraphEngine.OutingPhotoMeta("new_2", newDay + 300_000L),
            OutingEventGraphEngine.OutingPhotoMeta("new_3", newDay + 600_000L),
            OutingEventGraphEngine.OutingPhotoMeta("new_4", newDay + 900_000L)
        )
        val activeFaces = listOf(
            OutingEventGraphEngine.OutingActiveFace("f_old_a", "old_1", "p_alice", aliceVec, photoEpochMs = oldDay, isNamedOrFavoriteOwner = true, ownerSampleCount = 10),
            OutingEventGraphEngine.OutingActiveFace("f_new_a", "new_1", "p_alice", aliceVec, photoEpochMs = newDay, isNamedOrFavoriteOwner = true, ownerSampleCount = 10),
            OutingEventGraphEngine.OutingActiveFace("f_new_u", "new_1", "p_unnamed", unnamedVec, photoEpochMs = newDay, isNamedOrFavoriteOwner = false, ownerSampleCount = 2)
        )
        val bgSightings = listOf(
            // User-removed bystander must NEVER be resurrected!
            OutingEventGraphEngine.OutingBgSighting(bgFaceId = "bg_user_alice", itemId = "new_2", embedding = aliceVec, bboxLeft = 0.1f, bboxTop = 0.1f, bboxRight = 0.2f, bboxBottom = 0.2f, qualityScore = 0.7f, photoEpochMs = newDay + 300_000L),
            // Masked sighting must NEVER promote to unnamed cluster!
            OutingEventGraphEngine.OutingBgSighting(bgFaceId = "new_3_bg_masked_0", itemId = "new_3", embedding = unnamedVec, bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.3f, bboxBottom = 0.3f, qualityScore = 0.7f, photoEpochMs = newDay + 600_000L),
            // Real old outing sighting vs real new outing sighting with maxBgPromotions = 1 -> newest wins!
            OutingEventGraphEngine.OutingBgSighting(bgFaceId = "old_2_bg_0", itemId = "old_2", embedding = aliceVec, bboxLeft = 0.4f, bboxTop = 0.4f, bboxRight = 0.5f, bboxBottom = 0.5f, qualityScore = 0.7f, photoEpochMs = oldDay + 300_000L),
            OutingEventGraphEngine.OutingBgSighting(bgFaceId = "new_4_bg_0", itemId = "new_4", embedding = aliceVec, bboxLeft = 0.4f, bboxTop = 0.4f, bboxRight = 0.5f, bboxBottom = 0.5f, qualityScore = 0.7f, photoEpochMs = newDay + 900_000L)
        )

        val result = OutingEventGraphEngine.analyzeOutingGraph(
            photos = photos,
            activeFaces = activeFaces,
            backgroundSightings = bgSightings,
            clustersById = mapOf("p_alice" to aliceCluster, "p_unnamed" to unnamedCluster),
            maxBgPromotions = 1
        )
        assertEquals("Exactly 1 promotion should be emitted under maxBgPromotions = 1", 1, result.backgroundPromotions.size)
        assertEquals("Newest outing sighting must take priority over older outing", "new_4_bg_0", result.backgroundPromotions.first().sighting.bgFaceId)
        assertFalse("bg_user_ must never appear in priors or promotions", "bg_user_alice" in result.priorsByFaceOrBgId)
        assertTrue("Masked unnamed sighting must never be promoted", result.backgroundPromotions.none { it.sighting.bgFaceId == "new_3_bg_masked_0" })
    }

    @Test
    fun scenario24_sideProfileMatchesOnePhotoNamedPersonButStillBlocksUnnamedSingleton() {
        val baseVec = arcVec(0 to 1f)
        val profileVec = arcVec(0 to 0.72f, 1 to 0.694f) // cos = 0.72 >> side profile floor

        val namedOnePhoto = ClusterCandidate(
            personId = "p_named_1",
            centroid = baseVec,
            sampleCount = 1,
            isNamed = true
        )
        val unnamedOnePhoto = ClusterCandidate(
            personId = "p_unnamed_1",
            centroid = baseVec,
            sampleCount = 1,
            isNamed = false
        )

        val namedMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = profileVec,
            candidates = listOf(namedOnePhoto),
            isSideProfileOnly = true
        )
        assertEquals("1-photo Named person should match a strong side profile", "p_named_1", namedMatch?.personId)

        val unnamedMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = profileVec,
            candidates = listOf(unnamedOnePhoto),
            isSideProfileOnly = true
        )
        assertEquals("1-photo unnamed cluster should stay blocked on side profiles", null, unnamedMatch)
    }

    @Test
    fun scenario25_faceSecondOpinionAllowsAdultClusterWithLinkedChildhoodPrototype() {
        val adultVec = arcVec(0 to 1f)
        val childProtoVec = arcVec(10 to 1f)
        // Adult probe right in the narrow retry band (~0.455 cos to adultVec, clear margin over rival)
        val probeVec = arcVec(0 to 0.455f, 1 to 0.8905f)
        val adultWithChildhood = ClusterCandidate(
            personId = "p_adult",
            centroid = adultVec,
            sampleCount = 8,
            isNamed = true,
            ageBand = FaceAgeBand.STANDARD,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(embedding = adultVec, ageBand = FaceAgeBand.STANDARD, sampleCount = 7),
                FaceClusteringEngine.FacePrototype(embedding = childProtoVec, ageBand = FaceAgeBand.YOUNG_CHILD, sampleCount = 1)
            )
        )
        val face = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = probeVec,
            qualityScore = 0.72f,
            ageBand = FaceAgeBand.STANDARD
        )
        val retried = FaceSecondOpinion.retry(
            face = face,
            others = listOf(face),
            candidates = listOf(adultWithChildhood),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            verify = { 0.62f }
        )
        assertEquals("Adult cluster with a linked childhood prototype should not be disqualified from second-opinion retry", "p_adult", retried?.personId)
    }

    @Test
    fun scenario26_classicMultiRowGroupBlockedOnAnonymousParadeCrowdAndStageScene() {
        fun makeCrowdFaces(isCrowdCue: Boolean, isStageCue: Boolean): List<FaceSalienceInput> =
            (0 until 6).map { i ->
                FaceSalienceInput(
                    index = i,
                    box = FaceBox(0.10f + i * 0.14f, 0.35f, 0.17f + i * 0.14f, 0.46f),
                    sharpnessScore = 18f,
                    edgeAcuityScore = 24f,
                    absEulerY = 12f,
                    aiSubjectSaliency = 0.30f,
                    aiDepthScore = 0.50f,
                    scenePersonCount = 12,
                    isAnonymousCrowdSceneCue = isCrowdCue,
                    isStagePerformerSceneCue = isStageCue
                )
            }

        val crowdResult = FaceClusteringEngine.classifyFaceSalienceDetailed(makeCrowdFaces(isCrowdCue = true, isStageCue = false))
        assertTrue(
            "Anonymous crowd cue must block COHERENT_GROUP promotion",
            crowdResult.values.all { it.sceneType != PhotoSceneType.COHERENT_GROUP }
        )

        val stageResult = FaceClusteringEngine.classifyFaceSalienceDetailed(makeCrowdFaces(isCrowdCue = false, isStageCue = true))
        assertTrue(
            "Stage/concert performer cue must block COHERENT_GROUP promotion",
            stageResult.values.all { it.sceneType != PhotoSceneType.COHERENT_GROUP }
        )

        val posedFamily = FaceClusteringEngine.classifyFaceSalienceDetailed(makeCrowdFaces(isCrowdCue = false, isStageCue = false))
        assertTrue(
            "Genuine 6-person posed family group should still classify as COHERENT_GROUP",
            posedFamily.values.all { it.sceneType == PhotoSceneType.COHERENT_GROUP }
        )
    }

    @Test
    fun scenario27_negativePrototypeLng2PreservesModelVersionAndRejectsCrossModelDecode() {
        val negV2 = arcVec(3 to 1f)
        val blobV2 = FaceClusteringEngine.encodeNegativePrototypes(listOf(negV2), modelVersion = 2)
        assertEquals(2, FaceClusteringEngine.readNegativePrototypesModelVersion(blobV2))
        assertEquals(1, FaceClusteringEngine.decodeNegativePrototypes(blobV2, expectedModelVersion = 2).size)
        assertEquals(0, FaceClusteringEngine.decodeNegativePrototypes(blobV2, expectedModelVersion = 1).size)
        assertEquals(1, FaceClusteringEngine.decodeNegativePrototypes(blobV2, expectedModelVersion = 0).size)
    }

    @Test
    fun scenario28_ageBandThreeVsOneSoftmaxProtectsAdultsWhilePreservingRealChildren() {
        val flatUncertain = SubjectVerificationJury.FaceAgeAssessment(
            infantProb = 0.25f, toddlerPreschoolProb = 0.25f, youngChildProb = 0.25f, adultProb = 0.25f
        )
        val adultWinsMild = SubjectVerificationJury.FaceAgeAssessment(
            infantProb = 0.23f, toddlerPreschoolProb = 0.23f, youngChildProb = 0.23f, adultProb = 0.31f
        )
        val slightlyNoisyAdult = SubjectVerificationJury.FaceAgeAssessment(
            infantProb = 0.20f, toddlerPreschoolProb = 0.22f, youngChildProb = 0.30f, adultProb = 0.28f
        )
        val realChild = SubjectVerificationJury.FaceAgeAssessment(
            infantProb = 0.04f, toddlerPreschoolProb = 0.24f, youngChildProb = 0.56f, adultProb = 0.16f
        )
        val splitToddlerChild = SubjectVerificationJury.FaceAgeAssessment(
            infantProb = 0.05f, toddlerPreschoolProb = 0.42f, youngChildProb = 0.38f, adultProb = 0.15f
        )
        val realInfant = SubjectVerificationJury.FaceAgeAssessment(
            infantProb = 0.68f, toddlerPreschoolProb = 0.20f, youngChildProb = 0.08f, adultProb = 0.04f
        )

        // Flat / adult-winning / mildly noisy 3-vs-1 softmax must stay STANDARD (never YOUNG_CHILD!)
        assertEquals(
            FaceAgeBand.STANDARD,
            FaceClusteringEngine.classifyFaceAgeBand(cropMlLabels = emptyList(), siglipAge = flatUncertain)
        )
        assertEquals(
            FaceAgeBand.STANDARD,
            FaceClusteringEngine.classifyFaceAgeBand(
                cropMlLabels = listOf("Skin" to 0.96f, "Baby" to 0.65f),
                siglipAge = adultWinsMild
            )
        )
        assertEquals(
            FaceAgeBand.STANDARD,
            FaceClusteringEngine.classifyFaceAgeBand(cropMlLabels = emptyList(), siglipAge = slightlyNoisyAdult)
        )

        // Real children, toddlers, and infants still classify cleanly
        assertEquals(
            FaceAgeBand.YOUNG_CHILD,
            FaceClusteringEngine.classifyFaceAgeBand(cropMlLabels = emptyList(), siglipAge = realChild)
        )
        assertEquals(
            FaceAgeBand.YOUNG_CHILD,
            FaceClusteringEngine.classifyFaceAgeBand(cropMlLabels = emptyList(), siglipAge = splitToddlerChild)
        )
        assertEquals(
            FaceAgeBand.INFANT_OR_TODDLER,
            FaceClusteringEngine.classifyFaceAgeBand(cropMlLabels = emptyList(), siglipAge = realInfant)
        )

        // Avatar upgrade must NEVER upgrade flat [0.26, 0.26, 0.26, 0.22] adults, but STILL upgrades real children
        val flatUpgradeTrap = SubjectVerificationJury.FaceAgeAssessment(0.26f, 0.26f, 0.26f, 0.22f)
        assertNull(SubjectVerificationJury.classifyAvatarAgeBandForUpgrade(listOf(flatUpgradeTrap, flatUpgradeTrap)))
        assertEquals(
            FaceAgeBand.YOUNG_CHILD,
            SubjectVerificationJury.classifyAvatarAgeBandForUpgrade(listOf(realChild, realChild))
        )

        // False-youth reversion heals wrongly stamped adult clusters while strictly sparing real children
        assertTrue(SubjectVerificationJury.shouldRevertFalseYouthClusterToAdult(listOf(adultWinsMild, adultWinsMild)))
        assertTrue(SubjectVerificationJury.shouldRevertFalseYouthClusterToAdult(listOf(flatUncertain, slightlyNoisyAdult)))
        assertFalse(SubjectVerificationJury.shouldRevertFalseYouthClusterToAdult(listOf(realChild, realChild)))
        assertFalse(SubjectVerificationJury.shouldRevertFalseYouthClusterToAdult(listOf(realChild, adultWinsMild)))
        assertFalse(SubjectVerificationJury.shouldRevertFalseYouthClusterToAdult(listOf(realInfant)))
    }

    @Test
    fun scenario29_establishedUnnamedHumanAndTargetedV13BackgroundMemoryBackfill() {
        val t0 = 1_669_453_640_040L
        assertTrue(
            "Unnamed 4-photo 5-minute parade cluster (Sinterklaas) must count as established known human",
            FaceClusteringEngine.isEstablishedKnownHuman(
                entityKind = PersonClusterEntity.KIND_HUMAN,
                isNamed = false, isFavorite = false, isUserMerged = false,
                sampleCount = 4, minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 300_000L
            )
        )
        assertFalse(
            "4-photo rapid 10-second burst must NOT count as established known human",
            FaceClusteringEngine.isEstablishedKnownHuman(
                entityKind = PersonClusterEntity.KIND_HUMAN,
                isNamed = false, isFavorite = false, isUserMerged = false,
                sampleCount = 4, minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 10_000L
            )
        )
        assertFalse(
            "3-photo same-parade bystander must NOT count as established known human",
            FaceClusteringEngine.isEstablishedKnownHuman(
                entityKind = PersonClusterEntity.KIND_HUMAN,
                isNamed = false, isFavorite = false, isUserMerged = false,
                sampleCount = 3, minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 300_000L
            )
        )
        assertTrue(
            "2-photo multi-day unnamed friend (>=6h) must count as established known human",
            FaceClusteringEngine.isEstablishedKnownHuman(
                entityKind = PersonClusterEntity.KIND_HUMAN,
                isNamed = false, isFavorite = false, isUserMerged = false,
                sampleCount = 2, minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 8L * 3_600_000L
            )
        )
        assertFalse(
            "Pet clusters must never satisfy isEstablishedKnownHuman",
            FaceClusteringEngine.isEstablishedKnownHuman(
                entityKind = PersonClusterEntity.KIND_PET_CAT,
                isNamed = true, isFavorite = true, isUserMerged = true,
                sampleCount = 20, minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 86_400_000L
            )
        )

        // Targeted v12->v13 backfill selects ONLY background-memory photos, leaving the rest untouched
        fun media(id: String) = com.luminagallery.drive.domain.model.MediaItem(
            id = id, parentId = "alb", name = "$id.jpg", mimeType = "image/jpeg",
            mediaType = com.luminagallery.drive.domain.model.MediaType.PHOTO,
            sizeBytes = 1000L, createdTimeEpochMs = t0,
            monthYearLabel = "Nov 2022", fullDateLabel = "Nov 26, 2022",
            thumbnailLink = null, width = 1920, height = 2560, rotation = 0, durationMillis = null,
            exif = com.luminagallery.drive.domain.model.ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true, localContentUri = "content://media/$id"
        )
        fun idx(id: String) = com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity(
            itemId = id, isDriveItem = false, dateModifiedMs = t0, faceCount = 0,
            labelsCsv = "Event,Crowd", labelSearchTokens = "event crowd", indexedAtEpochMs = t0
        )
        val plan = SmartRecognitionManager.planFaceDetectionUpgrade(
            eligible = listOf(media("normal_portrait"), media("boat_100759"), media("parade_101215")),
            entries = listOf(idx("normal_portrait"), idx("boat_100759"), idx("parade_101215")),
            previousCutoff = 0L,
            cutoff = 0L,
            familyCutoff = 0L,
            failedDecodeCutoff = 0L,
            petAndVetoCutoff = t0 + 1000L,
            groupBackfillItemIds = setOf("boat_100759", "parade_101215"),
            onlyBackgroundMemoryPhotos = true
        )
        assertEquals(setOf("boat_100759", "parade_101215"), plan.photosToRecheck.map { it.first.id }.toSet())
        assertEquals(1, plan.upToDateCount)
    }

    @Test
    fun scenario30_legoCarZeroSaliencyBackgroundStripBlocksPosedGroupHijack() {
        // Reproduces IMG_20181022_102214.jpg: 13 tiny (2.0–3.1% width) spatially clustered expo
        // spectators peering over a giant foreground Lego Bugatti (zero U2-Net saliency, far depth).
        // Must classify as NON_FACE_MAIN_SUBJECT with ALL 13 faces as BACKGROUND_PASSERBY (never
        // hijacking `isCoherentClusteredPosedGroup`)!
        val spectators = (0 until 13).map { i ->
            val left = 0.08f + (i % 7) * 0.11f
            val top = if (i < 7) 0.08f else 0.15f
            val w = 0.020f + (i % 4) * 0.0035f
            val h = w * 1.35f
            FaceSalienceInput(
                index = i,
                box = FaceBox(left, top, left + w, top + h),
                sharpnessScore = 20f,
                edgeAcuityScore = 30f,
                absEulerY = (i % 3) * 8f,
                aiSubjectSaliency = 0.001f,
                faceOnlySaliency = 0.001f,
                maskForegroundFraction = 0.42f,
                aiDepthScore = 0.02f + (i % 5) * 0.03f,
                sceneForegroundDepth = 0.85f,
                dominantForegroundObjectArea = 0.48f,
                dominantForegroundObjectDepth = 0.86f,
                scenePersonCount = 17,
                matchedPersonHeight = 0.14f,
                yoloPersonScore = 0.55f,
                rawFeatureNorm = 23.0f
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(spectators)
        assertEquals(13, decisions.size)
        for (i in 0 until 13) {
            val dec = decisions[i]!!
            assertEquals("Spectator $i must be NON_FACE_MAIN_SUBJECT", PhotoSceneType.NON_FACE_MAIN_SUBJECT, dec.sceneType)
            assertEquals("Spectator $i must be BACKGROUND_PASSERBY", FaceSalienceTier.BACKGROUND_PASSERBY, dec.tier)
            assertFalse("Spectator $i must NOT be flagged isPosedGroupMember", dec.isPosedGroupMember)
        }

        // Control: a genuine dark-room/altar posed group with larger foreground-depth faces (relW=0.055,
        // dep=0.55) MUST still classify as COHERENT_GROUP / PRIMARY_SUBJECT even if saliency is low!
        val posedGroup = (0 until 8).map { i ->
            val left = 0.10f + i * 0.10f
            FaceSalienceInput(
                index = i,
                box = FaceBox(left, 0.32f, left + 0.055f, 0.40f),
                sharpnessScore = 22f,
                edgeAcuityScore = 32f,
                absEulerY = 8f,
                aiSubjectSaliency = 0.05f,
                maskForegroundFraction = 0.20f,
                aiDepthScore = 0.55f,
                sceneForegroundDepth = 0.65f,
                scenePersonCount = 8,
                matchedPersonHeight = 0.45f,
                yoloPersonScore = 0.85f,
                rawFeatureNorm = 22.0f
            )
        }
        val groupDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(posedGroup)
        assertEquals(PhotoSceneType.COHERENT_GROUP, groupDecisions[0]?.sceneType)
        assertTrue(groupDecisions.values.all { it.tier == FaceSalienceTier.PRIMARY_SUBJECT })
    }

    @Test
    fun scenario31_unclusteredBackgroundMaskedPromptRejectsSingleNoisyPrototypeFluke() {
        val t0 = 1_540_196_534_000L
        val coreVec = arcVec(0 to 1.0f)
        val noisyProtoVec = arcVec(1 to 1.0f)
        val jesse = ClusterCandidate(
            personId = "p_jesse",
            centroid = coreVec,
            sampleCount = 8,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(coreVec, FaceAgeBand.STANDARD, t0, t0, sampleCount = 7),
                FaceClusteringEngine.FacePrototype(noisyProtoVec, FaceAgeBand.STANDARD, t0, t0, sampleCount = 1)
            ),
            photoIds = setOf("j1", "j2", "j3", "j4", "j5", "j6", "j7", "j8")
        )

        // Exact IMG_20181022_102214.jpg false non-face blob: centroidSim = -0.0020, bestProtoSim = 0.4175
        val fakeBlobEmb = arcVec(
            0 to -0.0020f,
            1 to 0.4175f,
            2 to sqrt(1f - 0.0020f * 0.0020f - 0.4175f * 0.4175f)
        )
        val fakeMaskedCandidate = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "local_5780_bg_masked_18",
            itemId = "local_5780",
            sourcePersonId = "",
            embedding = fakeBlobEmb,
            qualityScore = 0.4047f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = t0,
            bboxLeft = 0.034f,
            bboxTop = 0.146f,
            bboxRight = 0.059f,
            bboxBottom = 0.190f
        )
        val blocked = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = jesse,
            allClusters = listOf(jesse),
            candidateFaces = listOf(fakeMaskedCandidate)
        )
        assertTrue(
            "Single noisy prototype fluke (centroidSim=-0.002, protoSim=0.4175) must NEVER prompt",
            blocked.isEmpty()
        )

        // Genuine borderline match with real centroid agreement (centroidSim = 0.34, protoSim = 0.43) MUST still prompt!
        val realMatchEmb = arcVec(
            0 to 0.34f,
            1 to 0.43f,
            3 to sqrt(1f - 0.34f * 0.34f - 0.43f * 0.43f)
        )
        val realCandidate = fakeMaskedCandidate.copy(
            faceId = "real_photo_bg_masked_1",
            itemId = "real_photo",
            embedding = realMatchEmb
        )
        val surfaced = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = jesse,
            allClusters = listOf(jesse),
            candidateFaces = listOf(realCandidate)
        )
        assertEquals("Genuine borderline match with real centroid agreement must still surface", 1, surfaced.size)
    }

    @Test
    fun scenario32_qwenNeverRescuesPass1AnonymousCrowdBystanderIntoNewUnnamedCluster() {
        // Reproduces 20221126_101215.jpg ("bystander lady" behind Sinterklaas): Pass-1 already
        // classified her as `_bg_crowd_` (`beforePrimary = false`), even when 6-way softmax
        // `isCrowdOrPosterScene` happens to be false and SRS+Qwen both score high.
        val bystanderLady = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 1,
            somNumber = 2,
            faceId = null,
            bgFaceId = "local_3968_bg_crowd_1",
            left = 0.76f,
            top = 0.19f,
            right = 0.84f,
            bottom = 0.27f,
            gate = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = false,
            relW = 0.0746f,
            aiDepth = 0.42f,
            aiSaliency = 0.98f,
            matchedPersonHeight = 0.58f,
            sharpness = 26.4f,
            absEulerY = 17.9f,
            setTransformerProb = 0.933f
        )
        // Unknown 1-time crowd spectator -> MUST stay KEEP (never spawn brand-new 1-photo cluster!)
        val unknownDecision = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.residualRoleDecision(
            face = bystanderLady,
            allFaces = listOf(bystanderLady),
            scenePersonCount = 9,
            probability = 0.95f,
            seededFromLibrary = false,
            galleryPrior = null,
            hasRealLogprobs = true,
            isCrowdOrPosterScene = false,
            isAlreadyPlattCalibrated = true
        )
        assertEquals(
            "Unknown 1-time Pass-1 _bg_crowd_ spectator must NEVER be rescued into a new cluster",
            com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            unknownDecision
        )

        // Focused rescue request must also exclude `_bg_crowd_` faces
        val payload = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "local_3968",
            totalFaces = 2,
            scenePersonCount = 9,
            hasNoFg = false,
            posterCue = false,
            faces = listOf(
                bystanderLady.copy(faceIndex = 0, somNumber = 1, beforePrimary = true, bgFaceId = null, faceId = "f0"),
                bystanderLady.copy(gate = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B.name)
            )
        )
        assertNull(
            "focusedRequest must not blindly rescue _bg_crowd_ bystanders",
            com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.focusedRequest(payload, mapOf(1 to 0.95f))
        )

        // Named/known recurring person caught in a crowd photo CAN still be rescued into their known profile!
        val knownDecision = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.residualRoleDecision(
            face = bystanderLady,
            allFaces = listOf(bystanderLady),
            scenePersonCount = 9,
            probability = 0.95f,
            seededFromLibrary = false,
            galleryPrior = com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.FaceGalleryPrior(
                isNamedOrFavorite = true,
                knownPhotoCount = 12
            ),
            hasRealLogprobs = true,
            isCrowdOrPosterScene = true,
            isAlreadyPlattCalibrated = true
        )
        assertEquals(
            "Named/known person in a crowd photo can still be rescued into their known cluster",
            com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY,
            knownDecision
        )
    }

    @Test
    fun scenario33_cleanSmallGroupPaintingSideProfilesSpawnSinglePhotoProfiles() {
        // Reproduces IMG_20261211_122448.jpg: blond guy painting a wooden box with Sara in a
        // 2-person indoor room (yaw=59.9°, relW=0.0611, norm=21.0, juryReal=0.95, yolo=0.95,
        // matchedPersonHeight=0.31, roleProb=0.22..0.44, wouldShowInViewer=true, fresh rebuild).
        assertTrue(
            "Blond guy painting with Sara must spawn a Single-photo profile instead of 'Tap to tag'",
            SmartRecognitionManager.shouldSpawnSmallGroupSinglePhotoCluster(
                smallGroupForegroundCount = 2,
                isVideo = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                isBackgroundPasserby = false,
                isDistantBystander = false,
                isMaskedOrHeavilyOccluded = false,
                isDepictedIdentityOnly = false,
                isUnclearBlurryOnly = false,
                confirmedFace = true,
                hasEmbedding = true,
                absEulerY = 59.9f,
                relWidth = 0.0611f,
                maxForegroundRelWidth = 0.0611f,
                quality = 0.5383f,
                rawFeatureNorm = 21.0f,
                juryRealHumanProb = 0.95f,
                roleProb = 0.219f,
                isManualUserRescan = false,
                wouldShowInViewer = true,
                totalPhotoFaceCount = 2,
                scenePersonCount = 2,
                hasKnownPersonInPhoto = false,
                isAnonymousCrowdSceneCue = false,
                yoloPersonScore = 0.95f,
                matchedPersonHeight = 0.31f
            )
        )
        // Reproduces IMG_20261211_122455.jpg: Sara close-up painting (1 face, 2 YOLO people,
        // yaw=60.7°, relW=0.0747, norm=17.0, juryReal=0.91, yolo=0.95, matchedPersonHeight=0.71).
        assertTrue(
            "Sara painting close-up (1 face, yaw=60.7°, pH=0.71) must spawn a Single-photo profile",
            SmartRecognitionManager.shouldSpawnSmallGroupSinglePhotoCluster(
                smallGroupForegroundCount = 1,
                isVideo = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                isBackgroundPasserby = false,
                isDistantBystander = false,
                isMaskedOrHeavilyOccluded = false,
                isDepictedIdentityOnly = false,
                isUnclearBlurryOnly = false,
                confirmedFace = true,
                hasEmbedding = true,
                absEulerY = 60.7f,
                relWidth = 0.0747f,
                maxForegroundRelWidth = 0.0747f,
                quality = 0.590f,
                rawFeatureNorm = 17.0f,
                juryRealHumanProb = 0.91f,
                roleProb = 0.106f,
                isManualUserRescan = false,
                wouldShowInViewer = true,
                totalPhotoFaceCount = 1,
                scenePersonCount = 2,
                hasKnownPersonInPhoto = false,
                isAnonymousCrowdSceneCue = false,
                yoloPersonScore = 0.95f,
                matchedPersonHeight = 0.71f
            )
        )
        // Control: same geometry inside a 6-person crowd or anonymous crowd cue MUST stay blocked!
        assertFalse(
            "4+ person crowd side profile must stay blocked",
            SmartRecognitionManager.shouldSpawnSmallGroupSinglePhotoCluster(
                smallGroupForegroundCount = 2,
                isVideo = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                isBackgroundPasserby = false,
                isDistantBystander = false,
                isMaskedOrHeavilyOccluded = false,
                isDepictedIdentityOnly = false,
                isUnclearBlurryOnly = false,
                confirmedFace = true,
                hasEmbedding = true,
                absEulerY = 59.9f,
                relWidth = 0.0611f,
                maxForegroundRelWidth = 0.0611f,
                quality = 0.5383f,
                rawFeatureNorm = 21.0f,
                juryRealHumanProb = 0.95f,
                roleProb = 0.219f,
                isManualUserRescan = false,
                wouldShowInViewer = true,
                totalPhotoFaceCount = 2,
                scenePersonCount = 6,
                hasKnownPersonInPhoto = false,
                isAnonymousCrowdSceneCue = false,
                yoloPersonScore = 0.95f,
                matchedPersonHeight = 0.31f
            )
        )
    }

    @Test
    fun deepRescanReplacesHiddenOwnersAndUnnamedSamePhotoMultiFaceMergeDumps() {
        val nowMs = 1_730_000_000_000L
        val dumpOwner = PersonClusterEntity(
            personId = "p_lego_dump",
            name = "",
            isFavorite = false,
            isHidden = false,
            centroidBlob = ByteArray(0),
            sampleCount = 1,
            updatedAtEpochMs = nowMs,
            memoryId = "mem_lego_dump"
        )
        val hiddenOwner = PersonClusterEntity(
            personId = "p_hidden",
            name = "bystander lady",
            isFavorite = false,
            isHidden = true,
            centroidBlob = ByteArray(0),
            sampleCount = 1,
            updatedAtEpochMs = nowMs,
            memoryId = "mem_hidden"
        )
        val namedOwner = PersonClusterEntity(
            personId = "p_sara",
            name = "Sara",
            isFavorite = true,
            isHidden = false,
            centroidBlob = ByteArray(0),
            sampleCount = 20,
            updatedAtEpochMs = nowMs,
            memoryId = "mem_sara"
        )
        // 3 auto-detected Lego car bystanders mistakenly combined into 1 unnamed cluster on the same photo
        val dumpFaces = listOf(
            DetectedFaceEntity("local_5780_f0", "local_5780", "p_lego_dump", byteArrayOf(1), 0.10f, 0.08f, 0.13f, 0.13f, 0.5f, null, detectedAtEpochMs = nowMs),
            DetectedFaceEntity("local_5780_f1", "local_5780", "p_lego_dump", byteArrayOf(1), 0.20f, 0.09f, 0.23f, 0.14f, 0.5f, null, detectedAtEpochMs = nowMs),
            DetectedFaceEntity("local_5780_f2", "local_5780", "p_lego_dump", byteArrayOf(1), 0.40f, 0.17f, 0.43f, 0.22f, 0.5f, null, detectedAtEpochMs = nowMs)
        )
        val dumpAnchors = dumpFaces.mapIndexed { idx, f ->
            SavedPersonAnchorEntity(
                anchorId = "anc_dump_$idx",
                memoryId = "mem_lego_dump",
                itemId = f.itemId,
                bboxLeft = f.bboxLeft,
                bboxTop = f.bboxTop,
                bboxRight = f.bboxRight,
                bboxBottom = f.bboxBottom,
                originGroupId = "src_$idx",
                isUserAssigned = true,
                isExcluded = false,
                updatedAtEpochMs = nowMs
            )
        }
        val hiddenFace = DetectedFaceEntity(
            "local_5780_f3", "local_5780", "p_hidden", byteArrayOf(1),
            0.76f, 0.19f, 0.84f, 0.27f, 0.6f, null, detectedAtEpochMs = nowMs
        )
        val hiddenAnchor = SavedPersonAnchorEntity(
            "anc_hidden", "mem_hidden", "local_5780", 0.76f, 0.19f, 0.84f, 0.27f,
            "p_hidden", isUserAssigned = true, isExcluded = false, updatedAtEpochMs = nowMs
        )
        val saraFace = DetectedFaceEntity(
            "local_5780_f4", "local_5780", "p_sara", byteArrayOf(1),
            0.50f, 0.40f, 0.62f, 0.55f, 0.85f, null, detectedAtEpochMs = nowMs
        )
        val saraAnchor = SavedPersonAnchorEntity(
            "anc_sara", "mem_sara", "local_5780", 0.50f, 0.40f, 0.62f, 0.55f,
            "reassigned", isUserAssigned = true, isExcluded = false, updatedAtEpochMs = nowMs
        )

        val plan = SmartRecognitionManager.planDeepRescan(
            faces = dumpFaces + hiddenFace + saraFace,
            anchors = dumpAnchors + hiddenAnchor + saraAnchor,
            owners = listOf(dumpOwner, hiddenOwner, namedOwner),
            preserveExisting = false
        )
        assertEquals(
            "All unnamed same-photo merge-dump faces and hidden-owner faces must be replaceable on manual Rescan",
            setOf("local_5780_f0", "local_5780_f1", "local_5780_f2", "local_5780_f3"),
            plan.replaceable.map { it.faceId }.toSet()
        )
        assertEquals(
            "Genuine visible user-assigned face on named Sara must stay preserved",
            setOf("p_sara"),
            plan.personIds
        )
        assertEquals(1, plan.activeHumanCount)
    }

    @Test
    fun roleTieBreakerNeverRescuesUnknownStrangerInAnonymousCrowdDespiteEyeContact() {
        // Exact telemetry from 20221126_101215.jpg seq 65: unnamed curly-bun bystander (comp=0.00)
        // in an anonymous parade crowd glancing at the camera (gaze=0.67, yaw=7.5, norm=25.1).
        val strangerInParade = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.250f, 0.152f, 0.315f, 0.225f),
            sharpnessScore = 20.6f,
            edgeAcuityScore = 42.2f,
            matchedPersonHeight = 0.46f,
            absEulerY = 7.5f,
            aiSubjectSaliency = 0.96f,
            aiDepthScore = 0.31f,
            scenePersonCount = 9,
            yoloPersonScore = 0.80f,
            rawFeatureNorm = 25.1f,
            cameraEyeContactScore = 0.67f,
            torsoEngagementScore = 1.00f,
            knownCompanionPrior = 0.00f
        )
        val crowdDecision = FaceClusteringEngine.FaceSalienceDecision(
            tier = FaceSalienceTier.BACKGROUND_PASSERBY,
            isDistantBystander = true,
            isAnonymousCrowd = true,
            isPosedGroupMember = false,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertFalse(
            "Unknown stranger in anonymous parade crowd must NEVER be rescued by ROLE_TIEBREAKER",
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(
                strangerInParade,
                crowdDecision,
                maxPhotoRelWidth = 0.083f
            )
        )
        assertEquals(
            FaceClusteringEngine.SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = strangerInParade,
                decision = crowdDecision,
                maxPhotoRelWidth = 0.083f,
                roleMargin = 0.015f
            )
        )
        // Control: an actual known companion (knownCompanionPrior >= 0.75) making frontal eye contact CAN rescue!
        val knownFriendInParade = strangerInParade.copy(knownCompanionPrior = 0.95f)
        assertTrue(
            "Known companion making frontal eye contact in a parade stays eligible for rescue",
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(
                knownFriendInParade,
                crowdDecision,
                maxPhotoRelWidth = 0.083f
            )
        )
    }

    @Test
    fun singlePhotoUnnamedUserMergedDumpNeverQualifiesAsRecurringOrEstablishedForBgPromotion() {
        val onePhotoUnnamedDump = ClusterCandidate(
            personId = "person_8f46ae1e-af3",
            isNamed = false,
            isFavorite = false,
            isUserMerged = true,
            centroid = arcVec(0 to 1f),
            sampleCount = 1,
            photoIds = setOf("local_5780"),
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        assertFalse(
            "1-photo unnamed user-merged same-photo dump must NOT promote background bystanders",
            FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(onePhotoUnnamedDump)
        )
        assertFalse(
            "1-photo unnamed user-merged dump must NOT satisfy isEstablishedKnownHuman",
            FaceClusteringEngine.isEstablishedKnownHuman(onePhotoUnnamedDump)
        )
        assertFalse(
            "1-photo unnamed user-merged dump must NOT promote _bg_crowd_ sightings",
            SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("local_5779_bg_crowd_0", onePhotoUnnamedDump)
        )

        // Control: 2-photo unnamed user-merged person OR 1-photo named person DOES qualify!
        val twoPhotoMerged = onePhotoUnnamedDump.copy(sampleCount = 2, photoIds = setOf("p1", "p2"))
        val onePhotoNamed = onePhotoUnnamedDump.copy(isNamed = true)
        assertTrue(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(twoPhotoMerged))
        assertTrue(FaceClusteringEngine.isEstablishedKnownHuman(twoPhotoMerged))
        assertTrue(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(onePhotoNamed))
        assertTrue(FaceClusteringEngine.isEstablishedKnownHuman(onePhotoNamed))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("local_3963_bg_masked_4", onePhotoNamed))
    }

    @Test
    fun paintingPhoto_saraSideProfileAndBlondBoyCompanionBothDetectedAndSurviveConsolidation() {
        // 1. Sara's ~60 deg side-profile (0.7336 AdaFace IR101 cosine) MUST attach to her unnamed
        //    1-photo singleton cluster (no longer blocked by candidate.sampleCount >= 2!), while
        //    a weak 0.50 side-profile still stays blocked on unnamed singletons.
        val saraVec = arcVec(0 to 0.90f, 1 to 0.43589f)
        val saraProfileVec = arcVec(0 to 0.99f, 1 to 0.14107f) // cos ~= 0.95 > 0.62
        val weakProfileVec = arcVec(0 to 0.52f, 2 to 0.85417f) // cos ~= 0.47 < 0.62
        val saraSingleton = ClusterCandidate(
            personId = "person_sara_1",
            isNamed = false,
            isFavorite = false,
            centroid = saraVec,
            sampleCount = 1,
            photoIds = setOf("other_photo_1"),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            embeddingModelVersion = 4
        )
        val strongSideFace = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 1,
            embedding = saraProfileVec,
            qualityScore = 0.45f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 1_798_650_000_000L,
            isSideProfileOnly = true,
            isBackgroundPasserby = false,
            allowStrongUnnamedSingleton = true
        )
        val assigned = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(strongSideFace),
            candidates = listOf(saraSingleton)
        )
        assertEquals(
            "Unmistakable non-passerby side-profile (>=0.62) must link to unnamed 1-photo singleton",
            "person_sara_1",
            assigned[1]?.personId
        )
        val weakAssigned = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(strongSideFace.copy(embedding = weakProfileVec)),
            candidates = listOf(saraSingleton)
        )
        assertTrue(
            "Borderline side-profile (<0.62) must still NOT attach to unnamed 1-photo singleton",
            weakAssigned.isEmpty()
        )

        // 2. Even with 0 other photos in the library, Sara's full-body foreground painting profile
        //    (relW=0.0445, pH=0.56, yolo=0.93, norm=16.9, real=0.95, scenePersons=2) must NOT be
        //    suppressed by suppressUnlinkedStrangerBox and MUST spawn a small-group single-photo profile.
        val saraShown = SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
            hasAssignedPerson = false,
            isVideo = false,
            isDistantBystander = false,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD,
            isViewerOnlyRecovery = true,
            isBackgroundPasserby = false,
            confirmedFace = true,
            isSideProfileOnly = true,
            isUnclearBlurryOnly = false,
            aiSubjectSaliency = 0.03f,
            aiDepthScore = 0.13f,
            isDepictedIdentityOnly = false,
            isNonCameraClutterPhoto = false,
            isPrintedPortraitLayout = false,
            yoloPersonScore = 0.93f,
            relWidth = 0.0445f,
            absEulerY = 59.8f,
            isDegradedNoDrift = true,
            rawFeatureNorm = 16.9f,
            scrfdConfidence = 0.784f,
            juryRealHumanProb = 0.908f,
            roleProb = 0.59f,
            scenePersonCount = 2,
            isAnonymousCrowdSceneCue = false,
            isForegroundProfileRecovery = true
        )
        assertTrue("Full-body painting profile in 2-person non-crowd scene must stay visible", saraShown)
        assertTrue(
            "Full-body painting profile in 2-person non-crowd scene must spawn single-photo profile",
            SmartRecognitionManager.shouldSpawnSmallGroupSinglePhotoCluster(
                smallGroupForegroundCount = 2,
                isVideo = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                isBackgroundPasserby = false,
                isDistantBystander = false,
                isMaskedOrHeavilyOccluded = false,
                isDepictedIdentityOnly = false,
                isUnclearBlurryOnly = false,
                confirmedFace = true,
                hasEmbedding = true,
                absEulerY = 59.8f,
                relWidth = 0.0445f,
                maxForegroundRelWidth = 0.0611f,
                quality = 0.451f,
                rawFeatureNorm = 16.9f,
                juryRealHumanProb = 0.908f,
                roleProb = 0.59f,
                wouldShowInViewer = saraShown,
                totalPhotoFaceCount = 2,
                scenePersonCount = 2,
                hasKnownPersonInPhoto = false,
                isAnonymousCrowdSceneCue = false,
                yoloPersonScore = 0.93f,
                matchedPersonHeight = 0.56f
            )
        )
        // Control: distant small bystander (pH=0.18, scenePersons=6) still stays strictly blocked!
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = PhotoSceneType.STANDARD_OR_CROWD,
                isViewerOnlyRecovery = true,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = true,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.03f,
                aiDepthScore = 0.13f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                yoloPersonScore = 0.70f,
                relWidth = 0.0445f,
                absEulerY = 59.8f,
                isDegradedNoDrift = true,
                rawFeatureNorm = 16.9f,
                scrfdConfidence = 0.784f,
                juryRealHumanProb = 0.908f,
                roleProb = 0.59f,
                scenePersonCount = 6,
                isAnonymousCrowdSceneCue = true,
                isForegroundProfileRecovery = false
            )
        )

        // 3. Blond boy (NEW_CLUSTER_SMALL_GROUP, isDegradedNoDrift=true, roleProb=0.435,
        //    relW=0.0611, quality=0.5383, deep torso descriptor) in 2-person non-crowd photo
        //    with recurring Sara MUST survive demoteUncorroboratedSingleShotBystanders!
        val deepTorso = FloatArray(FaceClusteringEngine.DEEP_TORSO_COMBINED_DIM) { i -> if (i == 0 || i == 32) 1f else 0.05f }
        val deepTorsoBlob = FaceClusteringEngine.encodeTorsoDescriptor(deepTorso)
        val blondBoyCandidate = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "person_blond_boy",
            faceId = "local_22135_f0",
            itemId = "local_22135",
            embedding = arcVec(3 to 1f),
            bboxLeft = 0.235f,
            bboxTop = 0.402f,
            bboxRight = 0.296f,
            bboxBottom = 0.455f,
            qualityScore = 0.5383f,
            torsoBlob = deepTorsoBlob,
            photoActiveFaceCount = 2,
            isCrowdOrStageOrVenueScene = false,
            isDegradedNoDrift = true,
            photoMaxFaceRelWidth = 0.0611f,
            roleProb = 0.4350f,
            hasKnownCoOccurringPerson = true
        )
        val paradeStranger = blondBoyCandidate.copy(
            personId = "person_parade_stranger",
            isCrowdOrStageOrVenueScene = true,
            hasKnownCoOccurringPerson = false
        )
        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(blondBoyCandidate, paradeStranger),
            referenceEmbeddings = listOf(arcVec(3 to 1f), arcVec(4 to 1f)),
            totalIndexedPhotos = 100
        )
        assertFalse(
            "Foreground painting companion with known co-occurring person + deep torso must NOT be demoted",
            demoted.any { it.personId == "person_blond_boy" }
        )
        assertTrue(
            "Crowd/parade stranger must STILL be demoted",
            demoted.any { it.personId == "person_parade_stranger" }
        )
    }

    @Test
    fun giantSoloSelfie_emitsZeroWastedHeadTilesAndSnapdragonSM8975Recognized() {
        // Real solo selfie geometry from phone rebuild (20250826_154356.jpg / 20250826_154414.jpg):
        // shoulders span [0.00..1.00], giant face fills [0.08..0.73, 0.14..0.77] (or [0.00..0.77, 0.02..0.95]).
        val selfiePerson = SemanticSegmentationEngine.ScenePerson(
            box = FaceBox(0.00f, 0.00f, 1.00f, 1.00f),
            score = 0.96f
        )
        val centeredSelfieFace = FaceBox(0.086f, 0.139f, 0.733f, 0.768f)
        val tilesCentered = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(selfiePerson),
            existingFaceBoxes = listOf(centeredSelfieFace),
            imageWidth = 1440,
            imageHeight = 1920,
            maxTiles = 6
        )
        assertTrue(
            "Giant matched solo selfie must NOT generate wasted outer-border/couple HEAD_TILES: $tilesCentered",
            tilesCentered.isEmpty()
        )
        val giantLowerSelfieFace = FaceBox(0.001f, 0.017f, 0.775f, 0.948f)
        val tilesGiant = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(selfiePerson),
            existingFaceBoxes = listOf(giantLowerSelfieFace),
            imageWidth = 1440,
            imageHeight = 1920,
            maxTiles = 6
        )
        assertTrue(
            "Giant close-up solo selfie with centerY ~0.48 must match its own person and emit 0 HEAD_TILES: $tilesGiant",
            tilesGiant.isEmpty()
        )
        // Verify Qualcomm Snapdragon 8 Elite Gen 6 (SM8975 / platform 'art') detection & WebGPU speed gate
        assertTrue(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "QTI",
                hardware = "qcom",
                board = "art",
                supportedAbis = arrayOf("arm64-v8a")
            )
        )
        assertTrue(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(
                cpuMs = 150.0,
                accelMs = 18.0
            )
        )
        assertFalse(
            "Slower WebGPU (210ms vs 150ms CPU) must be rejected cleanly",
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(
                cpuMs = 150.0,
                accelMs = 210.0
            )
        )
    }
}
