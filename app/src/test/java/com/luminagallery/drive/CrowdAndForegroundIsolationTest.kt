package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
}
