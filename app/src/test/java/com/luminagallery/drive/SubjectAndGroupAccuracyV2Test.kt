package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.BackgroundMemorySighting
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.RecognitionRecovery
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SubjectAndGroupAccuracyV2Test {

    private fun box(cx: Float, cy: Float, w: Float, h: Float = w * 1.25f) =
        PersonMemoryEngine.FaceBox(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f)

    @Test
    fun profileGazeCapSuppressesExtremeSideProfileCollapse() {
        val (profile65, _) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 10f,
            gazePitchDeg = 2f,
            centerX = 0.68f,
            centerY = 0.62f,
            eyeOpenProb = -1f,
            absHeadYawDeg = 65f
        )
        assertTrue("Expected 65° side profile gaze capped <= 0.14, got $profile65", profile65 <= 0.14f)

        val (mid48, _) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 0f,
            gazePitchDeg = 0f,
            centerX = 0.50f,
            centerY = 0.50f,
            eyeOpenProb = -1f,
            absHeadYawDeg = 48f
        )
        assertTrue("Expected 48° head yaw smoothly capped < 0.38, got $mid48", mid48 in 0.14f..0.38f)

        val (frontal, _) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 0f,
            gazePitchDeg = 0f,
            centerX = 0.50f,
            centerY = 0.50f,
            eyeOpenProb = -1f,
            absHeadYawDeg = 5f
        )
        assertTrue("Frontal gaze must remain uncapped (~1.0), got $frontal", frontal > 0.95f)
    }

    @Test
    fun backRowPosedGroupMemberWithStrongEyeContactIsKept() {
        val faces = listOf(
            FaceSalienceInput(0, box(0.19f, 0.32f, 0.064f), 23f, absEulerY = 12f, aiSubjectSaliency = 0.03f, aiDepthScore = 0.69f, matchedPersonHeight = 0.74f, yoloPersonScore = 0.95f, rawFeatureNorm = 25.3f, scenePersonCount = 10, cameraEyeContactScore = 0.56f),
            FaceSalienceInput(1, box(0.25f, 0.28f, 0.040f), 16.4f, absEulerY = 4.9f, aiSubjectSaliency = 0.01f, aiDepthScore = 0.21f, matchedPersonHeight = 0.17f, yoloPersonScore = 0.95f, rawFeatureNorm = 22.8f, scenePersonCount = 10, cameraEyeContactScore = 0.993f),
            FaceSalienceInput(2, box(0.32f, 0.35f, 0.046f), 20.3f, absEulerY = 9.4f, aiSubjectSaliency = 0.15f, aiDepthScore = 0.50f, matchedPersonHeight = 0.23f, yoloPersonScore = 0.95f, rawFeatureNorm = 23.2f, scenePersonCount = 10, cameraEyeContactScore = 0.73f),
            FaceSalienceInput(3, box(0.38f, 0.45f, 0.053f), 17.8f, absEulerY = 11.9f, aiSubjectSaliency = 0.91f, aiDepthScore = 0.78f, matchedPersonHeight = 0.61f, yoloPersonScore = 0.90f, rawFeatureNorm = 25.7f, scenePersonCount = 10, cameraEyeContactScore = 0.81f),
            FaceSalienceInput(6, box(0.53f, 0.35f, 0.048f), 29.6f, absEulerY = 3.7f, aiSubjectSaliency = 0.03f, aiDepthScore = 0.58f, matchedPersonHeight = 0.71f, yoloPersonScore = 0.90f, rawFeatureNorm = 22.3f, scenePersonCount = 10, cameraEyeContactScore = 0.99f),
            FaceSalienceInput(7, box(0.63f, 0.32f, 0.045f), 22.5f, absEulerY = 5.3f, aiSubjectSaliency = 0.68f, aiDepthScore = 0.48f, matchedPersonHeight = 0.67f, yoloPersonScore = 0.90f, rawFeatureNorm = 23.5f, scenePersonCount = 10, cameraEyeContactScore = 0.82f),
            FaceSalienceInput(9, box(0.83f, 0.23f, 0.062f), 28.6f, absEulerY = 9.2f, aiSubjectSaliency = 0.96f, aiDepthScore = 0.64f, matchedPersonHeight = 0.83f, yoloPersonScore = 0.95f, rawFeatureNorm = 21.8f, scenePersonCount = 10, cameraEyeContactScore = 0.11f)
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[1]?.tier)
        assertFalse(decisions[1]?.isDistantBystander ?: true)
    }

    @Test
    fun adjacentBokehOffCameraSelfiePhotobomberIsRejected() {
        val faces = listOf(
            FaceSalienceInput(0, box(0.27f, 0.35f, 0.533f), 31.9f, absEulerY = 21.5f, aiSubjectSaliency = 0.70f, aiDepthScore = 0.96f, matchedPersonHeight = 0.98f, yoloPersonScore = 0.88f, rawFeatureNorm = 18.4f, scenePersonCount = 7, cameraEyeContactScore = 0.73f, smilingProb = 0.85f),
            FaceSalienceInput(1, box(0.34f, 0.59f, 0.129f), 45.4f, absEulerY = 7.6f, aiSubjectSaliency = 0.60f, aiDepthScore = 0.61f, matchedPersonHeight = 0.56f, yoloPersonScore = 0.93f, rawFeatureNorm = 18.9f, scenePersonCount = 7, cameraEyeContactScore = 0.90f, smilingProb = 0.92f),
            FaceSalienceInput(2, box(0.51f, 0.72f, 0.210f), 31.6f, absEulerY = 11.8f, aiSubjectSaliency = 0.88f, aiDepthScore = 0.58f, matchedPersonHeight = 0.54f, yoloPersonScore = 0.93f, rawFeatureNorm = 22.8f, scenePersonCount = 7, cameraEyeContactScore = 0.87f, smilingProb = 0.96f),
            FaceSalienceInput(6, box(0.67f, 0.61f, 0.077f), 26.7f, absEulerY = 3.9f, aiSubjectSaliency = 0.58f, aiDepthScore = 0.37f, matchedPersonHeight = 0.54f, yoloPersonScore = 0.93f, rawFeatureNorm = 23.0f, scenePersonCount = 7, cameraEyeContactScore = 0.48f, smilingProb = 0.88f),
            FaceSalienceInput(7, box(0.78f, 0.59f, 0.068f), 17.2f, absEulerY = 27.0f, aiSubjectSaliency = 0.75f, aiDepthScore = 0.22f, matchedPersonHeight = 0.53f, yoloPersonScore = 0.93f, rawFeatureNorm = 22.3f, scenePersonCount = 7, cameraEyeContactScore = 0.062f, smilingProb = 0.05f)
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[0]?.tier)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[1]?.tier)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[2]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions[7]?.tier)
        assertTrue(decisions[7]?.isDistantBystander ?: false)
    }

    @Test
    fun darkNightlifeBarDropsPeripheralAndProfileBystandersButKeepsCentralSubjects() {
        val faces = listOf(
            FaceSalienceInput(2, box(0.26f, 0.60f, 0.056f), 25.1f, absEulerY = 10.5f, aiSubjectSaliency = 0.13f, aiDepthScore = 0.38f, matchedPersonHeight = 0.40f, yoloPersonScore = 0.93f, rawFeatureNorm = 21.6f, scenePersonCount = 11, cameraEyeContactScore = 0.907f, isDarkNightlifeBarScene = true),
            FaceSalienceInput(3, box(0.43f, 0.45f, 0.050f), 26.9f, absEulerY = 1.5f, aiSubjectSaliency = 0.13f, aiDepthScore = 0.29f, matchedPersonHeight = 0.70f, yoloPersonScore = 0.35f, rawFeatureNorm = 21.7f, scenePersonCount = 11, cameraEyeContactScore = 0.046f, isDarkNightlifeBarScene = true),
            FaceSalienceInput(4, box(0.58f, 0.49f, 0.044f), 18.9f, absEulerY = 7.7f, aiSubjectSaliency = 0.01f, aiDepthScore = 0.23f, matchedPersonHeight = 0.74f, yoloPersonScore = 0.60f, rawFeatureNorm = 17.7f, scenePersonCount = 11, cameraEyeContactScore = 0.005f, isDarkNightlifeBarScene = true),
            FaceSalienceInput(5, box(0.68f, 0.62f, 0.068f), 41.4f, absEulerY = 65.0f, aiSubjectSaliency = 0.84f, aiDepthScore = 0.53f, matchedPersonHeight = 0.48f, yoloPersonScore = 0.88f, rawFeatureNorm = 18.7f, scenePersonCount = 11, cameraEyeContactScore = 0.14f, isDarkNightlifeBarScene = true),
            FaceSalienceInput(6, box(0.79f, 0.84f, 0.072f), 22.3f, absEulerY = 65.0f, aiSubjectSaliency = 0.99f, aiDepthScore = 0.81f, matchedPersonHeight = 0.29f, yoloPersonScore = 0.88f, rawFeatureNorm = 17.5f, scenePersonCount = 11, cameraEyeContactScore = 0.14f, isDarkNightlifeBarScene = true),
            FaceSalienceInput(7, box(0.80f, 0.51f, 0.064f), 23.0f, absEulerY = 16.4f, aiSubjectSaliency = 0.97f, aiDepthScore = 0.46f, matchedPersonHeight = 0.36f, yoloPersonScore = 0.88f, rawFeatureNorm = 23.0f, scenePersonCount = 11, cameraEyeContactScore = 0.045f, isDarkNightlifeBarScene = true)
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[2]?.tier)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[3]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions[5]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions[6]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions[7]?.tier)
    }

    @Test
    fun privateIndoorLivingRoomKeepsSmallFamilyMembersAcrossRoom() {
        val faces = listOf(
            FaceSalienceInput(0, box(0.03f, 0.60f, 0.026f), 51f, absEulerY = 21f, aiSubjectSaliency = 0.00f, aiDepthScore = 0.11f, matchedPersonHeight = 0.32f, yoloPersonScore = 0.55f, rawFeatureNorm = 21.7f, scenePersonCount = 15, isPrivateIndoorGatheringScene = true),
            FaceSalienceInput(1, box(0.14f, 0.58f, 0.019f), 88f, absEulerY = 2f, aiSubjectSaliency = 0.00f, aiDepthScore = 0.08f, matchedPersonHeight = 0.32f, yoloPersonScore = 0.86f, rawFeatureNorm = 18.6f, scenePersonCount = 15, isPrivateIndoorGatheringScene = true),
            FaceSalienceInput(2, box(0.44f, 0.83f, 0.050f), 25f, absEulerY = 36f, aiSubjectSaliency = 0.23f, aiDepthScore = 1.00f, matchedPersonHeight = 0.31f, yoloPersonScore = 0.86f, rawFeatureNorm = 13.3f, scenePersonCount = 15, isPrivateIndoorGatheringScene = true),
            FaceSalienceInput(3, box(0.76f, 0.62f, 0.035f), 30f, absEulerY = 51f, aiSubjectSaliency = 0.51f, aiDepthScore = 0.55f, matchedPersonHeight = 0.45f, yoloPersonScore = 0.92f, rawFeatureNorm = 20.3f, scenePersonCount = 15, isPrivateIndoorGatheringScene = true),
            FaceSalienceInput(4, box(0.87f, 0.64f, 0.049f), 20f, absEulerY = 65f, aiSubjectSaliency = 0.72f, aiDepthScore = 0.81f, matchedPersonHeight = 0.45f, yoloPersonScore = 0.92f, rawFeatureNorm = 21.9f, scenePersonCount = 15, isPrivateIndoorGatheringScene = true)
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        for (i in faces.indices) {
            assertEquals("Family member $i must be PRIMARY_SUBJECT in private indoor gathering", FaceSalienceTier.PRIMARY_SUBJECT, decisions[i]?.tier)
            assertEquals(PhotoSceneType.COHERENT_GROUP, decisions[i]?.sceneType)
        }
    }

    @Test
    fun denseSmallFacePosedGroupKeepsEdgeCapAndMildlySoftMembers() {
        val faces = ArrayList<FaceSalienceInput>()
        // 12 dense core kids with depth compressed by foreground chair (0.14..0.22)
        for (i in 0 until 12) {
            val row = i / 6
            val col = i % 6
            faces.add(
                FaceSalienceInput(
                    index = i,
                    box = box(0.28f + col * 0.06f, 0.36f + row * 0.09f, 0.022f),
                    sharpnessScore = 30f,
                    absEulerY = 10f,
                    aiSubjectSaliency = 0.96f,
                    aiDepthScore = 0.16f + row * 0.04f,
                    matchedPersonHeight = 0.22f,
                    yoloPersonScore = 0.80f,
                    rawFeatureNorm = 21.5f,
                    scenePersonCount = 30
                )
            )
        }
        // Outer-left edge girl (glasses)
        faces.add(FaceSalienceInput(12, box(0.204f, 0.430f, 0.021f), 42.4f, absEulerY = 9.5f, aiSubjectSaliency = 0.79f, aiDepthScore = 0.14f, matchedPersonHeight = 0.27f, yoloPersonScore = 0.60f, rawFeatureNorm = 21.3f, scenePersonCount = 30))
        // Top-center cap boy
        faces.add(FaceSalienceInput(13, box(0.561f, 0.322f, 0.016f), 26.1f, absEulerY = 5.6f, aiSubjectSaliency = 0.94f, aiDepthScore = 0.07f, matchedPersonHeight = 0.0f, yoloPersonScore = 0.0f, rawFeatureNorm = 16.4f, scenePersonCount = 30))
        // Mildly motion-soft kneeling front boy
        faces.add(FaceSalienceInput(14, box(0.584f, 0.570f, 0.021f), 12.5f, absEulerY = 17.4f, aiSubjectSaliency = 1.00f, aiDepthScore = 0.18f, matchedPersonHeight = 0.20f, yoloPersonScore = 0.65f, rawFeatureNorm = 17.8f, scenePersonCount = 30))

        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(PhotoSceneType.COHERENT_GROUP, decisions[0]?.sceneType)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[12]?.tier)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[13]?.tier)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[14]?.tier)
    }

    @Test
    fun uniformSoleSubjectSideProfileRowKeepsAllSevenAlphornPlayers() {
        val faces = (0 until 7).map { i ->
            FaceSalienceInput(
                index = i,
                box = box(0.08f + i * 0.134f, 0.34f + (i % 2) * 0.03f, 0.030f),
                sharpnessScore = 18f,
                absEulerY = 65f,
                aiSubjectSaliency = 0.85f,
                aiDepthScore = 0.55f,
                matchedPersonHeight = 0.42f,
                yoloPersonScore = 0.92f,
                rawFeatureNorm = 15.5f,
                scenePersonCount = 7
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        for (i in 0 until 7) {
            assertEquals("Alphorn player $i must be PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, decisions[i]?.tier)
            assertEquals(PhotoSceneType.COHERENT_GROUP, decisions[i]?.sceneType)
        }
    }

    @Test
    fun readableSmallBackgroundFaceAndRecurringDiscoveryWorkDownTo18Permille() {
        val smallFaceBox = box(0.20f, 0.55f, 0.019f, 0.023f)
        assertTrue(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = smallFaceBox,
                sharpnessScore = 14f,
                edgeAcuityScore = 24f,
                verifiedFaceMinSidePx = 22f,
                rawFeatureNorm = 18.6f
            )
        )
        val emb = FloatArray(512) { if (it == 0) 1f else 0f }
        val baseTime = 1_700_000_000_000L
        val sightings = (0 until 3).map { k ->
            BackgroundMemorySighting(
                bgFaceId = "bg_$k",
                itemId = "photo_$k",
                embedding = emb,
                bboxLeft = smallFaceBox.left,
                bboxTop = smallFaceBox.top,
                bboxRight = smallFaceBox.right,
                bboxBottom = smallFaceBox.bottom,
                qualityScore = 0.45f,
                ageBand = FaceAgeBand.STANDARD,
                photoEpochMs = baseTime + k * 3_600_000L
            )
        }
        val discovered = FaceClusteringEngine.discoverRecurringBackgroundClusters(sightings)
        assertEquals("Recurring small bystander across 3 photos must be grouped", 1, discovered.size)
        assertEquals(3, discovered[0].size)
    }

    @Test
    fun darkBarOffCameraBystanderIsBlockedFromRescueAndFlankedBackRowIsNotIsolated() {
        val barBystander = FaceSalienceInput(
            index = 7,
            box = box(0.795f, 0.508f, 0.064f, 0.118f),
            sharpnessScore = 23f,
            absEulerY = 16.4f,
            aiSubjectSaliency = 0.97f,
            aiDepthScore = 0.46f,
            matchedPersonHeight = 0.36f,
            yoloPersonScore = 0.88f,
            rawFeatureNorm = 23.0f,
            scenePersonCount = 11,
            cameraEyeContactScore = 0.045f,
            isDarkNightlifeBarScene = true
        )
        val barDecision = FaceClusteringEngine.FaceSalienceDecision(
            tier = FaceSalienceTier.BACKGROUND_PASSERBY,
            isPosedGroupMember = false,
            isDistantBystander = true,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertFalse(
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(barBystander, barDecision, 0.072f)
        )

        val target = FaceSalienceInput(
            index = 4,
            box = box(0.378f, 0.296f, 0.031f, 0.057f),
            sharpnessScore = 14.9f,
            absEulerY = 4.55f,
            aiSubjectSaliency = 0.23f,
            aiDepthScore = 0.32f,
            matchedPersonHeight = 0.156f,
            yoloPersonScore = 0.80f,
            rawFeatureNorm = 24.2f,
            scenePersonCount = 10
        )
        val groupPeers = listOf(
            target,
            FaceSalienceInput(2, box(0.32f, 0.35f, 0.046f, 0.07f), 20f, absEulerY = 9f, matchedPersonHeight = 0.45f, yoloPersonScore = 0.95f, aiDepthScore = 0.50f),
            FaceSalienceInput(3, box(0.38f, 0.45f, 0.053f, 0.08f), 18f, absEulerY = 12f, matchedPersonHeight = 0.61f, yoloPersonScore = 0.90f, aiDepthScore = 0.78f),
            FaceSalienceInput(5, box(0.44f, 0.35f, 0.039f, 0.06f), 23f, absEulerY = 1f, matchedPersonHeight = 0.45f, yoloPersonScore = 0.90f, aiDepthScore = 0.45f),
            FaceSalienceInput(6, box(0.53f, 0.35f, 0.048f, 0.07f), 30f, absEulerY = 4f, matchedPersonHeight = 0.71f, yoloPersonScore = 0.90f, aiDepthScore = 0.58f)
        )
        assertFalse(RecognitionRecovery.isolatedBackgroundFace(target, groupPeers))
    }

    @Test
    fun denseLargeIndoorGroup_partialSaliency_keepsAllPosedMembers() {
        val faces = ArrayList<FaceSalienceInput>(47)
        for (i in 0 until 47) {
            val row = i / 12
            val col = i % 12
            val isEdgeSalient = i < 8
            val cx = 0.08f + col * 0.075f
            val cy = 0.40f + row * 0.085f
            val w = if (isEdgeSalient) 0.028f else 0.020f
            val h = w * 1.48f
            val yaw = if (i < 42) 6f else 36f
            val norm = when {
                i == 46 -> 11.5f
                i % 3 == 0 -> 19.5f
                else -> 15.8f
            }
            faces.add(
                FaceSalienceInput(
                    index = i,
                    box = box(cx, cy, w, h),
                    sharpnessScore = 22f,
                    absEulerY = yaw,
                    aiSubjectSaliency = if (isEdgeSalient) 0.72f else 0.01f,
                    aiDepthScore = 0.14f + row * 0.09f,
                    matchedPersonHeight = if (isEdgeSalient) 0.36f else 0.18f,
                    yoloPersonScore = if (isEdgeSalient) 0.80f else 0.35f,
                    rawFeatureNorm = norm,
                    scenePersonCount = 20
                )
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(PhotoSceneType.COHERENT_GROUP, decisions[0]?.sceneType)
        val kept = decisions.values.count { it.tier == FaceSalienceTier.PRIMARY_SUBJECT && it.isPosedGroupMember }
        assertTrue("Expected >= 45/47 posed indoor group members kept, got $kept", kept >= 45)
    }

    @Test
    fun denseUnposedLowSaliencyCrowd_doesNotTriggerDenseLargePosedGroup() {
        val faces = (0 until 22).map { i ->
            val row = i / 11
            val col = i % 11
            val w = 0.017f + (i % 3) * 0.004f
            FaceSalienceInput(
                index = i,
                box = box(0.08f + col * 0.08f, 0.38f + row * 0.12f, w, w * 1.45f),
                sharpnessScore = 18f,
                absEulerY = if (i < 12) 15f else 48f,
                aiSubjectSaliency = if (i == 0) 0.35f else 0.04f,
                aiDepthScore = 0.25f + row * 0.08f,
                rawFeatureNorm = 19.0f,
                scenePersonCount = 22
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertTrue(
            "Unposed low-saliency crowd must NOT become COHERENT_GROUP",
            decisions[0]?.sceneType != PhotoSceneType.COHERENT_GROUP
        )
    }

    @Test
    fun dominantPosingCosplayerBesideGiantProp_rescuedWhileBystandersStayDropped() {
        val cosplayer = FaceSalienceInput(
            index = 1,
            box = box(0.33f, 0.48f, 0.051f, 0.046f),
            sharpnessScore = 34f,
            absEulerY = 1.6f,
            aiSubjectSaliency = 0.01f,
            maskForegroundFraction = 0.15f,
            aiDepthScore = 0.42f,
            sceneForegroundDepth = 0.94f,
            matchedPersonHeight = 0.43f,
            yoloPersonScore = 0.77f,
            rawFeatureNorm = 22.6f,
            scenePersonCount = 8,
            cameraEyeContactScore = 0.84f
        )
        val bystanders = listOf(
            FaceSalienceInput(0, box(0.19f, 0.57f, 0.019f, 0.016f), 24f, absEulerY = 5.6f, aiSubjectSaliency = 0.00f, maskForegroundFraction = 0.15f, aiDepthScore = 0.27f, sceneForegroundDepth = 0.94f, matchedPersonHeight = 0.10f, yoloPersonScore = 0.77f, rawFeatureNorm = 17.6f, scenePersonCount = 8, cameraEyeContactScore = 0.16f),
            FaceSalienceInput(2, box(0.82f, 0.45f, 0.012f, 0.012f), 53f, absEulerY = 2.4f, aiSubjectSaliency = 0.01f, maskForegroundFraction = 0.15f, aiDepthScore = 0.05f, sceneForegroundDepth = 0.94f, matchedPersonHeight = 0.11f, yoloPersonScore = 0.73f, rawFeatureNorm = 16.0f, scenePersonCount = 8, cameraEyeContactScore = 0.79f),
            FaceSalienceInput(3, box(0.95f, 0.47f, 0.015f, 0.015f), 33f, absEulerY = 65f, aiSubjectSaliency = 0.00f, maskForegroundFraction = 0.15f, aiDepthScore = 0.00f, sceneForegroundDepth = 0.94f, matchedPersonHeight = 0.08f, yoloPersonScore = 0.65f, rawFeatureNorm = 11.3f, scenePersonCount = 8, cameraEyeContactScore = 0.10f)
        )
        val allFaces = listOf(bystanders[0], cosplayer, bystanders[1], bystanders[2])
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(allFaces)
        assertEquals(PhotoSceneType.NON_FACE_MAIN_SUBJECT, decisions[1]?.sceneType)
        val maxW = allFaces.maxOf { it.box.width }

        assertTrue(FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(cosplayer, decisions[1]!!, maxW))
        assertEquals(
            FaceClusteringEngine.SemanticGroupRoleAction.RESCUE_AS_PRIMARY,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(cosplayer, decisions[1]!!, maxW, 0.016f, allFaces)
        )

        for (b in bystanders) {
            assertFalse(
                "Bystander ${b.index} must NOT be rescue-eligible",
                FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(b, decisions[b.index]!!, maxW)
            )
            assertEquals(
                FaceClusteringEngine.SemanticGroupRoleAction.NONE,
                FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(b, decisions[b.index]!!, maxW, 0.020f, allFaces)
            )
        }

        val offCameraPropFace = cosplayer.copy(cameraEyeContactScore = 0.25f)
        assertFalse(
            "Off-camera face beside non-face prop must NOT be rescue-eligible",
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(offCameraPropFace, decisions[1]!!, maxW)
        )
        val nonDominantPropFace = cosplayer.copy(box = box(0.33f, 0.48f, 0.044f, 0.046f))
        assertFalse(
            "Non-dominant face beside non-face prop must NOT be rescue-eligible",
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(nonDominantPropFace, decisions[1]!!, maxW)
        )
    }
}
