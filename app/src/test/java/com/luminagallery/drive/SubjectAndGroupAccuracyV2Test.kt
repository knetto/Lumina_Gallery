package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.BackgroundMemorySighting
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.RecognitionRecovery
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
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

    @Test
    fun equalSizedDeadAlignedVerticalFramingDuplicateCollapsesAcrossAllStages() {
        val lower = PersonMemoryEngine.FaceBox(0.1346f, 0.6427f, 0.1689f, 0.6972f)
        val upper = PersonMemoryEngine.FaceBox(0.1349f, 0.6296f, 0.1686f, 0.6835f)
        for (sim in listOf(null, 0.42f, 0.46f, 0.85f)) {
            assertTrue(
                "GROUP55 grey-sweatshirt vertical framing duplicate must collapse for sim=$sim",
                SubjectVerificationJury.isSameFaceInPhoto(lower, upper, embeddingSimilarity = sim)
            )
            assertTrue(
                "Symmetric check must collapse for sim=$sim",
                SubjectVerificationJury.isSameFaceInPhoto(upper, lower, embeddingSimilarity = sim)
            )
        }
        assertTrue(
            "Shifted hairline crop with degraded similarity (0.08) must still collapse",
            SubjectVerificationJury.isSameFaceInPhoto(lower, upper, embeddingSimilarity = 0.08f)
        )
        assertFalse(
            "Unrelated low-similarity face must remain separate",
            SubjectVerificationJury.isSameFaceInPhoto(lower, upper, embeddingSimilarity = -0.05f)
        )

        val scrfdCand = FaceEmbeddingEngine.DetectedFaceCandidate(
            left = 215.4f, top = 771.2f, right = 270.2f, bottom = 836.6f,
            eulerY = 0f, eulerZ = 0f, eulerX = 0f,
            leftEye = FaceClusteringEngine.Point2D(232f, 794f),
            rightEye = FaceClusteringEngine.Point2D(254f, 794f),
            nose = FaceClusteringEngine.Point2D(243f, 809f),
            mouthLeft = FaceClusteringEngine.Point2D(234f, 819f),
            mouthRight = FaceClusteringEngine.Point2D(252f, 819f),
            mouthBottom = null,
            leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
            detectedByMlKit = false, scrfdConfidence = 0.91f
        )
        // Same-detector shifted hairline duplicate (real GROUP55 2560px idx=2 vs idx=63:
        // IoU=0.580, cont=0.765, dx=0.012, dy=0.258) with >= 2 landmarks shifted > 20%.
        val shiftedHairlineSameDetector = scrfdCand.copy(
            left = 216.0f, top = 755.5f, right = 270.0f, bottom = 820.2f,
            leftEye = FaceClusteringEngine.Point2D(232f, 777f),
            rightEye = FaceClusteringEngine.Point2D(254f, 777f),
            nose = FaceClusteringEngine.Point2D(243f, 792f),
            mouthLeft = FaceClusteringEngine.Point2D(234f, 802f),
            mouthRight = FaceClusteringEngine.Point2D(252f, 802f),
            detectedByMlKit = false, scrfdConfidence = 0.78f
        )
        assertTrue(
            "Same-detector dead-aligned vertical framing shift must fuse even with >=2 shifted landmarks",
            scrfdCand.canShareFaceLocation(shiftedHairlineSameDetector)
        )
        val mlKitSameEyes = scrfdCand.copy(
            left = 215.8f, top = 755.5f, right = 269.8f, bottom = 820.2f,
            leftEye = FaceClusteringEngine.Point2D(232f, 793f),
            rightEye = FaceClusteringEngine.Point2D(254f, 793f),
            nose = FaceClusteringEngine.Point2D(243f, 824f),
            mouthLeft = null, mouthRight = null,
            mouthBottom = FaceClusteringEngine.Point2D(243f, 834f),
            detectedByMlKit = true, scrfdConfidence = null
        )
        assertTrue(
            "Cross-detector ML Kit vs SCRFD on the exact same eyes must fuse despite nose/mouth schema shift",
            scrfdCand.canShareFaceLocation(mlKitSameEyes)
        )

        val limitedScrfd = scrfdCand.copy(nose = null, mouthLeft = null, mouthRight = null, mouthBottom = null)
        val limitedUpper = mlKitSameEyes.copy(nose = null, mouthLeft = null, mouthRight = null, mouthBottom = null)
        assertTrue(
            "Limited-landmark dead-aligned vertical framing shift must fuse",
            limitedScrfd.canShareFaceLocation(limitedUpper)
        )
    }

    @Test
    fun beRealSidewaysTopEdgeBoyPassesAndBottomGirlHorizontalDuplicateCollapses() {
        // Real BeReal (1451x2000, stored 90° sideways) top-right smiling boy idx=5:
        // box=[0.7325, 0.0067, 0.9931, 0.1185], px=378x223, roll=-102.6° (eyes stacked vertically!)
        val boyValid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 1063f, bboxTop = 13f, bboxRight = 1441f, bboxBottom = 237f,
            imageWidthPx = 1451f, imageHeightPx = 2000f,
            eulerY = 1.2f, eulerX = -18.9f,
            eyeA = FaceClusteringEngine.Point2D(1210f, 55f),
            eyeB = FaceClusteringEngine.Point2D(1208f, 180f),
            nose = FaceClusteringEngine.Point2D(1285f, 118f),
            mouth = FaceClusteringEngine.Point2D(1352f, 118f),
            hasClassification = true,
            minFacePx = 14f,
            isGroupPhoto = true,
            allowPartialForegroundLandmarks = true,
            allowLargeRoll = true,
            allowNeuralProfileGeometry = true
        )
        assertTrue("Sideways top-right BeReal boy (roll=-102.6°) must pass Gate 1", boyValid)

        // Real BeReal bottom foreground girl idx=0:
        // box=[0.1767, 0.7613, 0.8535, 0.9994], px=981x476, roll=-97° (eyes stacked vertically!)
        val girlFullValid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 256f, bboxTop = 1523f, bboxRight = 1238f, bboxBottom = 1999f,
            imageWidthPx = 1451f, imageHeightPx = 2000f,
            eulerY = -6.7f, eulerX = -7.4f,
            eyeA = FaceClusteringEngine.Point2D(590f, 1640f),
            eyeB = FaceClusteringEngine.Point2D(595f, 1920f),
            nose = FaceClusteringEngine.Point2D(720f, 1785f),
            mouth = FaceClusteringEngine.Point2D(860f, 1785f),
            hasClassification = true,
            minFacePx = 14f,
            isGroupPhoto = true,
            allowPartialForegroundLandmarks = true,
            allowLargeRoll = true,
            allowNeuralProfileGeometry = true
        )
        assertTrue("Sideways bottom-edge BeReal girl (roll=-97°) must pass Gate 1", girlFullValid)

        // BeReal white vs blue horizontal framing-shift duplicate on bottom foreground girl
        val whiteBox = PersonMemoryEngine.FaceBox(0.2884f, 0.7577f, 0.5682f, 1.0000f)
        val blueBox = PersonMemoryEngine.FaceBox(0.4043f, 0.7577f, 0.7717f, 1.0000f)
        val idx0Full = PersonMemoryEngine.FaceBox(0.1767f, 0.7613f, 0.8535f, 0.9994f)
        assertTrue(
            "BeReal white vs blue horizontal framing shift must collapse at sim=0.35",
            SubjectVerificationJury.isSameFaceInPhoto(whiteBox, blueBox, embeddingSimilarity = 0.35f)
        )
        assertTrue(
            "BeReal white vs blue horizontal framing shift must collapse at sim=null",
            SubjectVerificationJury.isSameFaceInPhoto(whiteBox, blueBox, embeddingSimilarity = null)
        )
        assertTrue(
            "BeReal idx=6 sub-crop inside idx=0 full box must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(idx0Full, whiteBox, embeddingSimilarity = 0.30f)
        )
        // Distinct side-by-side giant cheeks must stay separate (centerInside == false)
        val leftCheek = PersonMemoryEngine.FaceBox(0.15f, 0.70f, 0.45f, 0.95f)
        val rightCheek = PersonMemoryEngine.FaceBox(0.42f, 0.70f, 0.72f, 0.95f)
        assertFalse(
            "Distinct side-by-side giant faces must stay separate",
            SubjectVerificationJury.isSameFaceInPhoto(leftCheek, rightCheek, embeddingSimilarity = 0.30f)
        )
    }

    @Test
    fun acropolisFarLeftIsolatedOffCameraTouristIsDroppedWhileBenchGroupStays() {
        val faces = listOf(
            FaceSalienceInput(0, box(0.571f, 0.339f, 0.053f, 0.051f), 21.9f, absEulerY = 6.5f, aiSubjectSaliency = 0.98f, aiDepthScore = 0.44f, matchedPersonHeight = 0.38f, yoloPersonScore = 0.93f, rawFeatureNorm = 24.5f, scenePersonCount = 10, cameraEyeContactScore = 0.90f),
            FaceSalienceInput(1, box(0.425f, 0.337f, 0.048f, 0.041f), 15.0f, absEulerY = 5.4f, aiSubjectSaliency = 1.00f, aiDepthScore = 0.37f, matchedPersonHeight = 0.18f, yoloPersonScore = 0.60f, rawFeatureNorm = 24.2f, scenePersonCount = 10, cameraEyeContactScore = 0.92f),
            FaceSalienceInput(2, box(0.366f, 0.352f, 0.050f, 0.046f), 22.7f, absEulerY = 6.4f, aiSubjectSaliency = 0.99f, aiDepthScore = 0.37f, matchedPersonHeight = 0.37f, yoloPersonScore = 0.92f, rawFeatureNorm = 25.0f, scenePersonCount = 10, cameraEyeContactScore = 0.91f),
            FaceSalienceInput(3, box(0.487f, 0.351f, 0.046f, 0.043f), 18.7f, absEulerY = 8.6f, aiSubjectSaliency = 1.00f, aiDepthScore = 0.39f, matchedPersonHeight = 0.32f, yoloPersonScore = 0.84f, rawFeatureNorm = 26.7f, scenePersonCount = 10, cameraEyeContactScore = 0.93f),
            FaceSalienceInput(4, box(0.958f, 0.153f, 0.031f, 0.031f), 11.2f, absEulerY = 45.3f, aiSubjectSaliency = 0.00f, aiDepthScore = 0.17f, matchedPersonHeight = 0.27f, yoloPersonScore = 0.93f, rawFeatureNorm = 23.6f, scenePersonCount = 10, cameraEyeContactScore = 0.05f),
            FaceSalienceInput(5, box(0.035f, 0.282f, 0.037f, 0.039f), 16.1f, absEulerY = 54.2f, aiSubjectSaliency = 0.35f, aiDepthScore = 0.35f, matchedPersonHeight = 0.42f, yoloPersonScore = 0.86f, rawFeatureNorm = 24.0f, scenePersonCount = 10, cameraEyeContactScore = 0.08f)
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        for (idx in 0..3) {
            assertEquals(
                "Bench subject $idx must stay PRIMARY_SUBJECT",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
                decisions[idx]?.tier
            )
        }
        for (idx in listOf(4, 5)) {
            assertEquals(
                "Isolated edge tourist $idx must be BACKGROUND_PASSERBY",
                FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
                decisions[idx]?.tier
            )
            assertTrue(
                "Isolated edge tourist $idx must be marked isDistantBystander=true",
                decisions[idx]?.isDistantBystander == true
            )
        }
        assertFalse(
            "shouldShowForegroundSubjectProfile must respect isDistantBystander=true",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 54.2f,
                relWidth = 0.042f,
                minSidePx = 56f,
                scrfdConfidence = 0.89f,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.42f,
                juryRealHumanProb = 0.92f,
                aiSubjectSaliency = 0.35f,
                aiDepthScore = 0.35f,
                rawFeatureNorm = 24.0f,
                sharpnessScore = 16.1f,
                edgeAcuityScore = 47.9f,
                scenePersonCount = 3,
                isBackgroundPasserby = true,
                isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false,
                isFlagshipR50OrR100 = true,
                isDistantBystander = true
            )
        )
    }

    @Test
    fun stackedDistinctBackRowHeadsRemainSeparateFromVerticalDuplicateFix() {
        // Distinct vertically stacked back-row head (IoU=0.538, cont=0.700, offsetY=0.300)
        val front = PersonMemoryEngine.FaceBox(0.300f, 0.300f, 0.400f, 0.400f)
        val back = PersonMemoryEngine.FaceBox(0.300f, 0.270f, 0.400f, 0.370f)
        assertFalse(
            "Stacked distinct back-row head must stay separate in isSameFaceInPhoto at sim=0.47",
            SubjectVerificationJury.isSameFaceInPhoto(front, back, embeddingSimilarity = 0.47f)
        )

        val frontCand = FaceEmbeddingEngine.DetectedFaceCandidate(
            left = 300f, top = 300f, right = 400f, bottom = 400f,
            eulerY = 0f, eulerZ = 0f, eulerX = 0f,
            leftEye = FaceClusteringEngine.Point2D(330f, 335f),
            rightEye = FaceClusteringEngine.Point2D(370f, 335f),
            nose = FaceClusteringEngine.Point2D(350f, 355f),
            mouthLeft = FaceClusteringEngine.Point2D(335f, 378f),
            mouthRight = FaceClusteringEngine.Point2D(365f, 378f),
            mouthBottom = null,
            leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
            detectedByMlKit = false, scrfdConfidence = 0.94f
        )
        val backCand = frontCand.copy(
            top = 270f, bottom = 370f,
            leftEye = FaceClusteringEngine.Point2D(330f, 305f),
            rightEye = FaceClusteringEngine.Point2D(370f, 305f),
            nose = FaceClusteringEngine.Point2D(350f, 325f),
            mouthLeft = FaceClusteringEngine.Point2D(335f, 348f),
            mouthRight = FaceClusteringEngine.Point2D(365f, 348f),
            scrfdConfidence = 0.84f
        )
        assertFalse(
            "Stacked distinct same-detector back-row head with shifted eyes must remain separate",
            frontCand.canShareFaceLocation(backCand)
        )
    }

    @Test
    fun farCanoePortraitFiveRidersPassGate1AndSalientCompactSoleSubjectGroup() {
        // Real portrait 1200x1600 canoe coordinates (relW=0.013..0.015, relMaxDim=0.0111..0.0127)
        val riders = listOf(
            FaceSalienceInput(0, box(0.362f, 0.476f, 0.014f, 0.012f), 14f, absEulerY = 8.4f, aiSubjectSaliency = 0.85f, aiDepthScore = 0.52f, matchedPersonHeight = 0.05f, yoloPersonScore = 0.69f, rawFeatureNorm = 20f, scenePersonCount = 5),
            FaceSalienceInput(1, box(0.419f, 0.465f, 0.014f, 0.014f), 14f, absEulerY = 0.6f, aiSubjectSaliency = 0.85f, aiDepthScore = 0.52f, matchedPersonHeight = 0.05f, yoloPersonScore = 0.60f, rawFeatureNorm = 20f, scenePersonCount = 5),
            FaceSalienceInput(2, box(0.506f, 0.468f, 0.013f, 0.0125f), 14f, absEulerY = 7.8f, aiSubjectSaliency = 0.82f, aiDepthScore = 0.52f, matchedPersonHeight = 0.05f, yoloPersonScore = 0.45f, rawFeatureNorm = 20f, scenePersonCount = 5),
            FaceSalienceInput(3, box(0.291f, 0.469f, 0.015f, 0.014f), 14f, absEulerY = 2.5f, aiSubjectSaliency = 0.88f, aiDepthScore = 0.52f, matchedPersonHeight = 0.06f, yoloPersonScore = 0.65f, rawFeatureNorm = 20f, scenePersonCount = 5),
            FaceSalienceInput(4, box(0.388f, 0.475f, 0.014f, 0.013f), 14f, absEulerY = 9.2f, aiSubjectSaliency = 0.84f, aiDepthScore = 0.52f, matchedPersonHeight = 0.05f, yoloPersonScore = 0.55f, rawFeatureNorm = 20f, scenePersonCount = 5)
        )
        // Gate 1 portrait geometry check with minRelSizeOverride=0.013f (0.013 * 0.80 = 0.0104)
        for (r in riders) {
            val l = r.box.left * 1200f
            val t = r.box.top * 1600f
            val ri = r.box.right * 1200f
            val b = r.box.bottom * 1600f
            val w = ri - l
            val h = b - t
            assertTrue(
                "Far canoe rider ${r.index} must pass Gate 1 portrait geometry",
                FaceClusteringEngine.isHumanFaceGeometryValid(
                    bboxLeft = l, bboxTop = t, bboxRight = ri, bboxBottom = b,
                    imageWidthPx = 1200f, imageHeightPx = 1600f,
                    eulerX = 0f, eulerY = r.absEulerY,
                    eyeA = FaceClusteringEngine.Point2D(l + w * 0.30f, t + h * 0.36f),
                    eyeB = FaceClusteringEngine.Point2D(l + w * 0.70f, t + h * 0.36f),
                    nose = FaceClusteringEngine.Point2D(l + w * 0.50f, t + h * 0.58f),
                    mouth = FaceClusteringEngine.Point2D(l + w * 0.50f, t + h * 0.80f),
                    isGroupPhoto = true,
                    hasClassification = false,
                    minFacePx = 14f,
                    minRelSizeOverride = 0.013f
                )
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(riders)
        for (idx in 0..4) {
            assertEquals(
                "Far canoe rider $idx must stay PRIMARY_SUBJECT in compact sole-subject group",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
                decisions[idx]?.tier
            )
        }
    }

    @Test
    fun seatedCanoeAndLargeGroupBackRowFacesCorroboratedAgainstNonFacePareidolia() {
        // Seated canoe right boy (pH=0.08, yolo=0.86, scrfd=0.82, real=0.76, top=0.10, tightReal=0.085, clear=0.68, domOcc=0.18)
        assertTrue(
            "Seated canoe rider must be corroborated against blurry-texture non-face-object veto",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.82f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.08f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.76f,
                topNonHumanProb = 0.10f,
                clearFaceOccProb = 0.68f,
                dominantOccProb = 0.18f,
                tightRealHumanScore = 0.085f
            )
        )
        // GROUP55 occluded-body back-row clear face (yolo=0.00, pH=0.00, scrfd=0.80, real=0.87, top=0.04)
        assertTrue(
            "Confirmed large posed group back-row clear face must survive non-face-object veto",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.80f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.87f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.66f,
                dominantOccProb = 0.16f,
                tightRealHumanScore = 0.078f,
                isConfirmedLargePosedGroupPeer = true
            )
        )
        // Pareidolia controls (low SCRFD <= 0.61 or non-group without body) must stay strictly rejected
        assertFalse(
            "Low-SCRFD pareidolia must never be corroborated even inside a confirmed large group",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.61f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.87f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.72f,
                dominantOccProb = 0.12f,
                tightRealHumanScore = 0.095f,
                isConfirmedLargePosedGroupPeer = true
            )
        )
        assertFalse(
            "No-body face outside a confirmed large group must not bypass non-face-object veto",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.80f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.87f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.72f,
                dominantOccProb = 0.12f,
                tightRealHumanScore = 0.095f,
                isConfirmedLargePosedGroupPeer = false
            )
        )
        // Real diag90 dual-detector sunglasses canoe rider (far canoe freshRescan idx=2)
        assertTrue(
            "Dual-detector far canoe sunglasses rider must satisfy Branch 3",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.81f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.65f,
                matchedPersonHeight = 0.05f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.74f,
                topNonHumanProb = 0.11f,
                clearFaceOccProb = 0.45f,
                dominantOccProb = 0.34f,
                tightRealHumanScore = 0.096f,
                dualDetectorCorroborated = true
            )
        )
        // Real diag90 dual-detector close canoe eating rider (rec idx=1)
        assertTrue(
            "Dual-detector close canoe right rider must satisfy Branch 3",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.88f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.15f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.69f,
                topNonHumanProb = 0.12f,
                clearFaceOccProb = 0.49f,
                dominantOccProb = 0.30f,
                tightRealHumanScore = 0.096f,
                dualDetectorCorroborated = true
            )
        )
        // Real diag90 dual-detector GROUP55 back-row face (2560px idx=41)
        assertTrue(
            "Dual-detector GROUP55 back-row clear face must satisfy Branch 4",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.88f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.53f,
                dominantOccProb = 0.31f,
                tightRealHumanScore = 0.090f,
                isConfirmedLargePosedGroupPeer = true,
                dualDetectorCorroborated = true
            )
        )
        // Real diag90 single-detector low-confidence GROUP55 candidate (idx=59, scrfd=0.60, ml=false)
        assertFalse(
            "Single-detector low-SCRFD candidate must remain blocked by Branch 4",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.60f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.76f,
                topNonHumanProb = 0.10f,
                clearFaceOccProb = 0.64f,
                dominantOccProb = 0.21f,
                tightRealHumanScore = 0.096f,
                isConfirmedLargePosedGroupPeer = true,
                dualDetectorCorroborated = false
            )
        )
    }

    @Test
    fun occludedForeheadHairlineAndBehindHeadLandmarkSliversAreDropped() {
        // Real GROUP55_2560 SUB[49] hairline/forehead sliver directly above trench-coat woman SUB[24]
        val sub49 = PersonMemoryEngine.FaceBox(0.3433f, 0.4726f, 0.3634f, 0.5038f)
        val sub24 = PersonMemoryEngine.FaceBox(0.3449f, 0.4973f, 0.3705f, 0.5384f)
        assertTrue(
            "Forehead/hairline sliver directly above larger foreground skull must be dropped",
            FaceClusteringEngine.isOccludedSliverBehindForegroundHead(
                backBox = sub49,
                frontBox = sub24,
                backLandmarksNorm = emptyList(),
                backHasMlKit = false,
                backScrfdConfidence = 0.703f,
                backQuality = 0.469f
            )
        )
        // Normal stacked back-row person sitting clearly above foreground head must be kept
        val clearBackRow = PersonMemoryEngine.FaceBox(0.345f, 0.440f, 0.366f, 0.474f)
        assertFalse(
            "Clear stacked back-row face above foreground crown must remain kept",
            FaceClusteringEngine.isOccludedSliverBehindForegroundHead(
                backBox = clearBackRow,
                frontBox = sub24,
                backLandmarksNorm = emptyList(),
                backHasMlKit = true,
                backScrfdConfidence = 0.86f,
                backQuality = 0.70f
            )
        )
        // Case B: weaker candidate whose landmarks fall inside the foreground head box must be dropped
        val overlapBack = PersonMemoryEngine.FaceBox(0.335f, 0.490f, 0.358f, 0.525f)
        val overlapLandmarks = listOf(
            FaceClusteringEngine.Point2D(0.346f, 0.505f),
            FaceClusteringEngine.Point2D(0.353f, 0.505f),
            FaceClusteringEngine.Point2D(0.350f, 0.512f)
        )
        assertTrue(
            "Weaker overlapping candidate with >=2 landmarks inside front head must be dropped",
            FaceClusteringEngine.isOccludedSliverBehindForegroundHead(
                backBox = overlapBack,
                frontBox = sub24,
                backLandmarksNorm = overlapLandmarks,
                backHasMlKit = false,
                backScrfdConfidence = 0.72f,
                backQuality = 0.50f
            )
        )
    }

    @Test
    fun canoeSideFiveRidersIncludingSunglassesThreeQuarterBoyStayPrimaryAt1600And2560() {
        fun face(
            idx: Int,
            cx: Float,
            cy: Float,
            w: Float,
            h: Float,
            sharp: Float,
            edge: Float,
            sal: Float,
            dep: Float,
            yolo: Float,
            pH: Float,
            norm: Float,
            yaw: Float
        ) = FaceSalienceInput(
            index = idx,
            box = PersonMemoryEngine.FaceBox(cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f),
            sharpnessScore = sharp,
            edgeAcuityScore = edge,
            absEulerY = yaw,
            aiSubjectSaliency = sal,
            aiDepthScore = dep,
            matchedPersonHeight = pH,
            yoloPersonScore = yolo,
            rawFeatureNorm = norm,
            scenePersonCount = 6
        )

        val canoe1600 = listOf(
            face(0, 0.1015f, 0.5667f, 0.0183f, 0.0290f, 35.2f, 50.8f, 0.718f, 0.535f, 0.602f, 0.104f, 23.9f, 20.5f),
            face(1, 0.1540f, 0.5736f, 0.0192f, 0.0320f, 31.2f, 57.6f, 0.610f, 0.430f, 0.734f, 0.122f, 21.6f, 19.2f),
            face(2, 0.3478f, 0.5798f, 0.0167f, 0.0256f, 48.8f, 91.8f, 0.814f, 0.427f, 0.836f, 0.098f, 22.5f, 8.9f),
            face(3, 0.4154f, 0.5822f, 0.0162f, 0.0272f, 34.8f, 45.9f, 0.809f, 0.532f, 0.734f, 0.122f, 23.1f, 3.4f),
            face(4, 0.2406f, 0.5932f, 0.0167f, 0.0241f, 34.7f, 60.9f, 0.530f, 0.202f, 0.734f, 0.098f, 21.3f, 27.2f)
        )
        val dec1600 = FaceClusteringEngine.classifyFaceSalienceDetailed(canoe1600)
        for (idx in 0..4) {
            assertEquals(
                "canoe_side 1600x1200 rider $idx must stay PRIMARY_SUBJECT",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
                dec1600[idx]?.tier
            )
        }

        val canoe2560 = listOf(
            face(0, 0.1014f, 0.5665f, 0.0183f, 0.0289f, 15.8f, 41.9f, 0.656f, 0.510f, 0.551f, 0.110f, 23.9f, 25.1f),
            face(1, 0.1540f, 0.5736f, 0.0193f, 0.0317f, 14.4f, 44.8f, 0.599f, 0.400f, 0.734f, 0.122f, 21.2f, 30.6f),
            face(2, 0.3478f, 0.5795f, 0.0166f, 0.0260f, 22.0f, 69.3f, 0.809f, 0.486f, 0.805f, 0.098f, 22.6f, 9.8f),
            face(3, 0.4155f, 0.5823f, 0.0162f, 0.0270f, 16.0f, 38.8f, 0.817f, 0.506f, 0.770f, 0.133f, 23.3f, 5.9f),
            face(4, 0.2405f, 0.5930f, 0.0167f, 0.0242f, 15.3f, 47.0f, 0.572f, 0.205f, 0.734f, 0.098f, 21.4f, 34.4f)
        )
        val dec2560 = FaceClusteringEngine.classifyFaceSalienceDetailed(canoe2560)
        for (idx in 0..4) {
            assertEquals(
                "canoe_side 2560x1920 rider $idx must stay PRIMARY_SUBJECT",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
                dec2560[idx]?.tier
            )
        }

        // Negative controls: unclustered distant person, low-saliency bystander, and extreme profile stay BACKGROUND_PASSERBY
        val withUnclustered = canoe1600 + face(5, 0.85f, 0.57f, 0.016f, 0.026f, 30f, 50f, 0.52f, 0.20f, 0.70f, 0.10f, 20f, 18f)
        assertEquals(
            "Unclustered far-away person must remain BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            FaceClusteringEngine.classifyFaceSalienceDetailed(withUnclustered)[5]?.tier
        )
        val withLowSal = canoe1600 + face(5, 0.29f, 0.58f, 0.016f, 0.026f, 30f, 50f, 0.30f, 0.20f, 0.70f, 0.10f, 20f, 18f)
        assertEquals(
            "Low-saliency bystander must remain BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            FaceClusteringEngine.classifyFaceSalienceDetailed(withLowSal)[5]?.tier
        )
        val withExtremeProfile = canoe1600 + face(5, 0.29f, 0.58f, 0.016f, 0.026f, 30f, 50f, 0.52f, 0.20f, 0.70f, 0.10f, 20f, 52f)
        assertEquals(
            "Extreme profile (>40 deg) must remain BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            FaceClusteringEngine.classifyFaceSalienceDetailed(withExtremeProfile)[5]?.tier
        )
    }

    @Test
    fun singleDetectorSeatedGroupSunglassesRiderCorroboratedAgainstNonFacePareidolia() {
        // Real canoe_side.jpg [recognition] idx=4 (ml=false, scrfd=0.86, lm=4, yolo=0.69, pH=0.10, real=0.85, top=0.06, tight=0.095, clear=0.49, domOcc=0.29)
        assertTrue(
            "High-certainty single-detector seated canoe sunglasses rider must pass Branch 3",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.86f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.69f,
                matchedPersonHeight = 0.10f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.49f,
                dominantOccProb = 0.29f,
                tightRealHumanScore = 0.095f,
                dualDetectorCorroborated = false
            )
        )
        // Negative controls with dualDetectorCorroborated=false
        assertFalse(
            "Low SCRFD (0.79) single-detector candidate must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.79f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.69f,
                matchedPersonHeight = 0.10f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.49f,
                dominantOccProb = 0.29f,
                tightRealHumanScore = 0.095f,
                dualDetectorCorroborated = false
            )
        )
        assertFalse(
            "Weak YOLO body (0.50) outside confirmed group scene must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.86f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.50f,
                matchedPersonHeight = 0.10f,
                confirmedHumanGroupScene = false,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.49f,
                dominantOccProb = 0.29f,
                tightRealHumanScore = 0.095f,
                dualDetectorCorroborated = false
            )
        )
        assertFalse(
            "Higher non-human prob (0.12) single-detector candidate must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.86f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.69f,
                matchedPersonHeight = 0.10f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.12f,
                clearFaceOccProb = 0.49f,
                dominantOccProb = 0.29f,
                tightRealHumanScore = 0.095f,
                dualDetectorCorroborated = false
            )
        )
        assertFalse(
            "Too occluded (domOcc=0.35) single-detector candidate must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.86f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.69f,
                matchedPersonHeight = 0.10f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.85f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.49f,
                dominantOccProb = 0.35f,
                tightRealHumanScore = 0.095f,
                dualDetectorCorroborated = false
            )
        )
    }
}
