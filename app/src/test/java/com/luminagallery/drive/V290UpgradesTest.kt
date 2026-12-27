package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.SalientSoftGroupBlurRescueTier
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.domain.model.UserPreferences
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class V290UpgradesTest {

    private fun unitVec(dim: Int, hotIdx: Int): FloatArray =
        FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> if (i == hotIdx) 1f else 0f })

    private fun blendedVec(dim: Int, i: Int, j: Int, cosVal: Float): FloatArray {
        val v = FloatArray(dim)
        val c = cosVal.coerceIn(-1f, 1f)
        v[i] = c
        v[j] = kotlin.math.sqrt((1f - c * c).coerceAtLeast(0f))
        return FaceClusteringEngine.l2Normalize(v)
    }

    @Test
    fun `CURRENT_FACE_SCAN_REVISION is bumped to at least 28 and strictly even`() {
        val src = File("src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt")
            .takeIf { it.isFile }
            ?: File("app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt")
        val match = Regex("CURRENT_FACE_SCAN_REVISION\\s*=\\s*(\\d+)").find(src.readText())
        assertNotNull("CURRENT_FACE_SCAN_REVISION constant missing", match)
        val rev = match!!.groupValues[1].toInt()
        assertTrue("Expected CURRENT_FACE_SCAN_REVISION >= 28, got $rev", rev >= 28)
        assertEquals("CURRENT_FACE_SCAN_REVISION MUST be even!", 0, rev % 2)
    }

    @Test
    fun `Vogel Rok dual-corroborated front rider passes non-face jury guard while Disney crowd stays blocked`() {
        // Vogel Rok 20230501_182648 idx=3
        assertTrue(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.81f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.89f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.70f,
                dominantOccProb = 0.18f,
                tightRealHumanScore = 0.103f,
                dualDetectorCorroborated = true
            )
        )
        // Dark Disney crowd 20231017_212808 idx=1 (clear=0.59, domOcc=0.25)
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
                dualDetectorCorroborated = true
            )
        )
        // Low-SCRFD pareidolia stays rejected
        assertFalse(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.61f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.90f,
                topNonHumanProb = 0.04f,
                clearFaceOccProb = 0.80f,
                dominantOccProb = 0.10f,
                tightRealHumanScore = 0.11f,
                dualDetectorCorroborated = false
            )
        )
    }

    @Test
    fun `framed souvenir group ride faces rescue soft blur while true movie posters stay blocked`() {
        val souvenir = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = false,
            hasExplicitPosterOrPrintSceneCue = true,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.00f,
            matchedPersonHeight = 0.00f,
            aiSubjectSaliency = 1.00f,
            juryRealHumanProb = 0.89f,
            juryTopNonHumanProb = 0.04f,
            landmarkCompletenessCount = 4,
            scrfdConfidence = 0.81f,
            absEulerY = 18f,
            minSidePx = 120f,
            sharpnessScore = 3.6f,
            contrastScore = 19.4f,
            edgeAcuityScore = 17.6f,
            minAxisEdgeAcuity = 12.4f,
            maxAxisEdgeAcuity = 13.5f,
            dualDetectorCorroborated = true,
            siglipPrintedScene = false,
            maxExplicitPosterLabelScore = 0.63f
        )
        assertEquals(
            SalientSoftGroupBlurRescueTier.FLAT_OR_PRINT_SALIENT_GROUP,
            souvenir
        )

        val moviePosterSiglip = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = false,
            hasExplicitPosterOrPrintSceneCue = true,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.00f,
            matchedPersonHeight = 0.00f,
            aiSubjectSaliency = 1.00f,
            juryRealHumanProb = 0.89f,
            juryTopNonHumanProb = 0.04f,
            landmarkCompletenessCount = 4,
            scrfdConfidence = 0.81f,
            absEulerY = 18f,
            minSidePx = 120f,
            sharpnessScore = 3.6f,
            contrastScore = 19.4f,
            edgeAcuityScore = 17.6f,
            minAxisEdgeAcuity = 12.4f,
            maxAxisEdgeAcuity = 13.5f,
            dualDetectorCorroborated = true,
            siglipPrintedScene = true,
            maxExplicitPosterLabelScore = 0.63f
        )
        assertEquals(
            SalientSoftGroupBlurRescueTier.NONE,
            moviePosterSiglip
        )

        val moviePosterHighLabel = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = false,
            hasExplicitPosterOrPrintSceneCue = true,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.00f,
            matchedPersonHeight = 0.00f,
            aiSubjectSaliency = 1.00f,
            juryRealHumanProb = 0.89f,
            juryTopNonHumanProb = 0.04f,
            landmarkCompletenessCount = 4,
            scrfdConfidence = 0.81f,
            absEulerY = 18f,
            minSidePx = 120f,
            sharpnessScore = 3.6f,
            contrastScore = 19.4f,
            edgeAcuityScore = 17.6f,
            minAxisEdgeAcuity = 12.4f,
            maxAxisEdgeAcuity = 13.5f,
            dualDetectorCorroborated = true,
            siglipPrintedScene = false,
            maxExplicitPosterLabelScore = 0.88f
        )
        assertEquals(
            SalientSoftGroupBlurRescueTier.NONE,
            moviePosterHighLabel
        )

        // Vogel Rok idx=3 3/4-turned profile (absEulerY=48, aiSubjectSaliency=0.76, no YOLO box, dual corroborated)
        val souvenirTurned = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = false,
            hasExplicitPosterOrPrintSceneCue = true,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.00f,
            matchedPersonHeight = 0.00f,
            aiSubjectSaliency = 0.76f,
            juryRealHumanProb = 0.89f,
            juryTopNonHumanProb = 0.04f,
            landmarkCompletenessCount = 4,
            scrfdConfidence = 0.81f,
            absEulerY = 48f,
            minSidePx = 138f,
            sharpnessScore = 3.8f,
            contrastScore = 32.2f,
            edgeAcuityScore = 25.4f,
            minAxisEdgeAcuity = 14.6f,
            maxAxisEdgeAcuity = 21.8f,
            dualDetectorCorroborated = true,
            siglipPrintedScene = false,
            maxExplicitPosterLabelScore = 0.63f
        )
        assertEquals(
            SalientSoftGroupBlurRescueTier.FLAT_OR_PRINT_SALIENT_GROUP,
            souvenirTurned
        )

        // Uncorroborated dark crowd face remains blocked
        val uncorroboratedDarkCrowd = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = false,
            hasExplicitPosterOrPrintSceneCue = true,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.00f,
            matchedPersonHeight = 0.00f,
            aiSubjectSaliency = 0.76f,
            juryRealHumanProb = 0.89f,
            juryTopNonHumanProb = 0.04f,
            landmarkCompletenessCount = 4,
            scrfdConfidence = 0.81f,
            absEulerY = 48f,
            minSidePx = 138f,
            sharpnessScore = 3.8f,
            contrastScore = 32.2f,
            edgeAcuityScore = 25.4f,
            minAxisEdgeAcuity = 14.6f,
            maxAxisEdgeAcuity = 21.8f,
            dualDetectorCorroborated = false,
            siglipPrintedScene = false,
            maxExplicitPosterLabelScore = 0.63f
        )
        assertEquals(
            SalientSoftGroupBlurRescueTier.NONE,
            uncorroboratedDarkCrowd
        )
    }

    @Test
    fun `foreground multi-person ride profile kept while crowd tourists stay rejected`() {
        // 20240501_173908 ride profile (no Crowd label, dominant foreground subject)
        assertTrue(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58.7f, relWidth = 0.090f, minSidePx = 129f, scrfdConfidence = 0.77f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.45f, juryRealHumanProb = 0.84f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.67f, rawFeatureNorm = 17.9f,
                sharpnessScore = 23.5f, edgeAcuityScore = 57.9f, scenePersonCount = 8,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.090f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = false, isDistantBystander = false,
                hasCrowdMlLabel = false
            )
        )
        // 20240501_173908 ride profile stays kept even when sparseCrowdOfBacks sets isDistantBystander = true
        assertTrue(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58.7f, relWidth = 0.090f, minSidePx = 129f, scrfdConfidence = 0.77f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.45f, juryRealHumanProb = 0.84f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.67f, rawFeatureNorm = 17.9f,
                sharpnessScore = 23.5f, edgeAcuityScore = 57.9f, scenePersonCount = 8,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.090f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = false, isDistantBystander = true,
                hasCrowdMlLabel = false
            )
        )
        // Guardrail: isCrowdOrStageScene=true or aiSubjectSaliency < 0.80f with isDistantBystander=true stay rejected
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58.7f, relWidth = 0.090f, minSidePx = 129f, scrfdConfidence = 0.77f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.45f, juryRealHumanProb = 0.84f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.67f, rawFeatureNorm = 17.9f,
                sharpnessScore = 23.5f, edgeAcuityScore = 57.9f, scenePersonCount = 8,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.090f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = true, isDistantBystander = true,
                hasCrowdMlLabel = false
            )
        )
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58.7f, relWidth = 0.090f, minSidePx = 129f, scrfdConfidence = 0.77f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.45f, juryRealHumanProb = 0.84f,
                aiSubjectSaliency = 0.75f, aiDepthScore = 0.67f, rawFeatureNorm = 17.9f,
                sharpnessScore = 23.5f, edgeAcuityScore = 57.9f, scenePersonCount = 8,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.090f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = false, isDistantBystander = true,
                hasCrowdMlLabel = false
            )
        )
        // Small scenePersonCount=3 with isDistantBystander=true remains rejected
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58.7f, relWidth = 0.090f, minSidePx = 129f, scrfdConfidence = 0.77f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.45f, juryRealHumanProb = 0.84f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.67f, rawFeatureNorm = 17.9f,
                sharpnessScore = 23.5f, edgeAcuityScore = 57.9f, scenePersonCount = 3,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.090f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = false, isDistantBystander = true,
                hasCrowdMlLabel = false
            )
        )
        // Same metrics WITH Crowd label must stay rejected
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58.7f, relWidth = 0.090f, minSidePx = 129f, scrfdConfidence = 0.77f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.45f, juryRealHumanProb = 0.84f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.67f, rawFeatureNorm = 17.9f,
                sharpnessScore = 23.5f, edgeAcuityScore = 57.9f, scenePersonCount = 8,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.090f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = false, isDistantBystander = false,
                hasCrowdMlLabel = true
            )
        )
        // Theme park entrance tourist (relW=0.057, dep=0.42) stays rejected
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 57.1f, relWidth = 0.057f, minSidePx = 108f, scrfdConfidence = 0.87f,
                yoloPersonScore = 0.69f, matchedPersonHeight = 0.30f, juryRealHumanProb = 0.88f,
                aiSubjectSaliency = 0.71f, aiDepthScore = 0.42f, rawFeatureNorm = 21.7f,
                sharpnessScore = 33.9f, edgeAcuityScore = 59.4f, scenePersonCount = 8,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.075f, hasCloserPrimaryFace = false,
                isCrowdOrStageScene = false, isDistantBystander = false,
                hasCrowdMlLabel = true
            )
        )
    }

    @Test
    fun `shouldShowUnlinkedBackgroundFace keeps large engaged profile but blocks smaller crowd spectator`() {
        // 20230713_165801 man fixing car window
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
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.77f,
                aiDepthScore = 0.21f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                yoloPersonScore = 0.35f,
                relWidth = 0.151f,
                absEulerY = 60.2f,
                isDegradedNoDrift = false,
                rawFeatureNorm = 24.2f,
                isPosedGroupMember = false,
                scrfdConfidence = 0.76f,
                juryRealHumanProb = 0.93f,
                roleProb = 0.305f
            )
        )
        // Concert crowd spectator (relW=0.063, real=0.80, yaw=58.8) stays blocked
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
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.90f,
                aiDepthScore = 0.51f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                yoloPersonScore = 0.88f,
                relWidth = 0.063f,
                absEulerY = 58.8f,
                isDegradedNoDrift = false,
                rawFeatureNorm = 21.2f,
                isPosedGroupMember = false,
                scrfdConfidence = 0.79f,
                juryRealHumanProb = 0.80f,
                roleProb = 0.618f
            )
        )
    }

    @Test
    fun `recurrence gate demotes borderline single-shot and promotes 2 cross-day high-confidence sightings`() {
        val vBorderline = unitVec(512, 10)
        val vClear = unitVec(512, 20)
        val vSolo = unitVec(512, 30)
        val candidates = listOf(
            FaceClusteringEngine.SingleShotBystanderCandidate(
                personId = "borderline", faceId = "f_b", itemId = "p1",
                embedding = vBorderline,
                bboxLeft = 0.40f, bboxTop = 0.30f, bboxRight = 0.50f, bboxBottom = 0.45f,
                qualityScore = 0.62f, photoActiveFaceCount = 2, roleProb = 0.55f
            ),
            FaceClusteringEngine.SingleShotBystanderCandidate(
                personId = "clear", faceId = "f_c", itemId = "p2",
                embedding = vClear,
                bboxLeft = 0.40f, bboxTop = 0.30f, bboxRight = 0.50f, bboxBottom = 0.45f,
                qualityScore = 0.72f, photoActiveFaceCount = 2, roleProb = 0.82f
            ),
            FaceClusteringEngine.SingleShotBystanderCandidate(
                personId = "solo_big", faceId = "f_s", itemId = "p3",
                embedding = vSolo,
                bboxLeft = 0.30f, bboxTop = 0.20f, bboxRight = 0.55f, bboxBottom = 0.55f,
                qualityScore = 0.70f, photoActiveFaceCount = 1, roleProb = 0.55f
            )
        )
        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = candidates,
            referenceEmbeddings = candidates.map { it.embedding },
            totalIndexedPhotos = 50
        ).map { it.personId }.toSet()
        assertEquals(setOf("borderline"), demoted)

        // Path C cross-day recurrence (2 sightings >= 24h apart, cos >= 0.62, q >= 0.44)
        val dayMs = 86_400_000L
        val s1 = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "b1", itemId = "img1", embedding = unitVec(512, 42),
            bboxLeft = 0.1f, bboxTop = 0.1f, bboxRight = 0.16f, bboxBottom = 0.2f,
            qualityScore = 0.52f, photoEpochMs = 1_700_000_000_000L
        )
        val s2 = s1.copy(
            bgFaceId = "b2", itemId = "img2",
            embedding = blendedVec(512, 42, 43, 0.70f),
            photoEpochMs = 1_700_000_000_000L + 2 * dayMs
        )
        val groups = FaceClusteringEngine.discoverRecurringBackgroundClusters(listOf(s1, s2))
        assertEquals(1, groups.size)
        assertEquals(2, groups[0].size)
    }

    @Test
    fun `Qwen logprobs self-test and fallback-rescue guardrails block broken Vulkan 0_95 outputs`() {
        val realLp = Json.parseToJsonElement(
            """[{"token":"{\"roles\":{\"1\":\"","top_logprobs":[]},{"token":"B","top_logprobs":[{"token":"B","logprob":-0.3},{"token":"S","logprob":-1.5}]}]"""
        ).jsonArray
        val healthy = QwenRoleReasonerCore.parseJsonLogprobsDetailed("""{"roles":{"1":"B"}}""", realLp, 1)
        assertTrue(healthy.hasAnyRealLogprobs)
        assertTrue(QwenRoleReasonerCore.isSelfTestLogprobsHealthy(healthy, 1))

        // Fallback-only JSON with null top_logprobs (exact SM8975 Vulkan bug!)
        val fallbackOnly = QwenRoleReasonerCore.parseJsonLogprobsDetailed("""{"roles":{"1":"S"}}""", null, 1)
        assertFalse(fallbackOnly.hasAnyRealLogprobs)
        assertFalse(QwenRoleReasonerCore.isSelfTestLogprobsHealthy(fallbackOnly, 1))
        assertEquals(0.95f, fallbackOnly.probs[1]!!, 1e-4f)

        val ev = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, bgFaceId = "bg0",
            left = 0.4f, top = 0.2f, right = 0.48f, bottom = 0.35f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = false, relW = 0.08f, aiDepth = 0.35f, aiSaliency = 0.30f,
            matchedPersonHeight = 0.30f, sharpness = 12f, absEulerY = 12f,
            setTransformerProb = 0.35f
        )
        // Fallback logprobs ALWAYS KEEP (never rescue or veto!)
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev, allFaces = listOf(ev), scenePersonCount = 2,
                probability = 0.95f, hasRealLogprobs = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev.copy(beforePrimary = true), allFaces = listOf(ev), scenePersonCount = 2,
                probability = 0.05f, hasRealLogprobs = false
            )
        )
        // Dominant pet/parrot or crowd/poster scene blocks unknown 1-time rescues even with real logprobs!
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev.copy(setTransformerProb = 0.70f), allFaces = listOf(ev), scenePersonCount = 1,
                probability = 0.92f, hasRealLogprobs = true, hasDominantPetOrNonFace = true
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev.copy(setTransformerProb = 0.70f), allFaces = listOf(ev), scenePersonCount = 6,
                probability = 0.92f, hasRealLogprobs = true, isCrowdOrPosterScene = true
            )
        )
        // 70/30 blend + strict 0.85 rescue bar blocks lukewarm Qwen 0.78 rescue on unknown face
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev.copy(setTransformerProb = 0.65f), allFaces = listOf(ev), scenePersonCount = 2,
                probability = 0.78f, hasRealLogprobs = true
            )
        )
        // High-confidence Qwen 0.92 + strong SRS5 0.65 rescues cleanly
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev.copy(setTransformerProb = 0.65f), allFaces = listOf(ev), scenePersonCount = 2,
                probability = 0.92f, hasRealLogprobs = true
            )
        )
    }

    @Test
    fun `UserPreferences defaults enable optimal zero-toggle AI stack automatically`() {
        val defaults = UserPreferences()
        assertTrue(defaults.qwenSceneReasoningEnabled)
        assertTrue(defaults.qwenChargingOnly)
        assertTrue(defaults.lvFaceVerifierEnabled)
    }
}
