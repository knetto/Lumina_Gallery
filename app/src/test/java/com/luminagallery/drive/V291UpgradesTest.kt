package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.SalientSoftGroupBlurRescueTier
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V291UpgradesTest {

    @Test
    fun `Vogel Rok ARM64 FP16 rounding margin passes both jury and souvenir blur rescue`() {
        // 2488x2232 Rescan on Snapdragon FP16 can score realHumanProb=0.80..0.84 (x86_64 scored 0.85)
        assertTrue(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.84f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.00f,
                matchedPersonHeight = 0.00f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.80f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.68f,
                dominantOccProb = 0.18f,
                tightRealHumanScore = 0.090f,
                dualDetectorCorroborated = true
            )
        )
        // Dark Disney crowd 20231017_212808 idx=1 remains strictly blocked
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
        // Framed souvenir blur rescue accepts 0.80f realHumanProb & 0.07f topNonHuman
        assertEquals(
            SalientSoftGroupBlurRescueTier.FLAT_OR_PRINT_SALIENT_GROUP,
            SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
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
                juryRealHumanProb = 0.80f,
                juryTopNonHumanProb = 0.07f,
                landmarkCompletenessCount = 4,
                scrfdConfidence = 0.84f,
                absEulerY = 53.2f,
                minSidePx = 178f,
                sharpnessScore = 3.7f,
                contrastScore = 32.0f,
                edgeAcuityScore = 25.7f,
                minAxisEdgeAcuity = 14.6f,
                maxAxisEdgeAcuity = 21.8f,
                dualDetectorCorroborated = true,
                siglipPrintedScene = false,
                maxExplicitPosterLabelScore = 0.63f
            )
        )
        // Movie poster with SigLIP print verdict remains blocked
        assertEquals(
            SalientSoftGroupBlurRescueTier.NONE,
            SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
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
                juryRealHumanProb = 0.80f,
                juryTopNonHumanProb = 0.07f,
                landmarkCompletenessCount = 4,
                scrfdConfidence = 0.84f,
                absEulerY = 53.2f,
                minSidePx = 178f,
                sharpnessScore = 3.7f,
                contrastScore = 32.0f,
                edgeAcuityScore = 25.7f,
                minAxisEdgeAcuity = 14.6f,
                maxAxisEdgeAcuity = 21.8f,
                dualDetectorCorroborated = true,
                siglipPrintedScene = true,
                maxExplicitPosterLabelScore = 0.63f
            )
        )
    }

    @Test
    fun `isSelfTestLogprobsHealthy accepts real high-confidence logprobs and rejects fallbacks or NaN`() {
        val highConfLow = QwenRoleReasonerCore.ParsedRoleProbs(mapOf(1 to 0.00001f), setOf(1))
        val highConfHigh = QwenRoleReasonerCore.ParsedRoleProbs(mapOf(1 to 0.99999f), setOf(1))
        val fallbackOnly = QwenRoleReasonerCore.ParsedRoleProbs(mapOf(1 to 0.05f), emptySet())
        val nanProb = QwenRoleReasonerCore.ParsedRoleProbs(mapOf(1 to Float.NaN), setOf(1))

        assertTrue(QwenRoleReasonerCore.isSelfTestLogprobsHealthy(highConfLow, 1))
        assertTrue(QwenRoleReasonerCore.isSelfTestLogprobsHealthy(highConfHigh, 1))
        assertFalse(QwenRoleReasonerCore.isSelfTestLogprobsHealthy(fallbackOnly, 1))
        assertFalse(QwenRoleReasonerCore.isSelfTestLogprobsHealthy(nanProb, 1))
    }

    @Test
    fun `adaptiveResolutionForFaces caps CPU fallback without changing Vulkan tiers`() {
        val tinyFace = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, bgFaceId = "bg0",
            left = 0.40f, top = 0.20f, right = 0.425f, bottom = 0.24f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = false, relW = 0.025f, aiDepth = 0.40f, aiSaliency = 0.40f,
            matchedPersonHeight = 0.25f, sharpness = 12f, absEulerY = 10f
        )
        assertEquals(1024, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(tinyFace), posterCue = false, isCpuFallback = false))
        assertEquals(512, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(tinyFace), posterCue = false, isCpuFallback = true))
        assertEquals(640, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(tinyFace), posterCue = true, isCpuFallback = true))
        assertEquals(768, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(tinyFace), posterCue = true, isCpuFallback = false))
    }

    @Test
    fun `shouldTriggerRollingMicroBatch handles first batch, steady batch, final tail, cooldown, and empty queue`() {
        // Empty queue or cooldown active never triggers
        assertFalse(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(0, 100, false, true, false))
        assertFalse(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(25, 100, false, true, true))
        // First batch triggers early at 8 photos
        assertFalse(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(7, 20, false, false, false))
        assertTrue(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(8, 20, false, false, false))
        // Steady state triggers at 20 photos
        assertFalse(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(19, 100, true, false, false))
        assertTrue(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(20, 100, true, false, false))
        // Final tail drains even a single queued photo
        assertTrue(QwenRoleReasonerCore.shouldTriggerRollingMicroBatch(1, 3, true, true, false))
    }
}
