package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.exp

class QwenRoleReasonerTest {

    private fun makeFaceEvidence(
        faceIndex: Int,
        somNumber: Int = faceIndex + 1,
        left: Float = 0.1f * faceIndex,
        top: Float = 0.2f,
        right: Float = 0.1f * faceIndex + 0.08f,
        bottom: Float = 0.35f,
        gate: QwenRoleReasonerCore.VlmFaceGate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN,
        beforePrimary: Boolean = false
    ) = QwenRoleReasonerCore.VlmFaceEvidence(
        faceIndex = faceIndex,
        somNumber = somNumber,
        faceId = if (beforePrimary) "item_f$faceIndex" else null,
        bgFaceId = if (!beforePrimary) "item_bg$faceIndex" else null,
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        gate = gate.name,
        beforePrimary = beforePrimary,
        relW = right - left,
        aiDepth = 0.50f,
        aiSaliency = 0.50f,
        matchedPersonHeight = 0.30f,
        sharpness = 12f,
        absEulerY = 8f
    )

    @Test
    fun classifyFaceGate_coversConfidentUncertainAndPosterOverride() {
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = true,
                isPosedGroup = false,
                isDistantBystander = false,
                relW = 0.12f,
                aiSaliency = 0.75f,
                aiDepth = 0.60f,
                sharpness = 14.0f,
                matchedPersonHeight = 0.30f,
                hasNoFg = false,
                posterCue = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = true,
                isPosedGroup = true,
                isDistantBystander = false,
                relW = 0.05f,
                aiSaliency = 0.66f,
                aiDepth = 0.46f,
                sharpness = 8.0f,
                matchedPersonHeight = 0.26f,
                hasNoFg = true,
                posterCue = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = true,
                isPosedGroup = false,
                isDistantBystander = false,
                relW = 0.06f,
                aiSaliency = 0.50f,
                aiDepth = 0.40f,
                sharpness = 8.0f,
                matchedPersonHeight = 0.20f,
                hasNoFg = false,
                posterCue = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = false,
                isPosedGroup = false,
                isDistantBystander = true,
                relW = 0.05f,
                aiSaliency = 0.40f,
                aiDepth = 0.40f,
                sharpness = 10.0f,
                matchedPersonHeight = 0.20f,
                hasNoFg = false,
                posterCue = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = false,
                isPosedGroup = false,
                isDistantBystander = false,
                relW = 0.025f,
                aiSaliency = 0.20f,
                aiDepth = 0.45f,
                sharpness = 10.0f,
                matchedPersonHeight = 0.35f,
                hasNoFg = false,
                posterCue = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = false,
                isPosedGroup = false,
                isDistantBystander = false,
                relW = 0.05f,
                aiSaliency = 0.10f,
                aiDepth = 0.25f,
                sharpness = 10.0f,
                matchedPersonHeight = 0.22f,
                hasNoFg = false,
                posterCue = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = false,
                isPosedGroup = false,
                isDistantBystander = false,
                relW = 0.055f,
                aiSaliency = 0.48f,
                aiDepth = 0.42f,
                sharpness = 11.0f,
                matchedPersonHeight = 0.32f,
                hasNoFg = false,
                posterCue = false
            )
        )
        // posterCue always forces UNCERTAIN even when foreground geometry would otherwise be confident
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = true,
                isPosedGroup = true,
                isDistantBystander = false,
                relW = 0.16f,
                aiSaliency = 0.90f,
                aiDepth = 0.80f,
                sharpness = 18.0f,
                matchedPersonHeight = 0.60f,
                hasNoFg = false,
                posterCue = true
            )
        )
    }

    @Test
    fun posterCueAndPromptSizing_behaveAsCalibrated() {
        assertTrue(QwenRoleReasonerCore.isPosterCue(0.31f, 0.30f, 0.20f, 0.25f))
        assertFalse(QwenRoleReasonerCore.isPosterCue(0.30f, 0.30f, 0.20f, 0.25f))
        assertFalse(QwenRoleReasonerCore.isPosterCue(0.20f, 0.25f, 0.21f, 0.19f))

        assertEquals(768, QwenRoleReasonerCore.adaptiveResolutionFor(1))
        assertEquals(768, QwenRoleReasonerCore.adaptiveResolutionFor(24))
        assertEquals(96, QwenRoleReasonerCore.maxCompletionTokensFor(2))
        assertEquals(168, QwenRoleReasonerCore.maxCompletionTokensFor(12))
        assertEquals(320, QwenRoleReasonerCore.maxCompletionTokensFor(40))

        val prompt = QwenRoleReasonerCore.buildUserPrompt(5)
        assertTrue(prompt.contains("1 to 5"))
        assertTrue(prompt.contains("\"S\""))
        assertTrue(prompt.contains("\"B\""))
    }

    @Test
    fun parseJsonLogprobsResponse_computesExactSigmoidAndFallbacks() {
        val logprobsJson = """
            [
              {"token": "{", "top_logprobs": []},
              {"token": "\"scene\":\"group\",", "top_logprobs": []},
              {"token": "\"roles\":{\"1\":\"", "top_logprobs": []},
              {
                "token": "S",
                "top_logprobs": [
                  {"token": "S", "logprob": -0.2},
                  {"token": "B", "logprob": -1.4}
                ]
              },
              {"token": "\",\"2\":\"", "top_logprobs": []},
              {
                "token": "B",
                "top_logprobs": [
                  {"token": "B", "logprob": -0.3},
                  {"token": "S", "logprob": -1.8}
                ]
              },
              {"token": "\"}", "top_logprobs": []}
            ]
        """.trimIndent()
        val lpArray = Json.parseToJsonElement(logprobsJson).jsonArray
        val content = """{"scene":"group","roles":{"1":"S","2":"B","3":"S"}}"""
        val probs = QwenRoleReasonerCore.parseJsonLogprobsResponse(
            content = content,
            logprobsContent = lpArray,
            expectedCount = 3
        )
        val expected1 = (1.0 / (1.0 + exp(-(-0.2 - -1.4)))).toFloat()
        val expected2 = (1.0 / (1.0 + exp(-(-1.8 - -0.3)))).toFloat()
        assertEquals(expected1, probs[1]!!, 1e-4f)
        assertEquals(expected2, probs[2]!!, 1e-4f)
        assertEquals(0.95f, probs[3]!!, 1e-4f)

        // Markdown fences, trailing comma, role synonyms, and out-of-range keys
        val fenced = """
            ```json
            {"scene":"street","roles":{"1":"subject","2":"bystander","9":"S",}}
            ```
        """.trimIndent()
        val rolesFenced = QwenRoleReasonerCore.parseRolesFromJsonOrRegex(fenced, expectedCount = 2)
        assertEquals(mapOf(1 to "S", 2 to "B"), rolesFenced)

        // Truncated JSON falls back to regex
        val truncated = """{"scene":"crowd","roles":{"1":"S","2":"B","3":"G"""
        val rolesTruncated = QwenRoleReasonerCore.parseRolesFromJsonOrRegex(truncated, expectedCount = 3)
        assertEquals("S", rolesTruncated[1])
        assertEquals("B", rolesTruncated[2])
    }

    @Test
    fun decideAction_enforcesRescueVetoAndNonFiniteGuards() {
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY,
            QwenRoleReasonerCore.decideAction(beforePrimary = false, pSubject = 0.70f)
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.decideAction(beforePrimary = false, pSubject = 0.699f)
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER,
            QwenRoleReasonerCore.decideAction(beforePrimary = true, pSubject = 0.50f)
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.decideAction(beforePrimary = true, pSubject = 0.501f)
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.decideAction(beforePrimary = true, pSubject = Float.NaN)
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.decideAction(beforePrimary = false, pSubject = Float.POSITIVE_INFINITY)
        )
    }

    @Test
    fun selectBurstKeyframesAndSiblings_groupsBurstsWithPermutedIoUAndSplitsNonBursts() {
        val kfFaces = listOf(
            makeFaceEvidence(faceIndex = 0, somNumber = 1, left = 0.10f, top = 0.20f, right = 0.22f, bottom = 0.40f),
            makeFaceEvidence(faceIndex = 1, somNumber = 2, left = 0.55f, top = 0.22f, right = 0.67f, bottom = 0.42f)
        )
        // Sibling has same faces in reversed index order within 4s & small dHash delta (3 bits)
        val sibFaces = listOf(
            makeFaceEvidence(faceIndex = 0, somNumber = 1, left = 0.56f, top = 0.23f, right = 0.68f, bottom = 0.43f),
            makeFaceEvidence(faceIndex = 1, somNumber = 2, left = 0.11f, top = 0.21f, right = 0.23f, bottom = 0.41f)
        )
        // Outside time window (20s later)
        val laterFaces = kfFaces
        // Different album
        val otherAlbumFaces = kfFaces
        // Too-distant dHash (16 bits diff)
        val farHashFaces = kfFaces

        val candidates = listOf(
            QwenRoleReasonerCore.BurstReviewCandidate(
                itemId = "p1",
                albumId = "albA",
                photoEpochMs = 1_000_000L,
                dHash64 = 0x0F0F0F0F0F0F0F0FL,
                payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("p1", 2, 2, false, false, kfFaces)
            ),
            QwenRoleReasonerCore.BurstReviewCandidate(
                itemId = "p2",
                albumId = "albA",
                photoEpochMs = 1_004_000L,
                dHash64 = 0x0F0F0F0F0F0F0F08L, // 3 bits diff
                payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("p2", 2, 2, false, false, sibFaces)
            ),
            QwenRoleReasonerCore.BurstReviewCandidate(
                itemId = "p3",
                albumId = "albA",
                photoEpochMs = 1_020_000L,
                dHash64 = 0x0F0F0F0F0F0F0F0FL,
                payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("p3", 2, 2, false, false, laterFaces)
            ),
            QwenRoleReasonerCore.BurstReviewCandidate(
                itemId = "p4",
                albumId = "albB",
                photoEpochMs = 1_001_000L,
                dHash64 = 0x0F0F0F0F0F0F0F0FL,
                payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("p4", 2, 2, false, false, otherAlbumFaces)
            ),
            QwenRoleReasonerCore.BurstReviewCandidate(
                itemId = "p5",
                albumId = "albA",
                photoEpochMs = 1_002_000L,
                dHash64 = 0x0F0F0F0F00000000L, // 16 bits diff (> 10) from p1
                payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("p5", 2, 2, false, false, farHashFaces)
            )
        )

        val plan = QwenRoleReasonerCore.selectBurstKeyframesAndSiblings(candidates)
        assertEquals(listOf("p1", "p5", "p3", "p4"), plan.keyframeItemIds)
        val p2Map = plan.siblingToKeyframeFaceMap["p2"]
        assertEquals("p1", p2Map?.first)
        assertEquals(mapOf(0 to 1, 1 to 0), p2Map?.second)
    }

    @Test
    fun vlmThermalPolicy_coversAllAllowanceStates() {
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.IneligibleDevice,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 300,
                thermalStatus = 0,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 6_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.PauseLowMemory,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 300,
                thermalStatus = 0,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 1_200_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.PauseBatteryOrCharging,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 300,
                thermalStatus = 0,
                isCharging = false,
                batteryPercent = 80,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.PauseBatteryOrCharging,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 300,
                thermalStatus = 0,
                isCharging = false,
                batteryPercent = 30,
                isPowerSaveMode = false,
                requireCharging = false,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.PauseThermal,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 375,
                thermalStatus = 0,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.PauseThermal,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 320,
                thermalStatus = 2,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.AllowPaced(2_200L),
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 360,
                thermalStatus = 0,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.AllowPaced(1_200L),
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 345,
                thermalStatus = 0,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.AllowFullSpeed,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 320,
                thermalStatus = 0,
                isCharging = true,
                batteryPercent = 90,
                isPowerSaveMode = false,
                requireCharging = true,
                availMemBytes = 3_000_000_000L,
                totalMemBytes = 8_000_000_000L
            )
        )
    }

    @Test
    fun enqueueAndVetoGuards_protectUserConfirmedManualAndNamedFaces() {
        val confidentFace = makeFaceEvidence(0, gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S, beforePrimary = true)
        val uncertainFace = makeFaceEvidence(1, gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, beforePrimary = false)

        // All confident -> never enqueue
        assertFalse(
            QwenRoleReasonerCore.shouldEnqueuePhotoForReview(
                faces = listOf(confidentFace, confidentFace.copy(faceIndex = 1, somNumber = 2)),
                posterCue = false,
                hasNoFg = false,
                scenePersonCount = 2
            )
        )
        // Solo uncertain with no poster/hasNoFg/multi-person cue -> do not enqueue
        assertFalse(
            QwenRoleReasonerCore.shouldEnqueuePhotoForReview(
                faces = listOf(uncertainFace),
                posterCue = false,
                hasNoFg = false,
                scenePersonCount = 1
            )
        )
        // Multi-face with uncertain -> enqueue
        assertTrue(
            QwenRoleReasonerCore.shouldEnqueuePhotoForReview(
                faces = listOf(confidentFace, uncertainFace),
                posterCue = false,
                hasNoFg = false,
                scenePersonCount = 2
            )
        )
        // Solo face on a poster -> enqueue
        assertTrue(
            QwenRoleReasonerCore.shouldEnqueuePhotoForReview(
                faces = listOf(uncertainFace),
                posterCue = true,
                hasNoFg = false,
                scenePersonCount = 1
            )
        )

        // Veto guards
        assertFalse(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = true,
                isManualFace = false,
                isNamedOrFavoriteOwner = false,
                posterCue = true,
                pSubject = 0.01f
            )
        )
        assertFalse(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = true,
                isNamedOrFavoriteOwner = false,
                posterCue = true,
                pSubject = 0.01f
            )
        )
        assertFalse(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = true,
                posterCue = false,
                pSubject = 0.05f
            )
        )
        assertFalse(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = true,
                posterCue = true,
                pSubject = 0.20f
            )
        )
        assertTrue(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = true,
                posterCue = true,
                pSubject = 0.12f
            )
        )
        assertTrue(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = false,
                posterCue = false,
                pSubject = 0.45f
            )
        )
    }
}
