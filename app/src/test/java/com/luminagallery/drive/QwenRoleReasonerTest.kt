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
        assertEquals(48, QwenRoleReasonerCore.maxCompletionTokensFor(2))
        assertEquals(100, QwenRoleReasonerCore.maxCompletionTokensFor(12))
        assertEquals(256, QwenRoleReasonerCore.maxCompletionTokensFor(40))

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
        // Outside time window (60s later > 45s burst window)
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
                itemId = "p2b",
                albumId = "albA",
                photoEpochMs = 1_020_000L, // 20s later (inside widened 45s window)
                dHash64 = 0x0F0F0F0F0F0F0F0FL,
                payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("p2b", 2, 2, false, false, laterFaces)
            ),
            QwenRoleReasonerCore.BurstReviewCandidate(
                itemId = "p3",
                albumId = "albA",
                photoEpochMs = 1_060_000L,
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
        assertEquals("p1", plan.siblingToKeyframeFaceMap["p2b"]?.first)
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
                batteryTempTenthsC = 385,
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
            QwenRoleReasonerCore.VlmRunAllowance.AllowPaced(1_200L),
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
            QwenRoleReasonerCore.VlmRunAllowance.AllowPaced(500L),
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
            QwenRoleReasonerCore.VlmRunAllowance.AllowFullSpeed,
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 350,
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

    @Test
    fun narrowGate_skipsPhotosWhoseOnlyDoubtIsAClearlyStandingOutKeptFace() {
        val sure = makeFaceEvidence(0, gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S, beforePrimary = true)
        val keptProminent = makeFaceEvidence(1, beforePrimary = true).copy(aiSaliency = 0.60f)
        val keptFaint = keptProminent.copy(aiSaliency = 0.20f)
        val keptUnknown = keptProminent.copy(aiSaliency = -1f)
        val keptNaN = keptProminent.copy(aiSaliency = Float.NaN)
        fun enqueue(face: QwenRoleReasonerCore.VlmFaceEvidence, poster: Boolean = false) =
            QwenRoleReasonerCore.shouldEnqueuePhotoForReview(listOf(sure, face), poster, hasNoFg = false, scenePersonCount = 2)
        assertFalse(enqueue(keptProminent))
        assertTrue(enqueue(keptProminent, poster = true))
        assertTrue(enqueue(keptFaint))
        assertTrue(enqueue(keptUnknown))
        assertTrue(enqueue(keptNaN))
        assertTrue(enqueue(makeFaceEvidence(1, beforePrimary = false).copy(aiSaliency = 0.90f)))
    }

    @Test
    fun smallKeptPairGetsAConservativeReviewEvenWhenSalient() {
        val core = QwenRoleReasonerCore
        val central = makeFaceEvidence(0, left = .47f, right = .525f,
            gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S, beforePrimary = true).copy(aiSaliency = .85f)
        val edge = makeFaceEvidence(1, left = .04f, right = .10f, beforePrimary = true)
        val pair = listOf(central, edge)
        assertFalse(core.shouldEnqueuePhotoForReview(pair, false, false, 2))
        val review = core.withSmallFaceReview(pair, false, false, 2) { true }
        assertTrue(core.shouldEnqueuePhotoForReview(review, false, false, 2))
        for (face in review) {
            assertTrue(face.secondLook)
            assertEquals(QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER, core.reviewDecision(face, .10f))
            for (p in listOf(.16f, .5f, .95f, Float.NaN, -1f)) {
                assertEquals(QwenRoleReasonerCore.VlmRoleDecision.KEEP, core.reviewDecision(face, p))
            }
        }
        assertEquals(pair, core.withSmallFaceReview(pair, false, false, 2) { false })
        assertEquals(listOf(central), core.withSmallFaceReview(listOf(central), false, false, 1) { true })
        val mixed = core.withSmallFaceReview(pair, false, false, 2) { it.faceIndex == 1 }
        assertEquals(central, mixed.first())
        assertTrue(mixed.last().secondLook)
        val normal = listOf(edge, edge.copy(faceIndex = 2, beforePrimary = false))
        assertEquals(normal, core.withSmallFaceReview(normal, false, false, 2) { true })
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER, core.reviewDecision(edge, .4f))
    }

    @Test
    fun focusedCheckOnlyRestoresComparableDisputedFacesWithTwoPositiveAnswers() {
        val core = QwenRoleReasonerCore
        val primary = makeFaceEvidence(2, beforePrimary = true).copy(relW = .12f)
        val eligible = makeFaceEvidence(6, gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B)
        val tiny = eligible.copy(faceIndex = 5, left = .01f, relW = .02f)
        val scene = QwenRoleReasonerCore.VlmPhotoReviewPayload("x", 3, 5, false, false,
            listOf(primary, eligible, tiny))
        val first = mapOf(2 to .95f, 6 to .78f, 5 to .99f)
        val request = requireNotNull(core.focusedRequest(scene, first))
        assertEquals(listOf(5, 6), request.faces.map { it.faceIndex })
        assertEquals(listOf(1, 2), request.faces.map { it.somNumber })
        assertEquals(setOf(6), core.focusedRescues(scene, request, mapOf(1 to .99f, 2 to .90f)))
        for (score in listOf(.89f, Float.NaN, 1.1f)) {
            assertTrue(core.focusedRescues(scene, request, mapOf(2 to score)).isEmpty())
        }
        assertTrue(core.focusedRescues(scene, request, emptyMap()).isEmpty())
        assertEquals(null, core.focusedRequest(scene.copy(posterCue = true), first))
        assertEquals(null, core.focusedRequest(scene.copy(seededFromLibrary = true), first))
        assertEquals(null, core.focusedRequest(scene.copy(faces = listOf(eligible, tiny)), first))
        assertEquals(null, core.focusedRequest(scene, first + (6 to .69f)))
    }

    @Test
    fun incompleteRepliesRetryOnlyMissingTargetsWithStableFaceIndices() {
        val core = QwenRoleReasonerCore
        val faces = listOf(makeFaceEvidence(9, 1), makeFaceEvidence(14, 2),
            makeFaceEvidence(18, 3, gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B))
        val payload = QwenRoleReasonerCore.VlmPhotoReviewPayload("x", 3, 3, false, false, faces)
        val remaining = core.unanswered(payload, mapOf(9 to .9f, 14 to Float.NaN))
        assertEquals(listOf(faces[1].copy(somNumber = 1)), remaining)
        assertTrue(core.unanswered(payload, mapOf(9 to .9f, 14 to .01f)).isEmpty())
        assertEquals(2, core.unanswered(payload, emptyMap()).size)
    }

    @Test
    fun failedPhotos_retryTwiceThenStop() {
        assertEquals(QwenRoleReasonerCore.STATUS_FAILED_ONCE, QwenRoleReasonerCore.statusAfterFailure(QwenRoleReasonerCore.STATUS_PENDING))
        assertEquals(QwenRoleReasonerCore.STATUS_FAILED_ONCE, QwenRoleReasonerCore.statusAfterFailure(QwenRoleReasonerCore.STATUS_WAITING_FOR_WIFI))
        assertEquals(QwenRoleReasonerCore.STATUS_FAILED_TWICE, QwenRoleReasonerCore.statusAfterFailure(QwenRoleReasonerCore.STATUS_FAILED_ONCE))
        assertEquals(QwenRoleReasonerCore.STATUS_SKIPPED, QwenRoleReasonerCore.statusAfterFailure(QwenRoleReasonerCore.STATUS_FAILED_TWICE))
    }

    @Test
    fun planNextPass_neverLoopsForever() {
        fun plan(e: QwenRoleReasonerCore.PassEnd, ready: Int = 5, retry: Int = 0, wifi: Int = 0, attempt: Int = 0) =
            QwenRoleReasonerCore.planNextPass(e, ready, retry, wifi, attempt, requireCharging = true)
        // Nothing left -> stop
        assertEquals(null, plan(QwenRoleReasonerCore.PassEnd.FINISHED, ready = 0))
        assertEquals(null, plan(QwenRoleReasonerCore.PassEnd.DISABLED))
        // More work ready -> continue at once; only delayed retries -> wait 30 min
        assertEquals(0L, plan(QwenRoleReasonerCore.PassEnd.FINISHED)?.delayMinutes)
        assertEquals(30L, plan(QwenRoleReasonerCore.PassEnd.FINISHED, ready = 0, retry = 3)?.delayMinutes)
        val wifiOnly = plan(QwenRoleReasonerCore.PassEnd.FINISHED, ready = 0, wifi = 2)
        assertEquals(true, wifiOnly?.needsWifi)
        // Low battery -> wait for the charger instead of polling
        assertEquals(true, plan(QwenRoleReasonerCore.PassEnd.BATTERY_OR_CHARGING)?.needsCharging)
        // Failures back off 20, 40, 80, 160 min then give up
        var attempt = 0
        val delays = mutableListOf<Long>()
        while (true) {
            val next = plan(QwenRoleReasonerCore.PassEnd.SESSION_FAILED, attempt = attempt) ?: break
            delays += next.delayMinutes
            attempt = next.attempt
            assertTrue(delays.size <= 10)
        }
        assertEquals(listOf(20L, 40L, 80L, 160L), delays)
        assertEquals(null, plan(QwenRoleReasonerCore.PassEnd.LOW_MEMORY, attempt = 4))
    }

    @Test
    fun corrections_disableVetoesOnceTheUserUndoesThem() {
        val veto = QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER.name
        val rescue = QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY.name
        var s = QwenRoleReasonerCore.CorrectionStats()
        assertTrue(s.vetoesTrusted)
        s = QwenRoleReasonerCore.recordCorrection(s, rescue, QwenRoleReasonerCore.UserFaceState.CONFIRMED_OR_ADDED)
        s = QwenRoleReasonerCore.recordCorrection(s, rescue, QwenRoleReasonerCore.UserFaceState.EXCLUDED)
        s = QwenRoleReasonerCore.recordCorrection(s, rescue, QwenRoleReasonerCore.UserFaceState.UNTOUCHED)
        assertEquals(1, s.confirmedRescues)
        assertEquals(1, s.rejectedRescues)
        repeat(2) { s = QwenRoleReasonerCore.recordCorrection(s, veto, QwenRoleReasonerCore.UserFaceState.CONFIRMED_OR_ADDED) }
        assertTrue(s.vetoesTrusted)
        s = QwenRoleReasonerCore.recordCorrection(s, veto, QwenRoleReasonerCore.UserFaceState.CONFIRMED_OR_ADDED)
        assertEquals(3, s.rejectedVetoes)
        assertFalse(s.vetoesTrusted)
        // Three undone out of many hundreds stays trusted
        assertTrue(QwenRoleReasonerCore.CorrectionStats(appliedVetoes = 40, rejectedVetoes = 3).vetoesTrusted)
        assertEquals(s, QwenRoleReasonerCore.recordCorrection(s, null, QwenRoleReasonerCore.UserFaceState.EXCLUDED))
    }

    @Test
    fun seededLibraryGate_onlyAsksAboutRecognizableSizes() {
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S, QwenRoleReasonerCore.classifySeededFaceGate(true, isUserConfirmed = true, relW = 0.01f))
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, QwenRoleReasonerCore.classifySeededFaceGate(true, false, 0.05f))
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S, QwenRoleReasonerCore.classifySeededFaceGate(true, false, 0.095f))
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, QwenRoleReasonerCore.classifySeededFaceGate(false, false, 0.028f))
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B, QwenRoleReasonerCore.classifySeededFaceGate(false, false, 0.027f))
    }

    @Test
    fun recurringPeople_areProtectedLikeNamedPeople() {
        fun allow(days: Int, poster: Boolean = false, p: Float = 0.05f) = QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
            isUserConfirmed = false, isManualFace = false, isNamedOrFavoriteOwner = false,
            posterCue = poster, pSubject = p, ownerDistinctDays = days
        )
        assertTrue(allow(0))
        assertTrue(allow(2))
        assertFalse(allow(3))
        assertFalse(allow(10, poster = true, p = 0.30f))
        assertTrue(allow(10, poster = true, p = 0.10f))
    }

    @Test
    fun inSessionMemoryFloor_isLowerThanTheStartFloor() {
        val evaluate = { avail: Long, floor: Long ->
            QwenRoleReasonerCore.VlmThermalPolicy.evaluate(
                batteryTempTenthsC = 300, thermalStatus = 0, isCharging = true, batteryPercent = 90,
                isPowerSaveMode = false, requireCharging = true, availMemBytes = avail,
                totalMemBytes = 8_000_000_000L, minAvailMemBytes = floor
            )
        }
        // 900 MB free while Qwen itself is loaded must not stop the pass ...
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.AllowFullSpeed,
            evaluate(900_000_000L, QwenRoleReasonerCore.MIN_AVAILABLE_RAM_IN_SESSION_BYTES)
        )
        // ... but the same figure blocks starting a new session.
        assertEquals(
            QwenRoleReasonerCore.VlmRunAllowance.PauseLowMemory,
            evaluate(900_000_000L, QwenRoleReasonerCore.MIN_AVAILABLE_RAM_BYTES)
        )
    }

    @Test
    fun buildRoleGrammar_enforcesExactFaceKeysAndSbRoles() {
        assertEquals("", QwenRoleReasonerCore.buildRoleGrammar(0))
        val g1 = QwenRoleReasonerCore.buildRoleGrammar(1)
        assertTrue(g1.contains("\\\"1\\\":\\\""))
        assertTrue(g1.contains("role ::= \"S\" | \"B\""))
        assertFalse(g1.contains("\\\"2\\\":\\\""))

        val g3 = QwenRoleReasonerCore.buildRoleGrammar(3)
        assertTrue(g3.contains("\\\"1\\\":\\\""))
        assertTrue(g3.contains("\\\"2\\\":\\\""))
        assertTrue(g3.contains("\\\"3\\\":\\\""))
        assertFalse(g3.contains("scene ::="))
        assertTrue(g3.contains("roles"))
    }

    @Test
    fun recurringGroupedOwner_isProtectedFromVetoUnlessHighConfidencePoster() {
        assertFalse(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = false,
                posterCue = false,
                pSubject = 0.02f,
                ownerDistinctDays = 0,
                isRecurringGroupedOwner = true
            )
        )
        assertFalse(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = false,
                posterCue = true,
                pSubject = 0.30f,
                ownerDistinctDays = 0,
                isRecurringGroupedOwner = true
            )
        )
        assertTrue(
            QwenRoleReasonerCore.shouldAllowVetoOnExistingFace(
                isUserConfirmed = false,
                isManualFace = false,
                isNamedOrFavoriteOwner = false,
                posterCue = true,
                pSubject = 0.10f,
                ownerDistinctDays = 0,
                isRecurringGroupedOwner = true
            )
        )
    }

    @Test
    fun buildServerCommandArgs_switchesBetweenVulkanGpuAndCpuFallback() {
        val vkArgs = QwenRoleReasonerCore.buildServerCommandArgs(
            serverPath = "/native/libllama_server.so",
            modelPath = "/models/qwen.gguf",
            mmprojPath = "/models/mmproj.gguf",
            port = 8081,
            threads = 4,
            useVulkanGpu = true
        )
        assertTrue(vkArgs.containsAll(listOf("-ngl", "99", "-t", "4", "--port", "8081")))
        assertFalse(vkArgs.contains("--device"))

        val cpuArgs = QwenRoleReasonerCore.buildServerCommandArgs(
            serverPath = "/native/libllama_server.so",
            modelPath = "/models/qwen.gguf",
            mmprojPath = "/models/mmproj.gguf",
            port = 8082,
            threads = 3,
            useVulkanGpu = false
        )
        assertTrue(cpuArgs.containsAll(listOf("-ngl", "0", "--device", "none", "-t", "3", "--port", "8082")))
        assertFalse(cpuArgs.contains("--cont-batching"))

        val np2Args = QwenRoleReasonerCore.buildServerCommandArgs(
            serverPath = "/native/libllama_server.so",
            modelPath = "/models/qwen.gguf",
            mmprojPath = "/models/mmproj.gguf",
            port = 8083,
            threads = 4,
            useVulkanGpu = true,
            parallelSlots = 2
        )
        assertTrue(np2Args.containsAll(listOf("-np", "2", "-c", "4096", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--cont-batching", "--flash-attn", "auto")))
        assertFalse(np2Args.contains("--kv-unified"))
    }

    @Test
    fun recommendedParallelSlots_onlyEnables2SlotsOnHighRamVulkanDevices() {
        assertEquals(
            2,
            QwenRoleReasonerCore.recommendedParallelSlots(
                totalMemBytes = 12_000_000_000L,
                availMemBytes = 3_500_000_000L,
                useVulkanGpu = true
            )
        )
        assertEquals(
            2,
            QwenRoleReasonerCore.recommendedParallelSlots(
                totalMemBytes = 8_000_000_000L,
                availMemBytes = 3_500_000_000L,
                useVulkanGpu = true
            )
        )
        assertEquals(
            1,
            QwenRoleReasonerCore.recommendedParallelSlots(
                totalMemBytes = 7_000_000_000L,
                availMemBytes = 3_500_000_000L,
                useVulkanGpu = true
            )
        )
        assertEquals(
            1,
            QwenRoleReasonerCore.recommendedParallelSlots(
                totalMemBytes = 12_000_000_000L,
                availMemBytes = 1_900_000_000L,
                useVulkanGpu = true
            )
        )
        assertEquals(
            1,
            QwenRoleReasonerCore.recommendedParallelSlots(
                totalMemBytes = 12_000_000_000L,
                availMemBytes = 4_000_000_000L,
                useVulkanGpu = false
            )
        )
    }

    @Test
    fun adaptiveResolutionForFaces_coversAllFourTiersAndFocusesOnUncertainFaces() {
        val large1 = makeFaceEvidence(0, left = 0.10f, right = 0.25f) // relW = 0.15
        val large2 = makeFaceEvidence(1, left = 0.50f, right = 0.59f) // relW = 0.09
        val medium = makeFaceEvidence(2, left = 0.70f, right = 0.76f) // relW = 0.06
        val standard = makeFaceEvidence(3, left = 0.80f, right = 0.845f) // relW = 0.045
        val tiny = makeFaceEvidence(4, left = 0.90f, right = 0.925f) // relW = 0.025
        val tinyConfidentB = tiny.copy(gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B.name)

        assertEquals(512, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(large1, large2), posterCue = false))
        assertEquals(640, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(large1, medium), posterCue = false))
        assertEquals(768, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(large1, standard), posterCue = false))
        assertEquals(1024, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(large1, tiny), posterCue = false))
        // Confident bystanders must not force high-res encoding when only large UNCERTAIN faces remain
        assertEquals(512, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(large1, tinyConfidentB), posterCue = false))
        assertEquals(768, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(large1, large2), posterCue = true))
        assertEquals(768, QwenRoleReasonerCore.adaptiveResolutionForFaces(emptyList(), posterCue = false))
    }

    @Test
    fun shouldUseDenseCrowdPrompt_routesBySceneSignalsWithLegacyFallback() {
        val base = QwenRoleReasonerCore.VlmPhotoReviewPayload("p1", 4, 4, false, false, emptyList())
        assertFalse(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(base))
        assertTrue(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(base.copy(hasNoFg = true)))
        assertTrue(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(base.copy(dominantFgObjArea = 0.12f)))
        assertTrue(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(base.copy(scenePersonCount = 4, sceneCrowdMargin = 0.15f)))
        assertFalse(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(base.copy(scenePersonCount = 14, sceneCrowdMargin = -0.10f)))
        assertTrue(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(base.copy(scenePersonCount = 8, sceneCrowdMargin = Float.NaN)))
    }

    @Test
    fun computeEffectiveReadyCount_breaksChargingSeedInfiniteLoop() {
        // Real ready rows always take precedence
        assertEquals(
            5,
            QwenRoleReasonerCore.computeEffectiveReadyCount(
                readyRows = 5,
                isCharging = true,
                hasSeedableLibraryPhotos = true,
                seededZeroThisPass = true
            )
        )
        // Charging with genuinely seedable photos queues 1 continuation pass
        assertEquals(
            1,
            QwenRoleReasonerCore.computeEffectiveReadyCount(
                readyRows = 0,
                isCharging = true,
                hasSeedableLibraryPhotos = true,
                seededZeroThisPass = false
            )
        )
        // Circuit-breaker: once seeding already yielded 0 rows in this pass, NEVER synthesize ready=1!
        assertEquals(
            0,
            QwenRoleReasonerCore.computeEffectiveReadyCount(
                readyRows = 0,
                isCharging = true,
                hasSeedableLibraryPhotos = true,
                seededZeroThisPass = true
            )
        )
        // Unplugged -> never synthesize library backfill
        assertEquals(
            0,
            QwenRoleReasonerCore.computeEffectiveReadyCount(
                readyRows = 0,
                isCharging = false,
                hasSeedableLibraryPhotos = true,
                seededZeroThisPass = false
            )
        )
        assertEquals(0.045f, QwenRoleReasonerCore.SEEDED_MIN_LIBRARY_BACKFILL_REL_WIDTH, 1e-6f)
    }

    @Test
    fun payloadSerialization_supportsOptionalInferenceMsBackwardsCompatibly() {
        val json = Json { ignoreUnknownKeys = true }
        val legacyJson = """{"itemId":"p1","totalFaces":1,"scenePersonCount":1,"hasNoFg":false,"posterCue":false,"faces":[]}"""
        val decodedLegacy = json.decodeFromString(QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(), legacyJson)
        assertEquals(null, decodedLegacy.inferenceMs)

        val withMs = decodedLegacy.copy(inferenceMs = 1420L)
        val encoded = json.encodeToString(QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(), withMs)
        val roundTripped = json.decodeFromString(QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(), encoded)
        assertEquals(1420L, roundTripped.inferenceMs)
    }

    @Test
    fun payloadJsonCodec_handlesNaNSceneCrowdMarginAndSanitizesNonFiniteFaceFloats() {
        val raw = QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "local_8276",
            totalFaces = 1,
            scenePersonCount = 1,
            hasNoFg = false,
            posterCue = false,
            faces = listOf(
                QwenRoleReasonerCore.VlmFaceEvidence(
                    faceIndex = 0,
                    somNumber = 1,
                    bgFaceId = "local_8276_bg_masked_0",
                    left = 0.30f,
                    top = 0.43f,
                    right = 0.51f,
                    bottom = 0.57f,
                    gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
                    beforePrimary = false,
                    relW = 0.21f,
                    aiDepth = Float.NaN,
                    aiSaliency = Float.NEGATIVE_INFINITY,
                    matchedPersonHeight = 0.65f,
                    sharpness = Float.POSITIVE_INFINITY,
                    absEulerY = 48.0f,
                    pSubject = Float.NaN,
                    relativeDepth = Float.NaN,
                    sceneForegroundDepth = Float.NaN,
                    setTransformerProb = Float.NaN,
                    seedStd = Float.POSITIVE_INFINITY
                )
            ),
            sceneCrowdMargin = Float.NaN,
            dominantFgObjArea = Float.POSITIVE_INFINITY
        )

        val encoded = QwenRoleReasonerCore.payloadJsonCodec.encodeToString(
            QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(),
            raw.sanitizedForJson()
        )
        val decoded = QwenRoleReasonerCore.payloadJsonCodec.decodeFromString(
            QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(),
            encoded
        )
        assertEquals("local_8276", decoded.itemId)
        assertTrue(decoded.sceneCrowdMargin.isNaN())
        assertEquals(0f, decoded.dominantFgObjArea, 1e-6f)
        assertEquals(1, decoded.faces.size)
        val f = decoded.faces.single()
        assertEquals(-1f, f.aiDepth, 1e-6f)
        assertEquals(-1f, f.aiSaliency, 1e-6f)
        assertEquals(0f, f.sharpness, 1e-6f)
        assertEquals(null, f.pSubject)
        assertEquals(-1f, f.relativeDepth, 1e-6f)
        assertEquals(-1f, f.sceneForegroundDepth, 1e-6f)
        assertEquals(-1f, f.setTransformerProb, 1e-6f)
        assertEquals(-1f, f.seedStd, 1e-6f)
        assertEquals(48.0f, f.absEulerY, 1e-6f)

        // Finite sceneCrowdMargin still round-trips cleanly
        val finitePayload = raw.copy(sceneCrowdMargin = 0.24f).sanitizedForJson()
        val finiteEncoded = QwenRoleReasonerCore.payloadJsonCodec.encodeToString(
            QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(),
            finitePayload
        )
        val finiteDecoded = QwenRoleReasonerCore.payloadJsonCodec.decodeFromString(
            QwenRoleReasonerCore.VlmPhotoReviewPayload.serializer(),
            finiteEncoded
        )
        assertEquals(0.24f, finiteDecoded.sceneCrowdMargin, 1e-6f)
    }
}
