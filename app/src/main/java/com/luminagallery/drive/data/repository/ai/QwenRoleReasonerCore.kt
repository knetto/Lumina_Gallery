package com.luminagallery.drive.data.repository.ai

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.abs
import kotlin.math.exp

/**
 * Pure-Kotlin core logic for Lumina Gallery's optional on-device `Qwen3.5-2B` Set-of-Mark
 * Group & Bystander Reasoner:
 *  - Uncertainty gate separating confident subjects/bystanders from ambiguous multi-person scenes
 *  - Verified `v1_json` Set-of-Mark prompt (`768px` max edge)
 *  - Token-level JSON `logprobs` parser (extracting `P(Subject)` from `choices[0].logprobs.content`
 *    plus resilient JSON / regex fallback over truncated completions)
 *  - DEV-calibrated rescue/veto decision thresholds (`rescue >= 0.70`, `veto <= 0.50`)
 *  - Battery-temperature & OS-thermal safety policy (`VlmThermalPolicy`)
 *  - Per-album burst keyframe deduplication (`selectBurstKeyframesAndSiblings`)
 */
object QwenRoleReasonerCore {

    const val DEFAULT_TAU_RESCUE: Float = 0.70f
    const val DEFAULT_TAU_VETO: Float = 0.50f
    const val VERIFIED_MAX_EDGE: Int = 768
    const val MAX_VLM_FACES_PER_PHOTO: Int = 24
    const val BURST_TIME_WINDOW_MS: Long = 15_000L
    const val BURST_MAX_DHASH_HAMMING: Int = 10
    const val SIBLING_MIN_IOU: Float = 0.35f

    const val MIN_DEVICE_TOTAL_RAM_BYTES: Long = 7_000_000_000L
    const val MIN_AVAILABLE_RAM_BYTES: Long = 1_800_000_000L
    const val MIN_ON_BATTERY_PERCENT: Int = 35
    const val MAX_CHARGING_BATTERY_TEMP_TENTHS_C: Int = 375   // 37.5 C
    const val MAX_UNPLUGGED_BATTERY_TEMP_TENTHS_C: Int = 385  // 38.5 C
    const val WARM_HIGH_PACING_TEMP_TENTHS_C: Int = 360       // 36.0 C
    const val WARM_LOW_PACING_TEMP_TENTHS_C: Int = 345        // 34.5 C

    const val SYSTEM_PROMPT: String = "You are a photo gallery assistant."

    private val tolerantJson = Json {
        ignoreUnknownKeys = true
        isLenient = true
    }

    enum class VlmFaceGate {
        CONFIDENT_S,
        CONFIDENT_B,
        UNCERTAIN
    }

    enum class VlmRoleDecision {
        KEEP,
        RESCUE_TO_PRIMARY,
        VETO_TO_BYSTANDER
    }

    @Serializable
    data class VlmFaceEvidence(
        val faceIndex: Int,
        val somNumber: Int,
        val faceId: String? = null,
        val bgFaceId: String? = null,
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val gate: String,
        val beforePrimary: Boolean,
        val relW: Float,
        val aiDepth: Float,
        val aiSaliency: Float,
        val matchedPersonHeight: Float,
        val sharpness: Float,
        val absEulerY: Float
    )

    @Serializable
    data class VlmPhotoReviewPayload(
        val itemId: String,
        val totalFaces: Int,
        val scenePersonCount: Int,
        val hasNoFg: Boolean,
        val posterCue: Boolean,
        val faces: List<VlmFaceEvidence>
    )

    sealed interface VlmRunAllowance {
        data object AllowFullSpeed : VlmRunAllowance
        data class AllowPaced(val delayMs: Long) : VlmRunAllowance
        data object PauseThermal : VlmRunAllowance
        data object PauseBatteryOrCharging : VlmRunAllowance
        data object PauseLowMemory : VlmRunAllowance
        data object IneligibleDevice : VlmRunAllowance
    }

    data class BurstReviewCandidate(
        val itemId: String,
        val albumId: String,
        val photoEpochMs: Long,
        val dHash64: Long,
        val payload: VlmPhotoReviewPayload
    )

    data class BurstReviewPlan(
        val keyframeItemIds: List<String>,
        /** siblingItemId -> (keyframeItemId, siblingFaceIndex -> keyframeFaceIndex) */
        val siblingToKeyframeFaceMap: Map<String, Pair<String, Map<Int, Int>>>
    )

    fun isPosterCue(
        scenePrintedDepiction: Float,
        scenePosedGroup: Float,
        sceneCandidGroup: Float,
        scenePortraitFg: Float
    ): Boolean = scenePrintedDepiction > maxOf(scenePosedGroup, sceneCandidGroup, scenePortraitFg)

    fun classifyFaceGate(
        beforePrimary: Boolean,
        isPosedGroup: Boolean,
        isDistantBystander: Boolean,
        relW: Float,
        aiSaliency: Float,
        aiDepth: Float,
        sharpness: Float,
        matchedPersonHeight: Float,
        hasNoFg: Boolean,
        posterCue: Boolean
    ): VlmFaceGate {
        if (posterCue) return VlmFaceGate.UNCERTAIN
        return if (beforePrimary) {
            val confidentForeground = relW >= 0.095f &&
                aiSaliency >= 0.70f &&
                (aiDepth < 0f || aiDepth >= 0.52f) &&
                sharpness >= 10.0f &&
                !hasNoFg
            val confidentPosedGroup = isPosedGroup &&
                aiSaliency >= 0.65f &&
                aiDepth >= 0.45f &&
                matchedPersonHeight >= 0.25f &&
                relW >= 0.045f
            if (confidentForeground || confidentPosedGroup) VlmFaceGate.CONFIDENT_S else VlmFaceGate.UNCERTAIN
        } else {
            val tinyLowSal = relW < 0.028f && aiSaliency < 0.25f
            val distantDeepLowSal = aiSaliency in 0.0f..0.16f &&
                aiDepth in 0.0f..0.34f &&
                relW < 0.060f &&
                matchedPersonHeight < 0.28f
            if (isDistantBystander || tinyLowSal || distantDeepLowSal) {
                VlmFaceGate.CONFIDENT_B
            } else {
                VlmFaceGate.UNCERTAIN
            }
        }
    }

    fun adaptiveResolutionFor(@Suppress("UNUSED_PARAMETER") totalFaces: Int): Int = VERIFIED_MAX_EDGE

    fun buildUserPrompt(totalFaces: Int): String =
        "You are a photo gallery assistant classifying numbered faces in this photo as either:\n" +
            "- \"S\" (Subject / Group Member): the main person(s), family, friends, teammates, speakers, performers, or ceremony participants this photo is about. In a group photo, ALL members of the group (front and back rows) are \"S\".\n" +
            "- \"B\" (Bystander): random strangers, passersby, tourists, background crowd/spectators, people at separate background tables, or printed faces on posters/signs/screens. If this is a wide dense crowd or a scenic/animal/object photo where small people are incidental, classify them as \"B\".\n\n" +
            "There are $totalFaces numbered face boxes labeled 1 to $totalFaces.\n" +
            "Respond with ONLY valid JSON (no markdown, no explanation) with a brief scene description (max 8 words) and a role (\"S\" or \"B\") for EVERY number from 1 to $totalFaces:\n" +
            "{\"scene\":\"...\",\"roles\":{\"1\":\"S\",\"2\":\"B\"}}"

    fun maxCompletionTokensFor(totalFaces: Int): Int =
        maxOf(96, totalFaces * 10 + 48).coerceAtMost(320)

    /**
     * Extracts exact per-face `P(Subject)` probabilities in `[0f..1f]` from `v1_json` JSON output
     * and `llama-server` `choices[0].logprobs.content`, with a tolerant JSON + regex fallback
     * over [content] (`0.95f` for `"S"`, `0.05f` for `"B"`).
     */
    fun parseJsonLogprobsResponse(
        content: String,
        logprobsContent: JsonArray?,
        expectedCount: Int
    ): Map<Int, Float> {
        if (expectedCount <= 0) return emptyMap()
        val probs = LinkedHashMap<Int, Float>(expectedCount)

        if (logprobsContent != null && logprobsContent.isNotEmpty()) {
            val running = StringBuilder()
            for (elem in logprobsContent) {
                val obj = runCatching { elem.jsonObject }.getOrNull() ?: continue
                val tokStr = obj["token"]?.jsonPrimitive?.contentOrNull.orEmpty()
                val norm = normalizeSbToken(tokStr)
                if (norm == "S" || norm == "B") {
                    val idxOfChar = tokStr.uppercase().lastIndexOf(norm)
                    val pre = running.toString() + if (idxOfChar >= 0) tokStr.substring(0, idxOfChar) else ""
                    val m = JSON_KEY_BEFORE_ROLE_REGEX.find(pre)
                    val kid = m?.groupValues?.getOrNull(1)?.toIntOrNull()
                    if (kid != null && kid in 1..expectedCount && kid !in probs) {
                        var lpS: Double? = null
                        var lpB: Double? = null
                        val tops = runCatching { obj["top_logprobs"]?.jsonArray }.getOrNull()
                        if (tops != null) {
                            for (tpElem in tops) {
                                val tpObj = runCatching { tpElem.jsonObject }.getOrNull() ?: continue
                                val tn = normalizeSbToken(tpObj["token"]?.jsonPrimitive?.contentOrNull.orEmpty())
                                val lp = tpObj["logprob"]?.jsonPrimitive?.doubleOrNull ?: continue
                                if (tn == "S") {
                                    lpS = if (lpS == null) lp else maxOf(lpS, lp)
                                } else if (tn == "B") {
                                    lpB = if (lpB == null) lp else maxOf(lpB, lp)
                                }
                            }
                        }
                        if (lpS != null && lpB != null) {
                            val diff = (lpS - lpB).coerceIn(-30.0, 30.0)
                            probs[kid] = (1.0 / (1.0 + exp(-diff))).toFloat()
                        }
                    }
                }
                running.append(tokStr)
            }
        }

        val parsedRoles = parseRolesFromJsonOrRegex(content, expectedCount)
        for ((kid, role) in parsedRoles) {
            if (kid !in probs) {
                probs[kid] = if (role == "S") 0.95f else 0.05f
            }
        }
        return probs
    }

    internal fun parseRolesFromJsonOrRegex(rawText: String, expectedCount: Int): Map<Int, String> {
        if (expectedCount <= 0 || rawText.isBlank()) return emptyMap()
        val stripped = rawText.trim()
            .replace(CODE_FENCE_START_REGEX, "")
            .replace(CODE_FENCE_END_REGEX, "")
            .trim()
        val roles = LinkedHashMap<Int, String>(expectedCount)

        val start = stripped.indexOf('{')
        val end = stripped.lastIndexOf('}')
        if (start >= 0 && end > start) {
            val candidate = stripped.substring(start, end + 1)
            val parsedObj: JsonObject? = runCatching { tolerantJson.parseToJsonElement(candidate).jsonObject }.getOrNull()
                ?: runCatching {
                    val fixed = candidate.replace(TRAILING_COMMA_REGEX, "}")
                    tolerantJson.parseToJsonElement(fixed).jsonObject
                }.getOrNull()

            if (parsedObj != null) {
                val rawRolesObj = runCatching { parsedObj["roles"]?.jsonObject }.getOrNull() ?: parsedObj
                for ((k, vElem) in rawRolesObj) {
                    val kid = FIRST_INT_REGEX.find(k)?.value?.toIntOrNull() ?: continue
                    if (kid !in 1..expectedCount) continue
                    val valNorm = runCatching { vElem.jsonPrimitive.contentOrNull }.getOrNull()?.trim()?.uppercase().orEmpty()
                    when (valNorm) {
                        "S", "SUBJECT", "GROUP", "GROUP_MEMBER", "PRIMARY", "MAIN" -> roles[kid] = "S"
                        "B", "BYSTANDER", "PASSERBY", "CROWD", "BACKGROUND", "STRANGER", "POSTER" -> roles[kid] = "B"
                    }
                }
            }
        }

        if (roles.isEmpty()) {
            for (m in JSON_PAIR_FALLBACK_REGEX.findAll(stripped)) {
                val kid = m.groupValues[1].toIntOrNull() ?: continue
                if (kid !in 1..expectedCount || kid in roles) continue
                val roleToken = m.groupValues[2].uppercase()
                roles[kid] = if (roleToken.startsWith("S") || roleToken.startsWith("G")) "S" else "B"
            }
        }
        return roles
    }

    private fun normalizeSbToken(raw: String): String {
        val sb = StringBuilder(raw.length)
        for (ch in raw) {
            if (!ch.isWhitespace() && ch != '"' && ch != '\'' && ch != ':' && ch != ',') {
                sb.append(ch.uppercaseChar())
            }
        }
        return sb.toString()
    }

    fun decideAction(
        beforePrimary: Boolean,
        pSubject: Float,
        tauRescue: Float = DEFAULT_TAU_RESCUE,
        tauVeto: Float = DEFAULT_TAU_VETO
    ): VlmRoleDecision {
        if (!pSubject.isFinite()) return VlmRoleDecision.KEEP
        return if (!beforePrimary) {
            if (pSubject >= tauRescue) VlmRoleDecision.RESCUE_TO_PRIMARY else VlmRoleDecision.KEEP
        } else {
            if (pSubject <= tauVeto) VlmRoleDecision.VETO_TO_BYSTANDER else VlmRoleDecision.KEEP
        }
    }

    fun shouldEnqueuePhotoForReview(
        faces: List<VlmFaceEvidence>,
        posterCue: Boolean,
        hasNoFg: Boolean,
        scenePersonCount: Int
    ): Boolean = faces.isNotEmpty() &&
        faces.any { it.gate == VlmFaceGate.UNCERTAIN.name } &&
        (faces.size >= 2 || posterCue || hasNoFg || scenePersonCount >= 2)

    fun shouldAllowVetoOnExistingFace(
        isUserConfirmed: Boolean,
        isManualFace: Boolean,
        isNamedOrFavoriteOwner: Boolean,
        posterCue: Boolean,
        pSubject: Float
    ): Boolean {
        if (isUserConfirmed || isManualFace) return false
        if (isNamedOrFavoriteOwner) return posterCue && pSubject <= 0.15f
        return true
    }

    /**
     * Groups near-identical burst photos (same album, <= 15s apart, same face count, dHash Hamming
     * distance <= 10) so Qwen only runs once per burst keyframe and sibling frames inherit decisions
     * by spatial face-box IoU (>= 0.35).
     */
    fun selectBurstKeyframesAndSiblings(candidates: List<BurstReviewCandidate>): BurstReviewPlan {
        if (candidates.isEmpty()) return BurstReviewPlan(emptyList(), emptyMap())
        val sorted = candidates.sortedWith(
            compareBy<BurstReviewCandidate> { it.albumId }
                .thenBy { it.photoEpochMs }
                .thenBy { it.itemId }
        )
        val keyframeIds = ArrayList<String>(sorted.size)
        val siblingMap = LinkedHashMap<String, Pair<String, Map<Int, Int>>>()
        val activeBursts = ArrayList<BurstReviewCandidate>()

        for (cand in sorted) {
            val matchedKf = activeBursts.lastOrNull { kf ->
                kf.albumId == cand.albumId &&
                    cand.albumId.isNotBlank() &&
                    kf.photoEpochMs > 0L &&
                    cand.photoEpochMs > 0L &&
                    abs(cand.photoEpochMs - kf.photoEpochMs) <= BURST_TIME_WINDOW_MS &&
                    kf.dHash64 != 0L &&
                    cand.dHash64 != 0L &&
                    java.lang.Long.bitCount(kf.dHash64 xor cand.dHash64) <= BURST_MAX_DHASH_HAMMING &&
                    kf.payload.faces.size == cand.payload.faces.size
            }
            if (matchedKf != null) {
                val faceMap = mapFacesByIoU(cand.payload.faces, matchedKf.payload.faces)
                if (faceMap.size == cand.payload.faces.size) {
                    siblingMap[cand.itemId] = matchedKf.itemId to faceMap
                    continue
                }
            }
            keyframeIds.add(cand.itemId)
            activeBursts.add(cand)
        }
        return BurstReviewPlan(
            keyframeItemIds = keyframeIds,
            siblingToKeyframeFaceMap = siblingMap
        )
    }

    private fun mapFacesByIoU(
        siblingFaces: List<VlmFaceEvidence>,
        keyframeFaces: List<VlmFaceEvidence>
    ): Map<Int, Int> {
        val result = LinkedHashMap<Int, Int>(siblingFaces.size)
        val usedKf = HashSet<Int>(keyframeFaces.size)
        for (sf in siblingFaces) {
            val sBox = PersonMemoryEngine.FaceBox(sf.left, sf.top, sf.right, sf.bottom)
            var bestKfIdx = -1
            var bestIoU = SIBLING_MIN_IOU
            for (kf in keyframeFaces) {
                if (kf.faceIndex in usedKf) continue
                val kBox = PersonMemoryEngine.FaceBox(kf.left, kf.top, kf.right, kf.bottom)
                val iou = PersonMemoryEngine.computeIoU(sBox, kBox)
                if (iou >= bestIoU) {
                    bestIoU = iou
                    bestKfIdx = kf.faceIndex
                }
            }
            if (bestKfIdx >= 0) {
                result[sf.faceIndex] = bestKfIdx
                usedKf.add(bestKfIdx)
            }
        }
        return result
    }

    object VlmThermalPolicy {
        fun evaluate(
            batteryTempTenthsC: Int,
            thermalStatus: Int,
            isCharging: Boolean,
            batteryPercent: Int,
            isPowerSaveMode: Boolean,
            requireCharging: Boolean,
            availMemBytes: Long,
            totalMemBytes: Long
        ): VlmRunAllowance {
            if (totalMemBytes in 1L until MIN_DEVICE_TOTAL_RAM_BYTES) {
                return VlmRunAllowance.IneligibleDevice
            }
            if (availMemBytes in 1L until MIN_AVAILABLE_RAM_BYTES) {
                return VlmRunAllowance.PauseLowMemory
            }
            if (requireCharging && !isCharging) {
                return VlmRunAllowance.PauseBatteryOrCharging
            }
            if (!isCharging && (batteryPercent in 0 until MIN_ON_BATTERY_PERCENT || isPowerSaveMode)) {
                return VlmRunAllowance.PauseBatteryOrCharging
            }
            if (thermalStatus >= 2) {
                return VlmRunAllowance.PauseThermal
            }
            if (isCharging && batteryTempTenthsC >= MAX_CHARGING_BATTERY_TEMP_TENTHS_C) {
                return VlmRunAllowance.PauseThermal
            }
            if (!isCharging && batteryTempTenthsC >= MAX_UNPLUGGED_BATTERY_TEMP_TENTHS_C) {
                return VlmRunAllowance.PauseThermal
            }
            if (batteryTempTenthsC >= WARM_HIGH_PACING_TEMP_TENTHS_C || thermalStatus == 1) {
                return VlmRunAllowance.AllowPaced(2_200L)
            }
            if (batteryTempTenthsC >= WARM_LOW_PACING_TEMP_TENTHS_C) {
                return VlmRunAllowance.AllowPaced(1_200L)
            }
            return VlmRunAllowance.AllowFullSpeed
        }
    }

    private val CODE_FENCE_START_REGEX = Regex("^```(?:json)?\\s*", RegexOption.IGNORE_CASE)
    private val CODE_FENCE_END_REGEX = Regex("\\s*```$")
    private val TRAILING_COMMA_REGEX = Regex(",\\s*\\}")
    private val FIRST_INT_REGEX = Regex("\\d+")
    private val JSON_KEY_BEFORE_ROLE_REGEX = Regex("\"(\\d{1,2})\"\\s*:\\s*\"?\\s*$")
    private val JSON_PAIR_FALLBACK_REGEX = Regex(
        "\"?(\\d{1,2})\"?\\s*[:=]\\s*\"?(S|B|SUBJECT|BYSTANDER|GROUP_MEMBER)\"?",
        RegexOption.IGNORE_CASE
    )
}
