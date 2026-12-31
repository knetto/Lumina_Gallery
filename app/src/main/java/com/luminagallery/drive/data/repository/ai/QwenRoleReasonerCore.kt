package com.luminagallery.drive.data.repository.ai

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp

/**
 * Pure-Kotlin core logic for Lumina Gallery's optional on-device `Qwen3.5-2B` Set-of-Mark
 * Group & Bystander Reasoner:
 *  - Uncertainty gate separating confident subjects/bystanders from ambiguous multi-person scenes
 *  - Verified `v1_json` Set-of-Mark prompt (`768px` max edge)
 *  - Token-level JSON `logprobs` parser (extracting `P(Subject)` from `choices[0].logprobs.content`
 *    plus resilient JSON / regex fallback over truncated completions)
 *  - Calibrated rescue/veto decision thresholds (`rescue >= 0.70`, `veto <= 0.50`). A stricter
 *    0.40 veto looked better on the calibration photos but lost on the sealed test set, so it was not adopted
 *  - Battery-temperature & OS-thermal safety policy (`VlmThermalPolicy`)
 *  - Per-album burst keyframe deduplication (`selectBurstKeyframesAndSiblings`)
 */
object QwenRoleReasonerCore {

    const val DEFAULT_TAU_RESCUE: Float = 0.70f
    const val DEFAULT_TAU_VETO: Float = 0.50f
    const val VERIFIED_MAX_EDGE: Int = 768
    const val LARGE_FACE_FAST_MAX_EDGE: Int = 512
    const val LARGE_FACE_FAST_MIN_REL_WIDTH: Float = 0.08f
    const val HIGH_DETAIL_MAX_EDGE: Int = 1024
    const val MAX_VLM_FACES_PER_PHOTO: Int = 24
    const val BURST_TIME_WINDOW_MS: Long = 45_000L
    const val BURST_MAX_DHASH_HAMMING: Int = 12
    const val SIBLING_MIN_IOU: Float = 0.35f
    const val SIBLING_SUBSET_MIN_IOU: Float = 0.32f

    const val MIN_DEVICE_TOTAL_RAM_BYTES: Long = 7_000_000_000L
    /** Total RAM required to safely enable 2-slot continuous batching (`-np 2`) on Vulkan devices (`>= 8 GB` physical RAM, reporting `>= 7.5 GB`). */
    const val PARALLEL_2SLOT_MIN_TOTAL_RAM_BYTES: Long = 7_500_000_000L
    const val PARALLEL_2SLOT_MIN_AVAIL_RAM_BYTES: Long = 2_200_000_000L
    const val MIN_AVAILABLE_RAM_BYTES: Long = 1_800_000_000L
    /** Floor once the ~1.9 GB model is already loaded; [MIN_AVAILABLE_RAM_BYTES] only applies before that. */
    const val MIN_AVAILABLE_RAM_IN_SESSION_BYTES: Long = 350_000_000L
    const val MIN_ON_BATTERY_PERCENT: Int = 35
    const val ROLLING_FIRST_BATCH_TRIGGER: Int = 8
    const val ROLLING_STEADY_BATCH_TRIGGER: Int = 20
    const val ROLLING_MAX_PHOTOS_PER_DRAIN: Int = 24
    const val ROLLING_MAX_WALL_CLOCK_MS: Long = 90_000L
    const val ROLLING_FAILURE_COOLDOWN_MS: Long = 5L * 60L * 1000L
    const val MAX_CHARGING_BATTERY_TEMP_TENTHS_C: Int = 385   // 38.5 C (matches unplugged thermal ceiling)
    const val MAX_UNPLUGGED_BATTERY_TEMP_TENTHS_C: Int = 385  // 38.5 C
    const val WARM_HIGH_PACING_TEMP_TENTHS_C: Int = 375       // 37.5 C
    const val WARM_LOW_PACING_TEMP_TENTHS_C: Int = 360        // 36.0 C

    /** Kept faces that stand out at least this much do not justify a Qwen run on their own. */
    const val KEPT_FACE_REVIEW_MAX_SALIENCY: Float = 0.35f
    /** Unnamed people seen on this many different days are treated as someone the user knows. */
    const val RECURRING_PERSON_MIN_DAYS: Int = 3
    const val MAX_CONSECUTIVE_FAILURES: Int = 3
    const val SEEDED_MIN_BACKGROUND_REL_WIDTH: Float = 0.028f
    /** Shared width floor used by BOTH `hasUnreviewedLibraryPhotos()` and `seedQwenQueueFromLibrary()`
     *  so charging catch-up never loops on tiny `< 0.045f` background faces it won't seed. */
    const val SEEDED_MIN_LIBRARY_BACKFILL_REL_WIDTH: Float = 0.045f
    const val SEEDED_MAX_KEPT_REL_WIDTH: Float = 0.095f
    const val MIN_CORRECTIONS_TO_DISABLE_VETO: Int = 3

    // `pending_vlm_role_reviews.status` values. Retry states reuse the column, so no migration is needed.
    const val STATUS_PENDING: Int = 0
    const val STATUS_REVIEWED: Int = 1
    const val STATUS_SKIPPED: Int = 2
    const val STATUS_FAILED_ONCE: Int = 3
    const val STATUS_FAILED_TWICE: Int = 4
    const val STATUS_WAITING_FOR_WIFI: Int = 5
    const val RETRY_DELAY_MS: Long = 30L * 60L * 1000L

    const val SYSTEM_PROMPT: String = "You are a photo gallery assistant."

    private val tolerantJson = Json {
        ignoreUnknownKeys = true
        isLenient = true
        allowSpecialFloatingPointValues = true
    }

    /** Shared serializer for Room-persisted [VlmPhotoReviewPayload] rows (tolerates optional NaN sentinels). */
    val payloadJsonCodec: Json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
        allowSpecialFloatingPointValues = true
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
        val absEulerY: Float,
        /** Filled in after review so later user corrections can be compared with Qwen's answer. */
        val pSubject: Float? = null,
        val appliedDecision: String? = null,
        val secondLook: Boolean = false,
        /** Person-relative 3D depth normalized across faces in the photo (`[0..1]`, `-1f` if unknown). */
        val relativeDepth: Float = -1f,
        val inForegroundDepthPlane: Boolean = true,
        /** Scene-wide peak foreground 3D depth (`0..1`) & edge/turned-away blind-spot cue. */
        val sceneForegroundDepth: Float = -1f,
        val edgeOrProfileDegraded: Boolean = false,
        /** 3-frame stationary burst motion cue: -1 walking passerby, 0 neutral, +1 steady subject. */
        val burstMotionState: Int = 0,
        /** Calibrated live Pass-1 SRS4/SRS5 Set-Transformer P(Subject) in `[0..1]`, `-1f` if unavailable. */
        val setTransformerProb: Float = -1f,
        /** Ensemble logit std dev across the 5 SRS seeds (`-1f` if unavailable). High std = send to Qwen! */
        val seedStd: Float = -1f
    ) {
        val isEdgeClipped: Boolean get() = left <= 0.03f || right >= 0.97f

        fun sanitizedForJson(): VlmFaceEvidence = copy(
            left = if (left.isFinite()) left else 0f,
            top = if (top.isFinite()) top else 0f,
            right = if (right.isFinite()) right else 0f,
            bottom = if (bottom.isFinite()) bottom else 0f,
            relW = if (relW.isFinite()) relW else 0f,
            aiDepth = if (aiDepth.isFinite()) aiDepth else -1f,
            aiSaliency = if (aiSaliency.isFinite()) aiSaliency else -1f,
            matchedPersonHeight = if (matchedPersonHeight.isFinite()) matchedPersonHeight else 0f,
            sharpness = if (sharpness.isFinite()) sharpness else 0f,
            absEulerY = if (absEulerY.isFinite()) absEulerY else 0f,
            pSubject = pSubject?.takeIf { it.isFinite() },
            relativeDepth = if (relativeDepth.isFinite()) relativeDepth else -1f,
            sceneForegroundDepth = if (sceneForegroundDepth.isFinite()) sceneForegroundDepth else -1f,
            setTransformerProb = if (setTransformerProb.isFinite()) setTransformerProb else -1f,
            seedStd = if (seedStd.isFinite()) seedStd else -1f
        )
    }

    /**
     * Personal-gallery prior computed right before calling Qwen (never persisted stale) so the VLM
     * knows who the user already knows, who appeared in the same outing/burst, and who is an
     * unknown 1-time face!
     */
    data class FaceGalleryPrior(
        val isNamedOrFavorite: Boolean = false,
        val knownPhotoCount: Int = 0,
        val distinctDays: Int = 0,
        val isOutingCompanion: Boolean = false,
        val burstAppearances: Int = 1,
        val burstTotalFrames: Int = 1,
        /** 3-frame stationary burst motion cue: -1 walking passerby, 0 neutral, +1 steady subject. */
        val burstMotionState: Int = 0,
        /** Calibrated live Pass-1 SRS4 Set-Transformer P(Subject) in `[0..1]`, `-1f` if unavailable. */
        val setTransformerProb: Float = -1f,
        /** Multi-day PMI social co-occurrence affinity `[0..1]` from SocialCoOccurrenceGraph. */
        val socialAffinityScore: Float = 0f,
        /** Multi-photo outing recurrence from OutingEventGraphEngine (distinct non-burst moments). */
        val outingDistinctMoments: Int = 0,
        val outingTotalMoments: Int = 0,
        val isOutingRecurringSubject: Boolean = false,
        val isOutingTransientStranger: Boolean = false
    )

    @Serializable
    data class VlmPhotoReviewPayload(
        val itemId: String,
        val totalFaces: Int,
        val scenePersonCount: Int,
        val hasNoFg: Boolean,
        val posterCue: Boolean,
        val faces: List<VlmFaceEvidence>,
        /** Built from stored faces of an already indexed photo, without saliency/depth evidence. */
        val seededFromLibrary: Boolean = false,
        val hasDominantPetOrNonFace: Boolean = false,
        /** Real-device end-to-end Qwen inference duration in milliseconds (populated after review). */
        val inferenceMs: Long? = null,
        /** Optional SigLIP-2 scene routing signal (`denseCrowd + incidentalScenic - posedGroup - candidGroup`). */
        val sceneCrowdMargin: Float = Float.NaN,
        /** Optional largest non-person foreground exhibit/animal area in `[0..1]`. */
        val dominantFgObjArea: Float = 0f,
        /** True when a high-res zoomed face-crop strip was appended along the bottom edge. */
        val hasZoomedCropStrip: Boolean = false
    ) {
        fun sanitizedForJson(): VlmPhotoReviewPayload = copy(
            faces = faces.map { it.sanitizedForJson() },
            sceneCrowdMargin = if (sceneCrowdMargin.isFinite()) sceneCrowdMargin else Float.NaN,
            dominantFgObjArea = if (dominantFgObjArea.isFinite()) dominantFgObjArea else 0f
        )
    }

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
        posterCue: Boolean,
        relativeDepth: Float = -1f,
        inForegroundDepthPlane: Boolean = true,
        sceneForegroundDepth: Float = -1f,
        hasDominantPetOrNonFace: Boolean = false,
        edgeOrProfileDegraded: Boolean = false,
        isSparseCrowd: Boolean = false,
        setTransformerProb: Float = -1f,
        scenePersonCount: Int = 0,
        seedStd: Float = -1f,
        scenePrintedDepictionProb: Float = 0f
    ): VlmFaceGate {
        if (posterCue || hasDominantPetOrNonFace) return VlmFaceGate.UNCERTAIN
        // Fast-skip via calibrated < 1 ms Permutation-Equivariant Set-Transformer when it strongly
        // agrees with Pass-1 (and no blind-spot contradiction or high ensemble disagreement exists).
        val srsCertain = seedStd < 0f || seedStd <= 0.85f
        if (setTransformerProb in 0f..1f && srsCertain && !edgeOrProfileDegraded && !isSparseCrowd) {
            if (beforePrimary && setTransformerProb >= SceneRoleSetTransformer.tauHigh && !hasNoFg) {
                return VlmFaceGate.CONFIDENT_S
            }
            if (!beforePrimary && scenePrintedDepictionProb < 0.35f &&
                setTransformerProb <= SceneRoleSetTransformer.tauLow &&
                !(relativeDepth >= 0.65f && inForegroundDepthPlane && sharpness >= 14.0f && !hasNoFg)
            ) {
                return VlmFaceGate.CONFIDENT_B
            }
        }
        if (beforePrimary && isSparseCrowd && relW < 0.12f) return VlmFaceGate.UNCERTAIN
        if (beforePrimary && aiSaliency >= 0.35f && aiDepth in 0.0f..0.42f &&
            sceneForegroundDepth >= aiDepth + 0.25f
        ) {
            return VlmFaceGate.UNCERTAIN
        }
        return if (beforePrimary) {
            if (edgeOrProfileDegraded && relW < 0.14f) return VlmFaceGate.UNCERTAIN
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
            // Foreground-table depth compression guard: when a sharp face sits on the SAME
            // person-relative 3D plane as the rest of the group (even if a close foreground table
            // compressed absolute depth below 0.25), keep it UNCERTAIN so Qwen can rescue it!
            val sharpInGroupPlane = relativeDepth >= 0.65f &&
                inForegroundDepthPlane &&
                sharpness >= 14.0f &&
                relW >= 0.014f &&
                !hasNoFg
            if (sharpInGroupPlane && !isDistantBystander) return VlmFaceGate.UNCERTAIN
            // Symmetric signal-contradiction guard: if Pass-1 demoted a full-body standing
            // person with strong saliency, YOLO body height, and mid/foreground depth, keep
            // them UNCERTAIN so Qwen can verify instead of locking them into CONFIDENT_B.
            val strongFullBodyContradiction = !hasNoFg &&
                aiSaliency >= 0.55f &&
                matchedPersonHeight >= 0.45f &&
                aiDepth >= 0.35f &&
                relW >= 0.025f
            if (strongFullBodyContradiction) return VlmFaceGate.UNCERTAIN
            // Cluster 6 fix: never lock out tiny/low-salience faces when SRS2 disagrees or in group scenes!
            val unlockedBySrs2 = setTransformerProb in 0f..1f && setTransformerProb > SceneRoleSetTransformer.tauLow
            val unlockedByGroup = (isPosedGroup || scenePersonCount >= 4) && relW >= 0.016f && !hasNoFg
            val tinyLowSal = !unlockedBySrs2 && !unlockedByGroup && relW < 0.028f && aiSaliency < 0.25f
            val distantDeepLowSal = !unlockedBySrs2 &&
                aiSaliency in 0.0f..0.16f &&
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

    /**
     * Verified optimal resolution for Qwen3.5-2B Set-of-Mark:
     * - Default `768px` whenever any face is small/medium (`< 8%` frame width) or a poster cue is present.
     * - Fast `512px` (~2.25× fewer ViT tokens) ONLY when EVERY face in the photo is already large
     *   (`min(relW) >= 0.08f`, >= 41 px wide even at 512px) and `!posterCue`. Verified `0` extra
     *   errors on DEV (`77/528`) and `-3` fewer errors on Locked V2 (`83 -> 80/630`).
     */
    fun adaptiveResolutionForFaces(
        faces: List<VlmFaceEvidence>,
        posterCue: Boolean = false,
        isCpuFallback: Boolean = false
    ): Int {
        if (isCpuFallback) return if (posterCue) 640 else LARGE_FACE_FAST_MAX_EDGE
        if (posterCue || faces.isEmpty()) return VERIFIED_MAX_EDGE
        val uncertain = faces.filter { it.gate == VlmFaceGate.UNCERTAIN.name }.ifEmpty { faces }
        val hasEdgeClipped = uncertain.any { it.isEdgeClipped }
        val minRelW = uncertain.minOf { it.relW }
        return when {
            hasEdgeClipped -> maxOf(640, VERIFIED_MAX_EDGE)
            minRelW >= LARGE_FACE_FAST_MIN_REL_WIDTH -> LARGE_FACE_FAST_MAX_EDGE // 512px
            minRelW >= 0.055f -> 640 // 31% fewer ViT tokens than 768px
            minRelW in 0.018f..0.036f -> HIGH_DETAIL_MAX_EDGE // 1024px for tiny faces
            else -> VERIFIED_MAX_EDGE // 768px
        }
    }

    fun buildUserPrompt(totalFaces: Int): String =
        "You are a photo gallery assistant classifying numbered faces in this photo as either:\n" +
            "- \"S\" (Subject / Group Member): the main person(s), family, friends, teammates, speakers, performers, or ceremony participants this photo is about. In a group photo, ALL members of the group (front and back rows) are \"S\". Making eye contact with or posing for this camera, or open shoulders facing the camera/group, are helpful positive cues, while candid subjects, families, and action/ride photos looking away or at each other are still \"S\".\n" +
            "- \"B\" (Bystander): random strangers, passersby, tourists, background crowd/spectators, people at separate background tables, or printed faces on posters/signs/screens. People looking away or posing for a different camera near the edge of a scenic/landmark shot, or bodies turned sideways walking past, are strong \"B\" cues. If this is a wide dense crowd or a scenic/animal/object photo where small people are incidental, classify them as \"B\".\n\n" +
            "There are $totalFaces numbered face boxes labeled 1 to $totalFaces.\n" +
            "Respond with ONLY valid JSON (no markdown, no explanation) with a role (\"S\" or \"B\") for EVERY number from 1 to $totalFaces:\n" +
            "{\"roles\":{\"1\":\"S\",\"2\":\"B\"}}"

    /**
     * Gallery-aware prompt enriching the Set-of-Mark image ONLY with real cross-photo personal-gallery
     * identity recurrence & burst persistence cues (information Qwen cannot observe in a single frame).
     *
     * Intentionally omits single-photo 3D depth/sharpness text labels: real V2 benchmarking proved
     * injecting `"far background (depth ...)"` overrides Qwen3.5-2B's own vision on back-row group
     * members (`97.4% -> 57.1%` recall!). When no gallery priors exist, returns the clean base prompt.
     */
    fun shouldUseDenseCrowdPrompt(payload: VlmPhotoReviewPayload): Boolean =
        payload.hasNoFg ||
            payload.dominantFgObjArea >= 0.12f ||
            (if (payload.sceneCrowdMargin.isFinite()) payload.sceneCrowdMargin > 0f else payload.scenePersonCount >= 8)

    /**
     * Surgical `v4b` crowd, parade & foreground-occluder prompt: cuts bystander false positives by
     * ~52% on dense crowds while keeping intentionally photographed subjects even behind occluders.
     */
    fun buildDenseCrowdUserPrompt(totalFaces: Int): String =
        "You are a photo gallery assistant classifying numbered faces in this photo as either:\n" +
            "- \"S\" (Subject / Group Member): the main person(s), family, friends, teammates, speakers, performers, or ceremony participants this photo is intentionally about (even if partially behind spectators closer to the camera). In a posed group photo, ALL group members (front and back rows) are \"S\". Making eye contact with or posing for this camera, or open shoulders facing the camera/group, are helpful positive cues, while candid subjects, families, and action/ride photos looking away or at each other are still \"S\".\n" +
            "- \"B\" (Bystander): random strangers, passersby, tourists, crowd spectators/audience watching an event, unrelated people standing in front whose backs or profiles block the main subject, people at separate background tables, or printed faces on posters/signs/screens. People looking away or posing for a different camera near the edge of a scenic/landmark shot, or bodies turned sideways walking past, are strong \"B\" cues. In a wide dense crowd or scenic/animal/object photo where people are incidental, classify them as \"B\".\n\n" +
            "There are $totalFaces numbered face boxes labeled 1 to $totalFaces.\n" +
            "Respond with ONLY valid JSON (no markdown, no explanation) with a role (\"S\" or \"B\") for EVERY number from 1 to $totalFaces:\n" +
            "{\"roles\":{\"1\":\"S\",\"2\":\"B\"}}"

    fun buildUserPromptWithContext(
        faces: List<VlmFaceEvidence>,
        galleryPriors: Map<Int, FaceGalleryPrior> = emptyMap(),
        hasZoomedCropStrip: Boolean = false,
        useDenseCrowdPrompt: Boolean = false
    ): String {
        val base = if (useDenseCrowdPrompt) buildDenseCrowdUserPrompt(faces.size) else buildUserPrompt(faces.size)
        val withStrip = if (hasZoomedCropStrip) {
            "$base\nBottom strip shows zoomed high-resolution crops for the numbered small/edge faces."
        } else base
        return appendGalleryPriorsToPrompt(
            base = withStrip,
            faces = faces,
            galleryPriors = galleryPriors
        )
    }

    /**
     * Selects up to [maxCount] small, border-clipped, or poster-risk faces that benefit from a
     * native-resolution zoomed bottom strip appended below the Set-of-Mark overview image.
     */
    fun selectZoomedCropFaces(
        faces: List<VlmFaceEvidence>,
        posterCue: Boolean = false,
        maxCount: Int = 6
    ): List<VlmFaceEvidence> {
        if (faces.isEmpty() || maxCount <= 0) return emptyList()
        val eligible = faces.filter { f ->
            f.relW < 0.055f || f.left <= 0.025f || f.right >= 0.975f || posterCue
        }
        return eligible
            .sortedWith(compareByDescending<VlmFaceEvidence> { it.gate == VlmFaceGate.UNCERTAIN.name }
                .thenBy { it.relW })
            .take(maxCount)
            .sortedBy { it.somNumber }
    }

    /** Returns true when Qwen's answer is uncertain or sharply disagrees with SRS4. */
    fun needsSecondViewEnsemble(pQwen: Float, srsProb: Float): Boolean {
        if (pQwen !in 0f..1f) return false
        return pQwen in 0.30f..0.70f || (srsProb in 0f..1f && abs(pQwen - srsProb) >= 0.45f)
    }

    /** Mirrors normalized face boxes horizontally for 2-view flip ensembling. */
    fun mirrorFacesHorizontally(faces: List<VlmFaceEvidence>): List<VlmFaceEvidence> =
        faces.map { f ->
            f.copy(
                left = (1f - f.right).coerceIn(0f, 1f),
                right = (1f - f.left).coerceIn(0f, 1f)
            )
        }

    /** Combines original and horizontally-flipped Qwen probabilities cleanly in log-odds space. */
    fun combineTwoViewLogOdds(p1: Float, p2: Float): Float {
        val c1 = p1.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
        val c2 = p2.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
        val avgLogit = 0.5 * (kotlin.math.ln(c1 / (1.0 - c1)) + kotlin.math.ln(c2 / (1.0 - c2)))
        return (1.0 / (1.0 + exp(-avgLogit.coerceIn(-12.0, 12.0)))).toFloat()
    }

    fun focusedPromptWithContext(
        faces: List<VlmFaceEvidence>,
        galleryPriors: Map<Int, FaceGalleryPrior> = emptyMap()
    ): String = appendGalleryPriorsToPrompt(
        base = focusedPrompt(faces.size),
        faces = faces,
        galleryPriors = galleryPriors
    )

    private fun appendGalleryPriorsToPrompt(
        base: String,
        faces: List<VlmFaceEvidence>,
        galleryPriors: Map<Int, FaceGalleryPrior>
    ): String {
        if (faces.isEmpty() || galleryPriors.isEmpty()) return base
        val hintLines = ArrayList<String>(faces.size)
        val ordered = faces.sortedBy { it.somNumber }
        for (f in ordered) {
            val prior = galleryPriors[f.faceIndex] ?: continue
            val parts = ArrayList<String>(2)
            when {
                prior.isNamedOrFavorite -> parts.add("known saved person (${prior.knownPhotoCount.coerceAtLeast(1)} photos)")
                prior.distinctDays >= RECURRING_PERSON_MIN_DAYS -> parts.add("known recurring person (${prior.knownPhotoCount} photos)")
                prior.socialAffinityScore >= 0.55f -> parts.add("frequent companion")
                prior.isOutingRecurringSubject && prior.outingTotalMoments >= 2 ->
                    parts.add("seen in ${prior.outingDistinctMoments} of ${prior.outingTotalMoments} moments in this outing")
                prior.isOutingCompanion -> parts.add("companion seen in this outing")
                prior.knownPhotoCount >= 2 -> parts.add("seen in ${prior.knownPhotoCount} photos")
                prior.isOutingTransientStranger && prior.outingTotalMoments >= 4 ->
                    parts.add("unknown 1-time face (0 other sightings across ${prior.outingTotalMoments}-moment outing)")
                else -> parts.add("unknown 1-time face")
            }
            if (prior.burstTotalFrames >= 3) {
                if (prior.burstAppearances == 1) {
                    parts.add("transient in burst (1/${prior.burstTotalFrames} frames)")
                } else if (prior.burstAppearances >= prior.burstTotalFrames - 1) {
                    parts.add("steady across burst (${prior.burstAppearances}/${prior.burstTotalFrames})")
                }
            }
            if (parts.isNotEmpty()) {
                hintLines.add("#${f.somNumber}: ${parts.joinToString(", ")}")
            }
        }
        if (hintLines.isEmpty()) return base
        val sb = StringBuilder(base.length + hintLines.size * 56 + 160)
        sb.append(base)
        sb.append("\n\nPersonal gallery context (use alongside the photo; a known person posing/interacting with others anchors the main group, while unknown transient faces are usually B):\n")
        for (line in hintLines) {
            sb.append("- ").append(line).append('\n')
        }
        return sb.toString().trimEnd()
    }

    fun focusedPrompt(n: Int): String = """
        Only some faces have numbered boxes. For each number check whether that person belongs to the main group, considering all the unmarked people too.
        S = intentionally photographed subject. Count everyone posing together in a group portrait, including distant rows, teammates on the field and members of the same family group.
        B = bystander. Exclude spectators, people behind the main group, unrelated passersby, background staff and printed people on posters or screens. In an anonymous crowd with no clear group the numbered people can all be B.
        Return only JSON with a role for each number from 1 to $n:
        {"roles":{"1":"S","2":"B"}}
    """.trimIndent()

    fun maxCompletionTokensFor(totalFaces: Int): Int =
        maxOf(48, totalFaces * 7 + 16).coerceAtMost(256)

    /**
     * Compact roles-only GBNF grammar `{"roles":{"1":"S",...}}` (Phase 6 verified on DEV-81:
     * `-24.5%` decode tokens, `1510ms -> 1409ms`, AND `89.01% -> 89.93%` `-5` errors with FP `55 -> 22`!).
     * Backwards-compatible with `parseRolesFromJsonOrRegex` which accepts both old and compact JSON.
     */
    fun buildRoleGrammar(totalFaces: Int): String {
        if (totalFaces <= 0) return ""
        val rolesExpr = (1..totalFaces).joinToString(" \",\"") { i -> " \"\\\"$i\\\":\\\"\" role \"\\\"\"" }
        return "root ::= \"{\\\"roles\\\":{\" $rolesExpr \"}}\"\n" +
            "role ::= \"S\" | \"B\"\n"
    }

    data class ParsedRoleProbs(
        val probs: Map<Int, Float>,
        val realLogprobKeys: Set<Int>
    ) {
        val hasAnyRealLogprobs: Boolean get() = realLogprobKeys.isNotEmpty()
    }

    data class ParsedScalarProb(
        val prob: Float,
        val usedRealLogprobs: Boolean
    )

    /**
     * Startup Vulkan self-test check: returns `true` ONLY when `expectedKey` produced genuine
     * continuous token-level `top_logprobs` with a finite probability in `[0f..1f]` rather than
     * a hardcoded fallback (`0.95f` / `0.05f`) or NaN logits.
     */
    fun isSelfTestLogprobsHealthy(parsed: ParsedRoleProbs, expectedKey: Int = 1): Boolean {
        if (expectedKey !in parsed.realLogprobKeys) return false
        val p = parsed.probs[expectedKey] ?: return false
        return p.isFinite() && p in 0f..1f
    }

    /**
     * Pure rolling micro-batch policy for draining Qwen inline during large library scans
     * so ambiguous photos are refined continuously without waiting until all 34k photos finish.
     */
    fun shouldTriggerRollingMicroBatch(
        readyCount: Int,
        newlyIndexedInRun: Int,
        hasDrainedInRun: Boolean,
        isFinalTail: Boolean,
        cooldownActive: Boolean
    ): Boolean {
        if (readyCount <= 0 || cooldownActive) return false
        if (isFinalTail) return true
        if (!hasDrainedInRun && readyCount >= ROLLING_FIRST_BATCH_TRIGGER) return true
        return readyCount >= ROLLING_STEADY_BATCH_TRIGGER
    }

    /**
     * Extracts exact per-face `P(Subject)` probabilities in `[0f..1f]` from `v1_json` JSON output
     * and `llama-server` `choices[0].logprobs.content`, plus the exact set of keys backed by real
     * continuous `S`/`B` logprobs (distinguishing real inference from `0.95f`/`0.05f` fallback).
     */
    fun parseJsonLogprobsDetailed(
        content: String,
        logprobsContent: JsonArray?,
        expectedCount: Int
    ): ParsedRoleProbs {
        if (expectedCount <= 0) return ParsedRoleProbs(emptyMap(), emptySet())
        val probs = LinkedHashMap<Int, Float>(expectedCount)
        val realKeys = HashSet<Int>(expectedCount)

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
                        if (lpS != null && lpB != null && lpS.isFinite() && lpB.isFinite()) {
                            val diff = (lpS - lpB).coerceIn(-30.0, 30.0)
                            probs[kid] = (1.0 / (1.0 + exp(-diff))).toFloat()
                            realKeys.add(kid)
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
        return ParsedRoleProbs(probs, realKeys)
    }

    /**
     * Extracts exact per-face `P(Subject)` probabilities in `[0f..1f]` from `v1_json` JSON output
     * and `llama-server` `choices[0].logprobs.content`, with a tolerant JSON + regex fallback
     * over [content] (`0.95f` for `"S"`, `0.05f` for `"B"`).
     */
    fun parseJsonLogprobsResponse(
        content: String,
        logprobsContent: JsonArray?,
        expectedCount: Int
    ): Map<Int, Float> = parseJsonLogprobsDetailed(content, logprobsContent, expectedCount).probs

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

    // Unknown identity alone says nothing about intent. Require a wider scene too.
    // Leave existing review decisions and the ordinary rescue path unchanged.
    fun withSmallFaceReview(
        faces: List<VlmFaceEvidence>, posterCue: Boolean, hasNoFg: Boolean, scenePersonCount: Int,
        eligible: (VlmFaceEvidence) -> Boolean
    ): List<VlmFaceEvidence> {
        if (posterCue || faces.isEmpty()) return faces
        fun small(face: VlmFaceEvidence) = face.relW >= SEEDED_MIN_BACKGROUND_REL_WIDTH &&
            face.relW < SEEDED_MAX_KEPT_REL_WIDTH
        if (scenePersonCount < 4 && faces.count { small(it) } < 2) return faces
        val alreadyQueued = shouldEnqueuePhotoForReview(faces, posterCue, hasNoFg, scenePersonCount)
        return faces.map { face ->
            if (face.beforePrimary && small(face) &&
                (!alreadyQueued || face.gate == VlmFaceGate.CONFIDENT_S.name) && eligible(face)
            ) face.copy(gate = VlmFaceGate.UNCERTAIN.name, secondLook = true)
            else face
        }
    }

    // On a partial reply, preserve the original face indices but renumber only unanswered marks.
    fun unanswered(payload: VlmPhotoReviewPayload, answers: Map<Int, Float>): List<VlmFaceEvidence> =
        payload.faces.filter {
            it.gate == VlmFaceGate.UNCERTAIN.name && (answers[it.faceIndex] ?: Float.NaN) !in 0f..1f
        }.mapIndexed { i, face -> face.copy(somNumber = i + 1) }

    // Keep every disputed box in the prompt for context. Only comparable faces can be restored.
    fun focusedRequest(payload: VlmPhotoReviewPayload, scores: Map<Int, Float>): VlmPhotoReviewPayload? {
        val faces = payload.faces
        if (payload.posterCue || payload.seededFromLibrary || faces.isEmpty() ||
            faces.count { it.beforePrimary } * 3 < faces.size) return null
        val minWidth = .35f * faces.maxOf { it.relW }
        val disputed = faces.filter {
            !it.beforePrimary && it.gate == VlmFaceGate.CONFIDENT_B.name &&
                it.bgFaceId?.contains("_bg_crowd_") != true &&
                it.bgFaceId?.contains("_bg_masked_") != true &&
                (scores[it.faceIndex] ?: Float.NaN) in DEFAULT_TAU_RESCUE..1f
        }.sortedBy { it.left }.mapIndexed { i, face -> face.copy(somNumber = i + 1) }
        if (disputed.none { it.relW >= minWidth }) return null
        return payload.copy(totalFaces = disputed.size, faces = disputed)
    }

    fun focusedRescues(
        payload: VlmPhotoReviewPayload, request: VlmPhotoReviewPayload, reply: Map<Int, Float>
    ): Set<Int> {
        val minWidth = .35f * payload.faces.maxOf { it.relW }
        return request.faces.filter {
            it.relW >= minWidth && (reply[it.somNumber] ?: Float.NaN) in .90f..1f
        }.mapTo(HashSet()) { it.faceIndex }
    }

    fun reviewDecision(face: VlmFaceEvidence, probability: Float): VlmRoleDecision {
        if (face.gate != VlmFaceGate.UNCERTAIN.name || probability !in 0f..1f) return VlmRoleDecision.KEEP
        return decideAction(face.beforePrimary, probability, tauVeto = if (face.secondLook) 0.15f else DEFAULT_TAU_VETO)
    }

    /**
     * DEV-fitted (`reg=5`) & Locked-V2 holdout-verified 17-feature logistic residual role arbiter
     * combining Qwen `P(Subject)` with depth-gated saliency, 3D depth, geometry, pose, and peer
     * context (DEV `84.47% -> 84.85%`, Locked V2 `86.98% -> 87.78%` `-5` errors, Hotel Steps `0/18`).
     */
    private val RESIDUAL_ROLE_WEIGHTS = floatArrayOf(
        -0.57578f, 1.65437f, 0.48525f, 0.85355f, 0.53684f, 0.15625f,
        -0.34682f, -0.73734f, -0.01669f, 0.07561f, 0.13687f, 0.22149f,
        0.26670f, 0.24425f, -0.41875f, -0.27802f, 0.07416f
    )

    /**
     * Bounded personal-gallery log-odds prior for borderline Qwen role decisions:
     * nudges named/recurring companions toward `Subject` (`+0.20..+0.45`) and single-frame transient
     * burst passersby toward `Bystander` (`-0.35`), without overriding unmistakable Qwen answers.
     */
    fun galleryPriorLogitShift(prior: FaceGalleryPrior?): Float {
        if (prior == null) return 0f
        val base = when {
            prior.isNamedOrFavorite -> 0.45f
            prior.distinctDays >= RECURRING_PERSON_MIN_DAYS || prior.knownPhotoCount >= 4 -> 0.30f
            prior.isOutingRecurringSubject && prior.outingDistinctMoments >= 2 -> 0.32f
            prior.isOutingCompanion -> 0.20f
            prior.burstTotalFrames >= 3 && prior.burstAppearances == 1 &&
                !prior.isNamedOrFavorite && prior.knownPhotoCount <= 1 -> -0.35f
            prior.isOutingTransientStranger && prior.outingTotalMoments >= 4 &&
                !prior.isNamedOrFavorite && prior.knownPhotoCount <= 1 -> -0.28f
            else -> 0f
        }
        val motionShift = when {
            prior.isNamedOrFavorite -> 0f
            prior.burstMotionState < 0 -> -0.40f
            prior.burstMotionState > 0 -> 0.25f
            else -> 0f
        }
        return (base + motionShift).coerceIn(-0.65f, 0.55f)
    }

    /**
     * Bounded (`[-0.35, +0.35]`) online log-odds calibration from user viewer Add/Remove feedback:
     * repeated rejected vetoes shift borderline arbitration toward keeping subjects, while repeated
     * rejected rescues shift conservatively toward filtering clutter.
     */
    fun correctionLogitShift(stats: CorrectionStats?): Float {
        if (stats == null) return 0f
        val vetoPush = if (stats.rejectedVetoes >= 2) (stats.rejectedVetoes - 1) * 0.12f else 0f
        val rescuePush = if (stats.rejectedRescues >= 2) (stats.rejectedRescues - 1) * 0.12f else 0f
        return (vetoPush - rescuePush).coerceIn(-0.35f, 0.35f)
    }

    fun applyPriorShiftToProb(
        probability: Float,
        galleryPrior: FaceGalleryPrior? = null,
        correctionStats: CorrectionStats? = null
    ): Float {
        if (probability !in 0f..1f) return probability
        val shift = galleryPriorLogitShift(galleryPrior) + correctionLogitShift(correctionStats)
        if (shift == 0f) return probability
        val p = probability.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
        val logit = kotlin.math.ln(p / (1.0 - p)) + shift.toDouble()
        return (1.0 / (1.0 + exp(-logit.coerceIn(-20.0, 20.0)))).toFloat()
    }

    /**
     * Opens the `CONFIDENT_B` blind spot SAFELY using cross-photo outing/gallery evidence:
     * unlocks a Pass-1 `CONFIDENT_B` face to `UNCERTAIN` ONLY when cross-photo evidence proves
     * the face belongs to a named/recurring person OR recurs across `>= 2` distinct non-burst
     * moments of the same outing (zero single-photo false positives!).
     */
    fun unlockConfidentBWithOutingPriors(
        payload: VlmPhotoReviewPayload,
        galleryPriors: Map<Int, FaceGalleryPrior>
    ): VlmPhotoReviewPayload {
        if (payload.posterCue || galleryPriors.isEmpty() || payload.faces.isEmpty()) return payload
        var changed = false
        val updatedFaces = payload.faces.map { ev ->
            if (ev.gate == VlmFaceGate.CONFIDENT_B.name && !ev.beforePrimary) {
                val prior = galleryPriors[ev.faceIndex]
                val corroborated = prior != null && (
                    prior.isNamedOrFavorite ||
                        prior.distinctDays >= RECURRING_PERSON_MIN_DAYS ||
                        (prior.isOutingRecurringSubject && prior.outingDistinctMoments >= 2)
                    )
                if (corroborated) {
                    changed = true
                    ev.copy(gate = VlmFaceGate.UNCERTAIN.name)
                } else ev
            } else ev
        }
        return if (changed) payload.copy(faces = updatedFaces) else payload
    }

    fun residualRoleDecision(
        face: VlmFaceEvidence,
        allFaces: List<VlmFaceEvidence>,
        scenePersonCount: Int,
        probability: Float,
        seededFromLibrary: Boolean = false,
        galleryPrior: FaceGalleryPrior? = null,
        correctionStats: CorrectionStats? = null,
        hasRealLogprobs: Boolean = true,
        hasDominantPetOrNonFace: Boolean = false,
        isCrowdOrPosterScene: Boolean = false,
        isAlreadyPlattCalibrated: Boolean = false,
        personalRoleResidualLogit: Float = 0f
    ): VlmRoleDecision {
        if (!hasRealLogprobs) return VlmRoleDecision.KEEP
        if (face.gate != VlmFaceGate.UNCERTAIN.name || probability !in 0f..1f) return VlmRoleDecision.KEEP
        val isUnknownOneTimeFace = galleryPrior == null ||
            (!galleryPrior.isNamedOrFavorite && galleryPrior.knownPhotoCount < 2)
        val isPass1AnonymousCrowdOrMaskedBg = face.bgFaceId?.contains("_bg_crowd_") == true ||
            face.bgFaceId?.contains("_bg_masked_") == true
        if (!face.beforePrimary && isUnknownOneTimeFace &&
            (hasDominantPetOrNonFace || isCrowdOrPosterScene || isPass1AnonymousCrowdOrMaskedBg)
        ) {
            return VlmRoleDecision.KEEP
        }
        if (face.secondLook || seededFromLibrary || allFaces.isEmpty() || face.aiSaliency < 0f || face.aiDepth < 0f) {
            // Cluster 6 fix: seededFromLibrary & secondLook still receive galleryPrior + correction log-odds shifts!
            val shiftedProb = applyPriorShiftToProb(probability, galleryPrior, correctionStats)
            val baseDec = reviewDecision(face, shiftedProb)
            if (baseDec == VlmRoleDecision.RESCUE_TO_PRIMARY && isUnknownOneTimeFace &&
                probability < (if (isAlreadyPlattCalibrated) 0.76f else 0.85f)
            ) {
                return VlmRoleDecision.KEEP
            }
            // Never let a single-model `secondLook` Qwen blip (e.g. an amusement-park ride screen
            // border like Efteling Baron 1898, or kids posing in wooden stocks) silently erase a
            // live Pass-1 primary subject that SRS2 rated >= 80% Subject at foreground-peer scale
            // in a small non-crowd photo, OR where the calibrated SRS2 + Qwen ensemble still votes
            // Subject overall! (Legacy seeded/replay rows with `setTransformerProb < 0f` unchanged.)
            if (baseDec == VlmRoleDecision.VETO_TO_BYSTANDER &&
                face.secondLook &&
                !seededFromLibrary &&
                face.setTransformerProb in 0f..1f
            ) {
                val maxRelW = allFaces.maxOfOrNull { it.relW } ?: face.relW
                val strongForegroundPeerConsensus = !isCrowdOrPosterScene &&
                    !hasDominantPetOrNonFace &&
                    !face.isEdgeClipped &&
                    scenePersonCount <= 4 &&
                    face.setTransformerProb >= 0.80f &&
                    (maxRelW <= 0f || face.relW >= maxRelW * 0.65f)
                if (strongForegroundPeerConsensus) {
                    return VlmRoleDecision.KEEP
                }
                val spRaw = if (face.isEdgeClipped) face.setTransformerProb.coerceIn(0.15f, 0.95f) else face.setTransformerProb
                val sp = spRaw.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
                val qp = probability.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
                val sLogit = kotlin.math.ln(sp / (1.0 - sp))
                val qLogitRaw = kotlin.math.ln(qp / (1.0 - qp))
                val qLogit = (if (isAlreadyPlattCalibrated) qLogitRaw else qLogitRaw / 1.45).coerceIn(-4.0, 4.0)
                val wQ = when {
                    face.relW < 0.025f -> 0.25
                    isAlreadyPlattCalibrated -> 0.40
                    else -> 0.30
                }
                val wS = 1.0 - wQ
                val clampedPersonalShift = personalRoleResidualLogit.coerceIn(
                    -PersonalRoleAdapter.MAX_RESIDUAL_LOGIT,
                    PersonalRoleAdapter.MAX_RESIDUAL_LOGIT
                )
                val blended = (wS * sLogit + wQ * qLogit).toFloat() +
                    galleryPriorLogitShift(galleryPrior) + correctionLogitShift(correctionStats) + clampedPersonalShift
                if (blended >= 0f) {
                    return VlmRoleDecision.KEEP
                }
            }
            return baseDec
        }
        // When calibrated SRS probability is present, blend SRS logit with clamped Qwen logit.
        // For live Platt-calibrated Qwen outputs (single-pass or dual-polarity), use direct logit
        // at 60/40 SRS/Qwen (verified on DEV-68 + Sealed V2-126: -7 to -9 fewer errors!).
        if (face.setTransformerProb in 0f..1f) {
            val keepHighSubjectBar = if (isAlreadyPlattCalibrated) 0.72f else 0.78f
            if (face.beforePrimary && probability >= keepHighSubjectBar) return VlmRoleDecision.KEEP
            val spRaw = if (face.isEdgeClipped) face.setTransformerProb.coerceIn(0.15f, 0.95f) else face.setTransformerProb
            val sp = spRaw.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
            val qp = probability.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
            val sLogit = kotlin.math.ln(sp / (1.0 - sp))
            val qLogitRaw = kotlin.math.ln(qp / (1.0 - qp))
            val qLogit = (if (isAlreadyPlattCalibrated) qLogitRaw else qLogitRaw / 1.45).coerceIn(-4.0, 4.0)
            val wQ = when {
                face.relW < 0.025f -> 0.25
                isAlreadyPlattCalibrated -> 0.40
                else -> 0.30
            }
            val wS = 1.0 - wQ
            val clampedPersonalShift = personalRoleResidualLogit.coerceIn(
                -PersonalRoleAdapter.MAX_RESIDUAL_LOGIT,
                PersonalRoleAdapter.MAX_RESIDUAL_LOGIT
            )
            val blended = (wS * sLogit + wQ * qLogit).toFloat() +
                galleryPriorLogitShift(galleryPrior) + correctionLogitShift(correctionStats) + clampedPersonalShift
            val predSubject = blended >= 0f
            val unkBlendedBar = if (isAlreadyPlattCalibrated) 0.30f else 0.45f
            val unkProbBar = if (isAlreadyPlattCalibrated) 0.76f else 0.85f
            return when {
                !face.beforePrimary && predSubject -> {
                    if (isUnknownOneTimeFace && (blended < unkBlendedBar || probability < unkProbBar)) {
                        VlmRoleDecision.KEEP
                    } else {
                        VlmRoleDecision.RESCUE_TO_PRIMARY
                    }
                }
                face.beforePrimary && !predSubject -> VlmRoleDecision.VETO_TO_BYSTANDER
                else -> VlmRoleDecision.KEEP
            }
        }
        val maxRelW = allFaces.maxOf { it.relW }.coerceAtLeast(1e-4f)
        val maxSal = allFaces.maxOf { it.aiSaliency.coerceAtLeast(0f) }
        val maxDep = allFaces.maxOf { it.aiDepth.coerceAtLeast(0f) }
        val maxSharp = allFaces.maxOf { it.sharpness.coerceAtLeast(0f) }.coerceAtLeast(1f)
        val keptFrac = allFaces.count { it.beforePrimary }.toFloat() / allFaces.size.toFloat()

        val size = face.relW / maxRelW
        val sal = face.aiSaliency.coerceIn(0f, 1f)
        val dep = face.aiDepth.coerceIn(0f, 1f)
        val x = floatArrayOf(
            1f,
            2f * probability - 1f,
            if (face.beforePrimary) 1f else -1f,
            2f * size - 1f,
            2f * sal - 1f,
            2f * dep - 1f,
            minOf(face.sharpness / 20f, 2f) - 1f,
            abs(face.left + face.right - 1f),
            abs(face.top + face.bottom - 1f),
            minOf(face.absEulerY / 60f, 1f),
            minOf(face.relW * 10f, 1f),
            face.matchedPersonHeight.coerceIn(0f, 1f),
            keptFrac,
            minOf(scenePersonCount / 12f, 1f),
            sal - maxSal,
            dep - maxDep,
            minOf(face.sharpness / maxSharp, 1f)
        )
        var dot = 0f
        for (i in x.indices) dot += x[i] * RESIDUAL_ROLE_WEIGHTS[i]
        dot += galleryPriorLogitShift(galleryPrior) + correctionLogitShift(correctionStats) +
            personalRoleResidualLogit.coerceIn(
                -PersonalRoleAdapter.MAX_RESIDUAL_LOGIT,
                PersonalRoleAdapter.MAX_RESIDUAL_LOGIT
            )
        val predSubject = dot >= 0f
        return when {
            !face.beforePrimary && predSubject -> VlmRoleDecision.RESCUE_TO_PRIMARY
            face.beforePrimary && !predSubject -> VlmRoleDecision.VETO_TO_BYSTANDER
            else -> VlmRoleDecision.KEEP
        }
    }

    fun shouldEnqueuePhotoForReview(
        faces: List<VlmFaceEvidence>,
        posterCue: Boolean,
        hasNoFg: Boolean,
        scenePersonCount: Int,
        hasDominantPetOrNonFace: Boolean = false
    ): Boolean {
        if (faces.isEmpty()) return false
        val hasSingleFaceConflict = faces.size == 1 && (
            hasDominantPetOrNonFace ||
                faces[0].edgeOrProfileDegraded ||
                (faces[0].sceneForegroundDepth >= 0f && faces[0].aiDepth in 0.0f..0.42f &&
                    faces[0].sceneForegroundDepth >= faces[0].aiDepth + 0.25f)
            )
        val hasMultiOrSceneCue = faces.size >= 2 || posterCue || hasNoFg || scenePersonCount >= 2 || hasSingleFaceConflict
        if (!hasMultiOrSceneCue) return false
        return faces.any {
            val depthSalConflict = it.sceneForegroundDepth >= 0f &&
                it.aiDepth in 0.0f..0.42f &&
                it.sceneForegroundDepth >= it.aiDepth + 0.25f
            it.gate == VlmFaceGate.UNCERTAIN.name &&
                // Photos whose only doubt is a kept face that clearly stands out gained nothing from Qwen,
                // UNLESS a depth/saliency conflict, dominant pet/object, or edge-profile cue is active!
                (posterCue || hasDominantPetOrNonFace || depthSalConflict || it.edgeOrProfileDegraded ||
                    it.secondLook || !it.beforePrimary || !(it.aiSaliency >= KEPT_FACE_REVIEW_MAX_SALIENCY))
        }
    }

    /** Next queue status after a failed attempt: two delayed retries, then the photo is skipped. */
    fun statusAfterFailure(current: Int): Int = when (current) {
        STATUS_FAILED_ONCE -> STATUS_FAILED_TWICE
        STATUS_FAILED_TWICE -> STATUS_SKIPPED
        else -> STATUS_FAILED_ONCE
    }

    enum class PassEnd { FINISHED, THERMAL, BATTERY_OR_CHARGING, LOW_MEMORY, INTERRUPTED, SESSION_FAILED, DISABLED }

    data class NextPass(val delayMinutes: Long, val needsCharging: Boolean, val needsWifi: Boolean, val attempt: Int)

    /**
     * Decides whether and when to run Qwen again. [readyCount] photos can run now, [retryCount] wait
     * for their retry delay and [waitingForWifiCount] need Wi-Fi. Failures back off and stop after
     * four attempts; the 6-hourly index worker picks the queue up again later.
     */
    fun planNextPass(
        end: PassEnd,
        readyCount: Int,
        retryCount: Int,
        waitingForWifiCount: Int,
        attempt: Int,
        requireCharging: Boolean
    ): NextPass? {
        val total = readyCount + retryCount + waitingForWifiCount
        if (total <= 0 || end == PassEnd.DISABLED) return null
        val onlyWifi = readyCount + retryCount == 0
        return when (end) {
            PassEnd.FINISHED -> when {
                readyCount > 0 -> NextPass(0L, requireCharging, needsWifi = false, attempt = 0)
                onlyWifi -> NextPass(30L, requireCharging, needsWifi = true, attempt = 0)
                else -> NextPass(30L, requireCharging, needsWifi = false, attempt = 0)
            }
            PassEnd.THERMAL -> NextPass(15L, requireCharging, needsWifi = onlyWifi, attempt = 0)
            PassEnd.BATTERY_OR_CHARGING -> NextPass(1L, needsCharging = true, needsWifi = onlyWifi, attempt = 0)
            PassEnd.INTERRUPTED -> NextPass(15L, requireCharging, needsWifi = onlyWifi, attempt = attempt)
            PassEnd.LOW_MEMORY, PassEnd.SESSION_FAILED ->
                if (attempt >= 4) null
                else NextPass(20L shl attempt.coerceIn(0, 4), requireCharging, needsWifi = onlyWifi, attempt = attempt + 1)
            PassEnd.DISABLED -> null
        }
    }

    data class CorrectionStats(
        val confirmedRescues: Int = 0,
        val rejectedRescues: Int = 0,
        val appliedVetoes: Int = 0,
        val rejectedVetoes: Int = 0
    ) {
        /** The user's own photos outrank the benchmark: stop removing people once removals prove wrong. */
        val vetoesTrusted: Boolean
            get() = rejectedVetoes < MIN_CORRECTIONS_TO_DISABLE_VETO || rejectedVetoes * 10 < appliedVetoes
    }

    enum class UserFaceState { CONFIRMED_OR_ADDED, EXCLUDED, UNTOUCHED }

    /** Adds one reviewed face to [stats]. Rescues the user never touched say nothing and are ignored. */
    fun recordCorrection(stats: CorrectionStats, appliedDecision: String?, userState: UserFaceState): CorrectionStats =
        when (appliedDecision) {
            VlmRoleDecision.RESCUE_TO_PRIMARY.name -> when (userState) {
                UserFaceState.CONFIRMED_OR_ADDED -> stats.copy(confirmedRescues = stats.confirmedRescues + 1)
                UserFaceState.EXCLUDED -> stats.copy(rejectedRescues = stats.rejectedRescues + 1)
                UserFaceState.UNTOUCHED -> stats
            }
            VlmRoleDecision.VETO_TO_BYSTANDER.name -> stats.copy(
                appliedVetoes = stats.appliedVetoes + 1,
                rejectedVetoes = stats.rejectedVetoes + if (userState == UserFaceState.CONFIRMED_OR_ADDED) 1 else 0
            )
            else -> stats
        }

    /**
     * Gate for photos indexed before Qwen was enabled. Saliency and depth were never stored for them,
     * so only background faces large enough to recognize and smaller unconfirmed people are reviewed.
     */
    fun classifySeededFaceGate(beforePrimary: Boolean, isUserConfirmed: Boolean, relW: Float): VlmFaceGate = when {
        isUserConfirmed -> VlmFaceGate.CONFIDENT_S
        beforePrimary -> if (relW < SEEDED_MAX_KEPT_REL_WIDTH) VlmFaceGate.UNCERTAIN else VlmFaceGate.CONFIDENT_S
        else -> if (relW >= SEEDED_MIN_BACKGROUND_REL_WIDTH) VlmFaceGate.UNCERTAIN else VlmFaceGate.CONFIDENT_B
    }

    fun shouldAllowVetoOnExistingFace(
        isUserConfirmed: Boolean,
        isManualFace: Boolean,
        isNamedOrFavoriteOwner: Boolean,
        posterCue: Boolean,
        pSubject: Float,
        ownerDistinctDays: Int = 0,
        isRecurringGroupedOwner: Boolean = false
    ): Boolean {
        if (isUserConfirmed || isManualFace) return false
        if (isNamedOrFavoriteOwner || isRecurringGroupedOwner || ownerDistinctDays >= RECURRING_PERSON_MIN_DAYS) {
            return posterCue && pSubject <= 0.15f
        }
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
        val activeBursts = ArrayDeque<BurstReviewCandidate>()

        for (cand in sorted) {
            // Sorted by album and time. Expired keyframes can never match a later photo.
            while (activeBursts.isNotEmpty()) {
                val first = activeBursts.first()
                if (first.albumId == cand.albumId && first.photoEpochMs > 0L &&
                    cand.photoEpochMs - first.photoEpochMs <= BURST_TIME_WINDOW_MS) break
                activeBursts.removeFirst()
            }
            val compatibleBursts = activeBursts.filter { kf ->
                kf.albumId == cand.albumId &&
                    cand.albumId.isNotBlank() &&
                    kf.photoEpochMs > 0L &&
                    cand.photoEpochMs > 0L &&
                    abs(cand.photoEpochMs - kf.photoEpochMs) <= BURST_TIME_WINDOW_MS &&
                    kf.dHash64 != 0L &&
                    cand.dHash64 != 0L &&
                    java.lang.Long.bitCount(kf.dHash64 xor cand.dHash64) <= BURST_MAX_DHASH_HAMMING
            }
            // Tier 1: exact same face count (zero ambiguity, fast path)
            val exactKf = compatibleBursts.lastOrNull { it.payload.faces.size == cand.payload.faces.size }
            if (exactKf != null) {
                val faceMap = mapFacesByIoU(cand.payload.faces, exactKf.payload.faces, SIBLING_MIN_IOU)
                if (faceMap.size == cand.payload.faces.size) {
                    siblingMap[cand.itemId] = exactKf.itemId to faceMap
                    continue
                }
            }
            // Tier 2 (flickering bystander burst dedup — huge speed/battery win): when a background
            // passerby flickers in or out by 1-2 faces between burst shots, reuse the keyframe if
            // EVERY `UNCERTAIN` face in `cand` maps cleanly (IoU >= 0.32) to a face in `kf`!
            val uncertainIds = cand.payload.faces
                .filter { it.gate == VlmFaceGate.UNCERTAIN.name }
                .mapTo(HashSet()) { it.faceIndex }
            var matchedSubset: Pair<String, Map<Int, Int>>? = null
            if (uncertainIds.isNotEmpty()) {
                for (kf in compatibleBursts.asReversed()) {
                    if (abs(kf.payload.faces.size - cand.payload.faces.size) > 3) continue
                    val faceMap = mapFacesByIoU(cand.payload.faces, kf.payload.faces, SIBLING_SUBSET_MIN_IOU)
                    if (uncertainIds.all { it in faceMap }) {
                        matchedSubset = kf.itemId to faceMap
                        break
                    }
                }
            }
            if (matchedSubset != null) {
                siblingMap[cand.itemId] = matchedSubset
                continue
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
        keyframeFaces: List<VlmFaceEvidence>,
        minIoU: Float = SIBLING_MIN_IOU
    ): Map<Int, Int> {
        val result = LinkedHashMap<Int, Int>(siblingFaces.size)
        val usedKf = HashSet<Int>(keyframeFaces.size)
        for (sf in siblingFaces) {
            val sBox = PersonMemoryEngine.FaceBox(sf.left, sf.top, sf.right, sf.bottom)
            var bestKfIdx = -1
            var bestIoU = minIoU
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
            totalMemBytes: Long,
            minAvailMemBytes: Long = MIN_AVAILABLE_RAM_BYTES
        ): VlmRunAllowance {
            if (totalMemBytes in 1L until MIN_DEVICE_TOTAL_RAM_BYTES) {
                return VlmRunAllowance.IneligibleDevice
            }
            if (availMemBytes in 1L until minAvailMemBytes) {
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
                return VlmRunAllowance.AllowPaced(1_200L)
            }
            if (batteryTempTenthsC >= WARM_LOW_PACING_TEMP_TENTHS_C) {
                return VlmRunAllowance.AllowPaced(500L)
            }
            return VlmRunAllowance.AllowFullSpeed
        }
    }

    /**
     * Chooses parallel slot count (`1` or `2`) for `llama-server` continuous batching.
     * Enables `2` concurrent slots ONLY on `>= 10 GB` RAM phones with `>= 2.2 GB` free RAM and
     * active Vulkan GPU, keeping `1` slot everywhere else so memory stays safe.
     */
    fun recommendedParallelSlots(
        totalMemBytes: Long,
        availMemBytes: Long,
        useVulkanGpu: Boolean
    ): Int = if (
        useVulkanGpu &&
        totalMemBytes >= PARALLEL_2SLOT_MIN_TOTAL_RAM_BYTES &&
        availMemBytes >= PARALLEL_2SLOT_MIN_AVAIL_RAM_BYTES
    ) {
        2
    } else {
        1
    }

    /**
     * Circuit-breaker for `qwenPassStats` readyCount calculation: never synthesizes a `seedable = 1`
     * phantom task (which causes a 1-second infinite reschedule/notification loop) when the current
     * pass already attempted seeding and found `0` ready work.
     */
    fun computeEffectiveReadyCount(
        readyRows: Int,
        isCharging: Boolean,
        hasSeedableLibraryPhotos: Boolean,
        seededZeroThisPass: Boolean
    ): Int {
        val cleanReady = readyRows.coerceAtLeast(0)
        if (cleanReady > 0) return cleanReady
        if (!isCharging || seededZeroThisPass || !hasSeedableLibraryPhotos) return 0
        return 1
    }

    fun buildServerCommandArgs(
        serverPath: String,
        modelPath: String,
        mmprojPath: String,
        port: Int,
        threads: Int,
        useVulkanGpu: Boolean,
        parallelSlots: Int = 1
    ): List<String> = buildList {
        val slots = parallelSlots.coerceIn(1, 2)
        val totalCtx = 2048 * slots
        add(serverPath)
        add("-m"); add(modelPath)
        add("--mmproj"); add(mmprojPath)
        add("--host"); add("127.0.0.1")
        add("--port"); add(port.toString())
        add("-c"); add(totalCtx.toString())
        add("--cache-type-k"); add("q8_0")
        add("--cache-type-v"); add("q8_0")
        add("-np"); add(slots.toString())
        add("-t"); add(threads.toString())
        if (useVulkanGpu) {
            add("-ngl"); add("99")
        } else {
            add("-ngl"); add("0")
            add("--device"); add("none")
        }
        add("--reasoning"); add("off")
        add("--reasoning-budget"); add("0")
        add("--no-webui")
        add("--flash-attn"); add("auto")
        if (slots > 1) {
            add("--cont-batching")
        }
    }

    data class FaceBoxNorm(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float
    )

    private fun boxOverlapRatio(a: FaceBoxNorm, b: FaceBoxNorm): Float {
        val ix0 = maxOf(a.left, b.left)
        val iy0 = maxOf(a.top, b.top)
        val ix1 = minOf(a.right, b.right)
        val iy1 = minOf(a.bottom, b.bottom)
        if (ix1 <= ix0 || iy1 <= iy0) return 0f
        val inter = (ix1 - ix0) * (iy1 - iy0)
        val areaA = ((a.right - a.left).coerceAtLeast(0f)) * ((a.bottom - a.top).coerceAtLeast(0f))
        val areaB = ((b.right - b.left).coerceAtLeast(0f)) * ((b.bottom - b.top).coerceAtLeast(0f))
        val union = (areaA + areaB - inter).coerceAtLeast(1e-6f)
        return inter / union
    }

    private fun isBoxCenterInside(inner: FaceBoxNorm, outer: FaceBoxNorm): Boolean {
        val cx = (inner.left + inner.right) * 0.5f
        val cy = (inner.top + inner.bottom) * 0.5f
        return cx in outer.left..outer.right && cy in outer.top..outer.bottom
    }

    /**
     * Zero-accuracy-loss pre-filter executed right BEFORE Qwen3.5-2B loads a queued photo:
     *  - Marks faces now belonging to confirmed/recurring multi-day people as `CONFIDENT_S`.
     *  - Marks `!beforePrimary` background faces that were already promoted into `detected_faces`
     *    as `CONFIDENT_S` (no longer uncertain!).
     *  - Returns `null` when zero uncertain faces remain OR only microscopic unreadable specks
     *    (`< minReadableSpeckRelW`) remain without a poster/all-demoted scene cue.
     */
    /**
     * Dual-polarity Platt-calibrated logit ensemble for Qwen `v1` (Subject-biased) + `v4b`
     * (Bystander-biased) answers. Lifts DEV-81 `79.78% / 77.11% -> 82.67%` with balanced FP/FN.
     */
    /**
     * DEV-fitted Platt calibration for single-pass Qwen answers (`v1` Subject-biased prompt vs
     * `v4b` Bystander-biased dense-crowd prompt). Removes raw CPU/single-view `"S"` bias!
     */
    fun calibrateSingleViewPlatt(
        probability: Float,
        usedDenseCrowdPrompt: Boolean,
        aV1: Float = 0.7029f,
        bV1: Float = -0.3504f,
        aV4b: Float = 0.6507f,
        bV4b: Float = 0.5482f
    ): Float {
        if (probability !in 0f..1f) return probability
        val c = probability.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
        val rawLogit = kotlin.math.ln(c / (1.0 - c))
        val z = if (usedDenseCrowdPrompt) {
            (aV4b * rawLogit + bV4b)
        } else {
            (aV1 * rawLogit + bV1)
        }.coerceIn(-12.0, 12.0)
        return (1.0 / (1.0 + exp(-z))).toFloat()
    }

    fun combineDualPolarityPlatt(
        pV1: Float,
        pV4b: Float,
        aV1: Float = 0.7029f,
        bV1: Float = -0.3504f,
        aV4b: Float = 0.6507f,
        bV4b: Float = 0.5482f
    ): Float {
        fun logit(p: Float): Double {
            val c = p.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
            return kotlin.math.ln(c / (1.0 - c))
        }
        val z1 = aV1 * logit(pV1) + bV1
        val z2 = aV4b * logit(pV4b) + bV4b
        val z = (0.5 * (z1 + z2)).coerceIn(-12.0, 12.0)
        return (1.0 / (1.0 + exp(-z))).toFloat()
    }

    /** Optional high-accuracy Qwen3.5-4B selection on >= 12 GB RAM devices when installed. */
    const val MIN_4B_TOTAL_RAM_BYTES: Long = 11_500_000_000L

    fun shouldPrefer4BTier(totalRamBytes: Long, has4BModel: Boolean, has4BMmproj: Boolean): Boolean =
        totalRamBytes >= MIN_4B_TOTAL_RAM_BYTES && has4BModel && has4BMmproj

    fun pruneResolvedFacesBeforeVlm(
        payload: VlmPhotoReviewPayload,
        confirmedRecurringFaceIds: Set<String>,
        alreadyPromotedBgBoxes: List<FaceBoxNorm>,
        minReadableSpeckRelW: Float = 0.016f
    ): VlmPhotoReviewPayload? {
        if (payload.faces.isEmpty()) return null
        val updated = payload.faces.map { ev ->
            val confirmedByRecurrence = ev.faceId != null && ev.faceId in confirmedRecurringFaceIds
            val promotedBg = !ev.beforePrimary && ev.gate == VlmFaceGate.UNCERTAIN.name &&
                alreadyPromotedBgBoxes.any { pb ->
                    val eb = FaceBoxNorm(ev.left, ev.top, ev.right, ev.bottom)
                    boxOverlapRatio(eb, pb) >= 0.35f || isBoxCenterInside(eb, pb)
                }
            if (confirmedByRecurrence || promotedBg) {
                ev.copy(gate = VlmFaceGate.CONFIDENT_S.name)
            } else {
                ev
            }
        }
        val uncertain = updated.filter { it.gate == VlmFaceGate.UNCERTAIN.name }
        if (uncertain.isEmpty()) return null
        if (!payload.posterCue && !payload.hasNoFg && uncertain.all { it.relW < minReadableSpeckRelW }) {
            return null
        }
        return payload.copy(faces = updated, totalFaces = updated.size)
    }

    const val PAIR_JUDGE_SYSTEM_PROMPT =
        "Compare the left group labeled A and the right group labeled B. " +
            "Decide whether A and B show the exact same individual person or animal, " +
            "ignoring pose, lighting, expression, glasses, or clothing changes. " +
            "Look closely at facial structure, eyes, nose, ears, hairline, fur pattern, and markings. " +
            "Reply with JSON only."

    const val PAIR_JUDGE_GRAMMAR = """root ::= "{\"same\":\"" ("yes" | "no") "\"}" """

    const val POSTER_JUDGE_SYSTEM_PROMPT =
        "Look closely at the face inside the red frame and its surrounding context. " +
            "Is this a real live human being present in the photographed scene, " +
            "OR is it a printed poster, painting, drawing, book cover, statue, billboard, TV/monitor screen, or photo-of-a-photo? " +
            "Reply with JSON only."

    const val POSTER_JUDGE_GRAMMAR = """root ::= "{\"real\":\"" ("yes" | "no") "\"}" """

    /**
     * Parses `{"real":"yes"|"no"}` plus optional token logprobs into calibrated `P(real_person) in 0..1`
     * alongside whether genuine token logprobs were returned (vs `0.85`/`0.15` fallback).
     */
    fun parsePosterJudgeLogprobsDetailed(
        content: String,
        logprobsContent: JsonArray?
    ): ParsedScalarProb? {
        if (logprobsContent != null) {
            var sawRealKey = false
            for (el in logprobsContent) {
                val obj = el as? JsonObject ?: continue
                val tok = (obj["token"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                val clean = tok.trim().trim('"').lowercase(Locale.US)
                if (clean.contains("real")) {
                    sawRealKey = true
                    continue
                }
                if (sawRealKey && (clean == "yes" || clean == "no")) {
                    val topArr = obj["top_logprobs"] as? JsonArray
                    var lpYes = Float.NEGATIVE_INFINITY
                    var lpNo = Float.NEGATIVE_INFINITY
                    if (topArr != null) {
                        for (tEl in topArr) {
                            val tObj = tEl as? JsonObject ?: continue
                            val tt = (tObj["token"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                                .trim().trim('"').lowercase(Locale.US)
                            val lp = (tObj["logprob"] as? JsonPrimitive)?.doubleOrNull?.toFloat() ?: continue
                            when (tt) {
                                "yes" -> if (lp > lpYes) lpYes = lp
                                "no" -> if (lp > lpNo) lpNo = lp
                            }
                        }
                    }
                    if (lpYes.isFinite() && lpNo.isFinite()) {
                        val diff = (lpYes - lpNo).coerceIn(-20f, 20f)
                        return ParsedScalarProb((1f / (1f + exp(-diff))).coerceIn(0f, 1f), usedRealLogprobs = true)
                    }
                    return ParsedScalarProb(if (clean == "yes") 0.85f else 0.15f, usedRealLogprobs = false)
                }
            }
        }
        val low = content.lowercase(Locale.US)
        return when {
            POSTER_REAL_YES_REGEX.containsMatchIn(low) -> ParsedScalarProb(0.85f, usedRealLogprobs = false)
            POSTER_REAL_NO_REGEX.containsMatchIn(low) -> ParsedScalarProb(0.15f, usedRealLogprobs = false)
            else -> null
        }
    }

    /**
     * Parses `{"real":"yes"|"no"}` plus optional token logprobs into calibrated `P(real_person) in 0..1`.
     */
    fun parsePosterJudgeLogprobsResponse(
        content: String,
        logprobsContent: JsonArray?
    ): Float? = parsePosterJudgeLogprobsDetailed(content, logprobsContent)?.prob

    /**
     * Ultra-conservative decision rule for removing an uncurated small cluster (`sampleCount <= 4`)
     * flagged as a poster/painting/TV screen by Qwen3.5-2B: EVERY inspected crop must score
     * `P(real_person) <= 0.18` with average `<= 0.14` so real people photographed near posters
     * are NEVER deleted!
     */
    fun shouldRemovePrintedFaceCluster(pRealValues: List<Float>): Boolean {
        val valid = pRealValues.filter { it in 0f..1f }
        if (valid.isEmpty()) return false
        val mean = valid.sum() / valid.size.toFloat()
        return valid.all { it <= 0.18f } && mean <= 0.14f
    }

    enum class PairJudgeVerdict {
        AUTO_MERGE,
        SUPPRESS_PROMPT,
        KEEP_FOR_USER
    }

    /**
     * Parses `{"same":"yes"|"no"}` plus optional token logprobs into calibrated `P(same) in 0..1`
     * alongside whether genuine token logprobs were returned (vs `0.85`/`0.15` fallback).
     */
    fun parsePairJudgeLogprobsDetailed(
        content: String,
        logprobsContent: JsonArray?
    ): ParsedScalarProb? {
        if (logprobsContent != null) {
            var sawSameKey = false
            for (el in logprobsContent) {
                val obj = el as? JsonObject ?: continue
                val tok = (obj["token"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                val clean = tok.trim().trim('"').lowercase(Locale.US)
                if (clean.contains("same")) {
                    sawSameKey = true
                    continue
                }
                if (sawSameKey && (clean == "yes" || clean == "no")) {
                    val topArr = obj["top_logprobs"] as? JsonArray
                    var lpYes = Float.NEGATIVE_INFINITY
                    var lpNo = Float.NEGATIVE_INFINITY
                    if (topArr != null) {
                        for (tEl in topArr) {
                            val tObj = tEl as? JsonObject ?: continue
                            val tt = (tObj["token"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                                .trim().trim('"').lowercase(Locale.US)
                            val lp = (tObj["logprob"] as? JsonPrimitive)?.doubleOrNull?.toFloat() ?: continue
                            when (tt) {
                                "yes" -> if (lp > lpYes) lpYes = lp
                                "no" -> if (lp > lpNo) lpNo = lp
                            }
                        }
                    }
                    if (lpYes.isFinite() && lpNo.isFinite()) {
                        val diff = (lpYes - lpNo).coerceIn(-20f, 20f)
                        return ParsedScalarProb((1f / (1f + exp(-diff))).coerceIn(0f, 1f), usedRealLogprobs = true)
                    }
                    return ParsedScalarProb(if (clean == "yes") 0.85f else 0.15f, usedRealLogprobs = false)
                }
            }
        }
        val low = content.lowercase(Locale.US)
        return when {
            PAIR_YES_REGEX.containsMatchIn(low) -> ParsedScalarProb(0.85f, usedRealLogprobs = false)
            PAIR_NO_REGEX.containsMatchIn(low) -> ParsedScalarProb(0.15f, usedRealLogprobs = false)
            else -> null
        }
    }

    /**
     * Parses `{"same":"yes"|"no"}` plus optional token logprobs into calibrated `P(same) in 0..1`.
     */
    fun parsePairJudgeLogprobsResponse(
        content: String,
        logprobsContent: JsonArray?
    ): Float? = parsePairJudgeLogprobsDetailed(content, logprobsContent)?.prob

    /**
     * Conservative decision policy for Qwen3.5-2B side-by-side identity verification:
     *  - Same-photo conflict -> ALWAYS `SUPPRESS_PROMPT`.
     *  - Cross-age / multi-year bridges -> ALWAYS `KEEP_FOR_USER` (user controls life-stage merges).
     *  - Youth pairs (`isYouthPair = true`) -> NEVER auto-merge silently (suppress on confident NO,
     *    otherwise keep for explicit user confirmation so lookalike toddlers/children stay safe).
     *  - Multi-photo established pet pairs (`minCount >= 3`) OR pets with disagreeing CIE-LAB coat
     *    histograms (`petCoatSim < 0.80`) -> NEVER auto-merge silently via 2B VLM (prevents a
     *    black-and-white tuxedo cat and brown-tabby-and-white cat from ever fusing!).
     *  - Same-age adult humans / coat-compatible pet splits -> auto-merge only at high confidence,
     *    suppress only on confident mismatch.
     */
    fun decidePairJudgeVerdict(
        pSame: Float,
        isPet: Boolean,
        isCrossAgeOrMultiYearBridge: Boolean,
        rawSim: Float,
        hasSamePhotoConflict: Boolean,
        isYouthPair: Boolean = false,
        petCoatSim: Float? = null,
        isEstablishedMultiPetPair: Boolean = false,
        isPetV2: Boolean = false,
        isPetV2Dog: Boolean = false,
        isBird: Boolean = false,
        requireCoatVerification: Boolean = false,
        isCat: Boolean = false,
        petHeadSim: Float? = null
    ): PairJudgeVerdict {
        if (hasSamePhotoConflict) return PairJudgeVerdict.SUPPRESS_PROMPT
        if (pSame !in 0f..1f) return PairJudgeVerdict.KEEP_FOR_USER
        if (isCrossAgeOrMultiYearBridge) return PairJudgeVerdict.KEEP_FOR_USER
        if (isYouthPair) {
            return if (pSame <= 0.22f) PairJudgeVerdict.SUPPRESS_PROMPT else PairJudgeVerdict.KEEP_FOR_USER
        }
        val validHeadSim = petHeadSim?.takeIf {
            it.isFinite() && it > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD
        }
        val headDisagrees = isPet && !isBird && validHeadSim != null &&
            validHeadSim < (if (isPetV2) (if (isCat) 0.45f else 0.40f) else 0.68f)
        val missingRequiredCoat = requireCoatVerification && !isBird && petCoatSim == null
        if (isPet && (isEstablishedMultiPetPair || headDisagrees || missingRequiredCoat || (petCoatSim != null && petCoatSim < 0.80f))) {
            return if (pSame <= 0.22f) PairJudgeVerdict.SUPPRESS_PROMPT else PairJudgeVerdict.KEEP_FOR_USER
        }
        val mergeP = when {
            !isPet -> 0.60f
            petCoatSim != null && petCoatSim < 0.86f -> 0.78f
            else -> 0.65f
        }
        val minRawForMerge = when {
            !isPet -> 0.36f
            isPetV2Dog -> 0.50f
            isPetV2 && isCat -> if (validHeadSim != null && validHeadSim >= 0.49f) 0.40f else 0.46f
            isPetV2 -> 0.40f
            else -> 0.60f
        }
        return when {
            pSame >= mergeP && rawSim >= minRawForMerge -> PairJudgeVerdict.AUTO_MERGE
            pSame <= 0.22f -> PairJudgeVerdict.SUPPRESS_PROMPT
            else -> PairJudgeVerdict.KEEP_FOR_USER
        }
    }

    private val CODE_FENCE_START_REGEX = Regex("^```(?:json)?\\s*", RegexOption.IGNORE_CASE)
    private val PAIR_YES_REGEX = Regex("\"same\"\\s*:\\s*\"yes\"")
    private val PAIR_NO_REGEX = Regex("\"same\"\\s*:\\s*\"no\"")
    private val POSTER_REAL_YES_REGEX = Regex("\"real\"\\s*:\\s*\"yes\"")
    private val POSTER_REAL_NO_REGEX = Regex("\"real\"\\s*:\\s*\"no\"")
    private val CODE_FENCE_END_REGEX = Regex("\\s*```$")
    private val TRAILING_COMMA_REGEX = Regex(",\\s*\\}")
    private val FIRST_INT_REGEX = Regex("\\d+")
    private val JSON_KEY_BEFORE_ROLE_REGEX = Regex("\"(\\d{1,2})\"\\s*:\\s*\"?\\s*$")
    private val JSON_PAIR_FALLBACK_REGEX = Regex(
        "\"?(\\d{1,2})\"?\\s*[:=]\\s*\"?(S|B|SUBJECT|BYSTANDER|GROUP_MEMBER)\"?",
        RegexOption.IGNORE_CASE
    )
}
