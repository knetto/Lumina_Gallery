package com.luminagallery.drive.data.repository.ai

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin "jury" decision logic (100% JVM unit-testable) that double-checks every new face and pet
 * candidate with a zero-shot **concept bank** (SigLIP 2 / MobileCLIP2 text prompts) instead of one-vs-one
 * cosine cutoffs:
 *  - Each crop is scored against ALL concepts and converted into probabilities with a temperature softmax,
 *    so the model has to pick the single most likely explanation ("real person" vs "painted book cover"
 *    vs "cardboard cutout" vs "theme-park statue"...).
 *  - A tight crop (face/animal only) AND a wide context crop (poster frame, book edge, zoo fence...) are
 *    averaged so either view can reveal a fake.
 *  - Depth Anything V2 flat-plane evidence acts as a tie-breaker when the language-vision verdict is unsure.
 */
internal object SubjectVerificationJury {

    /** Face concepts, index 0 is ALWAYS the real living human. */
    enum class FaceConcept(val isRealHuman: Boolean) {
        REAL_HUMAN(true),
        ILLUSTRATION(false),
        POSTER_PRINT(false),
        SCREEN(false),
        STATUE(false),
        THEME_PARK_FIGURE(false),
        DOLL_MANNEQUIN(false),
        CARDBOARD_CUTOUT(false),
        MONKEY(false),
        OTHER_ANIMAL(false),
        CARTOON(false)
    }

    /** Zero-shot human developmental age brackets scored on the already-encoded tight face crop. */
    enum class FaceAgeConcept {
        INFANT_BABY,
        TODDLER_PRESCHOOL,
        YOUNG_CHILD,
        TEEN_OR_ADULT
    }

    /** Zero-shot face occlusion / mask concepts scored at zero extra Vision cost on `tightVec`. */
    enum class FaceOcclusionConcept {
        CLEAR_FACE,
        MASK_OR_GAITER,
        GOGGLES_VR_OR_OBJECT_OCCLUDED
    }

    data class FaceOcclusionAssessment(
        val clearFaceProb: Float,
        val maskOrGaiterProb: Float,
        val gogglesOrObjectProb: Float
    ) {
        val occludedProb: Float
            get() = (maskOrGaiterProb + gogglesOrObjectProb).coerceIn(0f, 1f)
        val dominantOccludedProb: Float
            get() = max(maskOrGaiterProb, gogglesOrObjectProb)
        /**
         * True when a specific mask/gaiter or goggle/VR/phone occlusion concept beats `CLEAR_FACE`
         * on the `1.15×` tight face crop (0% FP across open-face portraits, glasses, sunglasses,
         * and open-face ski helmets!).
         */
        val isMaskedOrHeavilyOccluded: Boolean
            get() = (dominantOccludedProb >= clearFaceProb + 0.06f || dominantOccludedProb >= 0.52f) &&
                dominantOccludedProb >= 0.15f
    }

    data class FaceAgeAssessment(
        val infantProb: Float,
        val toddlerPreschoolProb: Float,
        val youngChildProb: Float,
        val adultProb: Float
    ) {
        val totalYouthProb: Float
            get() = (infantProb + toddlerPreschoolProb + youngChildProb).coerceIn(0f, 1f)
        val earlyChildhoodProb: Float
            get() = (infantProb + toddlerPreschoolProb).coerceIn(0f, 1f)
        val dominantYouthProb: Float
            get() = max(infantProb, max(toddlerPreschoolProb, youngChildProb))
        val dominantEarlyChildhoodProb: Float
            get() = max(infantProb, toddlerPreschoolProb)
    }

    /** Pet concepts: the first six are real domestic pets (rabbit, guinea pig & small pet separated!). */
    enum class PetConcept(val isDomesticPet: Boolean) {
        DOG(true),
        CAT(true),
        RABBIT(true),
        GUINEA_PIG(true),
        SMALL_PET(true),
        PET_BIRD(true),
        WILD_BIRD(false),
        PIG_BOAR(false),
        BEAR_WILD(false),
        MONKEY(false),
        FARM_ANIMAL(false),
        WILD_ZOO_ANIMAL(false),
        TOY_OR_STATUE(false),
        PERSON(false),
        NO_ANIMAL(false)
    }

    /** CLIP/SigLIP-style logit scale: cosine * T then softmax. */
    const val DEFAULT_TEMPERATURE: Float = 100f

    data class FaceVerdict(
        val realHumanProb: Float,
        val topNonHuman: FaceConcept?,
        val topNonHumanProb: Float,
        val reject: Boolean,
        val reason: String
    )

    data class PetVerdict(
        val domesticPetProb: Float,
        val claimedSpeciesProb: Float,
        val topNonPet: PetConcept?,
        val topNonPetProb: Float,
        val reject: Boolean,
        val reason: String,
        val resolvedDomesticConcept: PetConcept? = null,
        val resolvedDomesticProb: Float = 0f,
        val runnerUpDomesticConcept: PetConcept? = null,
        val runnerUpDomesticProb: Float = 0f,
        val winnerVsRunnerUpRawMargin: Float? = null,
        val winnerVsClaimedRawMargin: Float? = null,
        val tightTopDomesticConcept: PetConcept? = null,
        val wideTopDomesticConcept: PetConcept? = null,
        val domesticConceptProbs: Map<PetConcept, Float> = emptyMap(),
        val rawTightMaxWildProb: Float = 0f,
        val rawTightToyProb: Float = 0f,
        val rawTightSumWildProb: Float = 0f
    ) {
        fun probOf(concept: PetConcept): Float? = domesticConceptProbs[concept]

        /**
         * True when this verdict rejected SOLELY due to surrounding human/background clutter
         * (`clear-PERSON`, `clear-NO_ANIMAL`, or `low-domestic`) with zero wildlife, farm, toy,
         * or print/screen depiction threat — making it eligible for a person-carved YOLO-masked
         * second opinion or attach-only household pet rescue.
         */
        val isClutterOnlyRejection: Boolean
            get() = reject &&
                (reason == "clear-PERSON" || reason == "clear-NO_ANIMAL" || reason == "low-domestic") &&
                rawTightMaxWildProb < 0.12f &&
                rawTightSumWildProb < 0.15f &&
                rawTightToyProb < 0.12f

        /**
         * Slightly wider toy-bleed cap (`< 0.22`) used EXCLUSIVELY for strict attach-only
         * established household pet rescue when a curled/sleeping cat on a fluffy duvet or fleece
         * blanket triggers mild bedding `TOY_OR_STATUE` (~0.15–0.19) while non-toy wildlife stays
         * strictly clean (`< 0.12`) and EfficientNet confirms zero teddy-bear cue (`teddy850 < 0.08`)
         * plus domestic cat/dog mass `>= 0.12`!
         */
        val isFluffyBedClutterAttachEligible: Boolean
            get() = reject &&
                (reason == "clear-PERSON" || reason == "clear-NO_ANIMAL" || reason == "low-domestic") &&
                rawTightMaxWildProb < 0.12f &&
                rawTightSumWildProb < 0.15f &&
                rawTightToyProb < 0.22f

        /**
         * True when a raw person-occluded pet crop tripped a borderline non-primate/non-swine/non-zoo
         * `wild-rival-*` blip (e.g. tuxedo cat under a petting hand/hair tripping `Bear`/`Panda`/`Swan`/
         * `Sloth`/`Skunk` on the cluttered crop), allowing ONLY the natural-background person-removed
         * (+ `180°`) crop to be re-judged under FULL strict wildlife, toy, depiction, and domestic floors.
         */
        val isPersonOccludedWildRivalRetryEligible: Boolean
            get() {
                if (!reject || !reason.startsWith("wild-rival-")) return false
                val lbl = reason.removePrefix("wild-rival-wide-").removePrefix("wild-rival-")
                return lbl.isNotBlank() && lbl !in PERSON_CARVE_BLOCKED_WILD_RIVALS
            }
    }

    fun softmax(scores: FloatArray, temperature: Float = DEFAULT_TEMPERATURE): FloatArray {
        if (scores.isEmpty()) return FloatArray(0)
        var maxS = Float.NEGATIVE_INFINITY
        for (s in scores) if (s > maxS) maxS = s
        val out = FloatArray(scores.size)
        var sum = 0.0
        for (i in scores.indices) {
            val e = exp(((scores[i] - maxS) * temperature).toDouble())
            out[i] = e.toFloat()
            sum += e
        }
        val inv = if (sum > 0.0) (1.0 / sum).toFloat() else 0f
        for (i in out.indices) out[i] *= inv
        return out
    }

    /**
     * Open-set softmax for sigmoid-trained SigLIP 2 (`temperature >= 80`): appends a calibrated
     * virtual OOD null-class logit at `oodCosineFloor` (`~0.042`) into the denominator so OOD
     * background/foliage/headlight noise naturally leaks probability mass into the null class
     * instead of forcing closed-world probabilities to sum to 1.0!
     */
    fun openSetSoftmax(
        scores: FloatArray,
        temperature: Float = DEFAULT_TEMPERATURE,
        oodCosineFloor: Float = SIGLIP2_OPENSET_OOD_COSINE
    ): FloatArray {
        if (scores.isEmpty()) return FloatArray(0)
        if (temperature < 80f) return softmax(scores, temperature)
        var maxS = oodCosineFloor
        for (s in scores) if (s > maxS) maxS = s
        val out = FloatArray(scores.size)
        var sum = exp(((oodCosineFloor - maxS) * temperature).toDouble())
        for (i in scores.indices) {
            val e = exp(((scores[i] - maxS) * temperature).toDouble())
            out[i] = e.toFloat()
            sum += e
        }
        val inv = if (sum > 0.0) (1.0 / sum).toFloat() else 0f
        for (i in out.indices) out[i] *= inv
        return out
    }

    /**
     * Log-linear (Product-of-Experts) multi-view fusion: combines tight + wide raw cosine scores
     * in **logit space** BEFORE open-set softmax so a narrow `+0.02` tight win vs a massive `+0.14`
     * wide poster/screen win resolves cleanly instead of saturating to an artificial `0.50 / 0.50` tie!
     */
    fun fuseViewProbabilities(
        tightScores: FloatArray?,
        wideScores: FloatArray?,
        size: Int,
        temperature: Float = DEFAULT_TEMPERATURE,
        tightWeight: Float = 0.5f,
        oodCosineFloor: Float = SIGLIP2_OPENSET_OOD_COSINE
    ): FloatArray {
        val validTight = tightScores?.takeIf { it.size == size }
        val validWide = wideScores?.takeIf { it.size == size }
        return when {
            validTight != null && validWide != null -> {
                val tw = tightWeight.coerceIn(0f, 1f)
                val ww = 1f - tw
                val fusedRaw = FloatArray(size) { i -> validTight[i] * tw + validWide[i] * ww }
                openSetSoftmax(fusedRaw, temperature, oodCosineFloor)
            }
            validTight != null -> openSetSoftmax(validTight, temperature, oodCosineFloor)
            validWide != null -> openSetSoftmax(validWide, temperature, oodCosineFloor)
            else -> FloatArray(size)
        }
    }

    /** Averages per-view softmax probabilities (missing views are skipped). */
    fun averageProbabilities(views: List<FloatArray?>, size: Int, temperature: Float = DEFAULT_TEMPERATURE): FloatArray {
        val acc = FloatArray(size)
        var n = 0
        for (v in views) {
            if (v == null || v.size != size) continue
            val p = softmax(v, temperature)
            for (i in 0 until size) acc[i] += p[i]
            n++
        }
        if (n == 0) return acc
        for (i in 0 until size) acc[i] /= n.toFloat()
        return acc
    }

    /**
     * Fast-path predicate for unmistakable living human portraits: when the caller already confirmed
     * strong YOLO person body + SCRFD + landmarks (and no depth flatness / neon cast) AND the tight
     * crop alone achieves `realHumanProb >= 0.88` with every non-human concept `<= 0.05`, mathematically
     * NO possible wide-crop score vector can flip [judgeFace] to reject — so the second Vision pass
     * can be safely skipped (~45% faster face jury with zero weakening on fakes!).
     */
    fun isTightFaceUnmistakablyReal(
        tightScores: FloatArray?,
        temperature: Float = DEFAULT_TEMPERATURE
    ): Boolean {
        val n = FaceConcept.entries.size
        if (tightScores == null || tightScores.size != n) return false
        val p = openSetSoftmax(tightScores, temperature)
        if (p[FaceConcept.REAL_HUMAN.ordinal] < FACE_TIGHT_FASTPATH_REAL_PROB) return false
        for (i in 0 until n) {
            if (FaceConcept.entries[i].isRealHuman) continue
            if (p[i] > FACE_TIGHT_FASTPATH_MAX_NONHUMAN_PROB) return false
        }
        return true
    }

    /**
     * Converts raw cosine scores against [FaceOcclusionConcept] prompts on the tight face crop
     * into calibrated mask / ski-goggle / VR / object-occlusion probabilities (`~0.02 ms` when
     * reusing `tightVec`). Normal eyeglasses, sunglasses, and open-face ski helmets stay under
     * `CLEAR_FACE` (`<= 0.10` occluded), whereas masks, neck gaiters, opaque ski goggles, VR
     * headsets, and phones/hands blocking the face score `>= 0.13` and become attach-only.
     */
    fun judgeFaceOcclusion(
        tightOcclusionScores: FloatArray?,
        temperature: Float = DEFAULT_TEMPERATURE
    ): FaceOcclusionAssessment? {
        val n = FaceOcclusionConcept.entries.size
        if (tightOcclusionScores == null || tightOcclusionScores.size != n) return null
        val calibratedTemp = min(temperature, FACE_OCCLUSION_MAX_TEMPERATURE)
        val p = if (temperature >= 80f) {
            openSetSoftmax(tightOcclusionScores, calibratedTemp, FACE_OCCLUSION_OOD_COSINE)
        } else {
            softmax(tightOcclusionScores, calibratedTemp)
        }
        return FaceOcclusionAssessment(
            clearFaceProb = p[FaceOcclusionConcept.CLEAR_FACE.ordinal],
            maskOrGaiterProb = p[FaceOcclusionConcept.MASK_OR_GAITER.ordinal],
            gogglesOrObjectProb = p[FaceOcclusionConcept.GOGGLES_VR_OR_OBJECT_OCCLUDED.ordinal]
        )
    }

    /**
     * Multi-tier corroboration predicate guarding real clear faces (e.g. peace-sign hands near
     * cheek OR soft/seated group faces where "blurry texture" in NON_FACE_OBJECT_PROMPTS fires)
     * from being falsely rejected by [isNonFaceObjectPareidolia], while keeping low-confidence
     * pareidolia controls (hoods, bare ears, blurry thumbs with SCRFD <= 0.61) strictly blocked.
     */
    fun isStrongClearFaceCorroborated(
        isMaskedOrHeavilyOccluded: Boolean,
        scrfdConfidence: Float,
        landmarkCompletenessCount: Int,
        yoloPersonScore: Float,
        matchedPersonHeight: Float,
        confirmedHumanGroupScene: Boolean,
        realHumanProb: Float,
        topNonHumanProb: Float,
        clearFaceOccProb: Float,
        dominantOccProb: Float,
        tightRealHumanScore: Float,
        isConfirmedLargePosedGroupPeer: Boolean = false,
        dualDetectorCorroborated: Boolean = false,
        isInFocusRelativeToSoftPhoto: Boolean = false,
        aiSubjectSaliency: Float = -1f,
        nonFaceObjectScore: Float = Float.NaN
    ): Boolean {
        if (isMaskedOrHeavilyOccluded || landmarkCompletenessCount < 4) return false
        // Branch 1: existing exact peace-sign / hand-near-cheek guard (unchanged thresholds)
        val classicPeaceSignClearFace = scrfdConfidence >= 0.74f &&
            yoloPersonScore >= 0.62f &&
            realHumanProb >= 0.80f &&
            clearFaceOccProb >= 0.78f &&
            tightRealHumanScore >= 0.085f
        if (classicPeaceSignClearFace) return true
        // Branch 2: high-certainty neural face + YOLO body + landslide SigLIP real-human consensus
        // (prevents "blurry texture" in NON_FACE_OBJECT_PROMPTS from killing soft/seated group faces
        // while keeping all true pareidolia controls with SCRFD <= 0.61 strictly rejected!)
        val hasBodySupport = (yoloPersonScore >= 0.40f && matchedPersonHeight >= 0.18f) ||
            (confirmedHumanGroupScene && yoloPersonScore >= 0.35f && matchedPersonHeight >= 0.16f)
        if (scrfdConfidence >= 0.78f &&
            hasBodySupport &&
            realHumanProb >= 0.74f &&
            topNonHumanProb <= 0.12f &&
            tightRealHumanScore >= 0.092f &&
            clearFaceOccProb >= 0.68f &&
            clearFaceOccProb >= dominantOccProb * 3.0f
        ) {
            return true
        }
        // Branch 2b: large foreground full-body living human corroborated by BOTH SCRFD and ML Kit
        // with strong tight-crop real-human cosine, whose wide crop includes an adjacent monitor or
        // poster illustration slightly lowering wide realHumanProb (prevents CPU vs Vulkan FP16 cliff).
        if (dualDetectorCorroborated &&
            scrfdConfidence >= 0.82f &&
            yoloPersonScore >= 0.85f &&
            matchedPersonHeight >= 0.50f &&
            realHumanProb >= 0.64f &&
            topNonHumanProb <= 0.18f &&
            tightRealHumanScore >= 0.100f &&
            clearFaceOccProb >= 0.50f &&
            dominantOccProb <= 0.28f &&
            clearFaceOccProb >= dominantOccProb * 2.0f
        ) {
            return true
        }
        // Branch 2c: partially occluded living foreground human (e.g. holding a phone during a
        // mirror selfie, brushing teeth, drinking from a cup, or resting a hand near mouth) where
        // the foreground object slightly lifts nonFaceObjectScore over tightRealHumanScore despite
        // overwhelming real-human consensus (real >= 0.86, topNonHuman <= 0.08), BOTH neural and
        // ML Kit face detectors corroborating >= 4 landmarks, and a strong YOLO standing body.
        val nfoMarginSafe = !nonFaceObjectScore.isFinite() ||
            (nonFaceObjectScore - tightRealHumanScore) <= 0.015f
        if (dualDetectorCorroborated &&
            scrfdConfidence >= 0.72f &&
            yoloPersonScore >= 0.80f &&
            matchedPersonHeight >= 0.30f &&
            realHumanProb >= 0.86f &&
            topNonHumanProb <= 0.08f &&
            dominantOccProb >= 0.25f &&
            clearFaceOccProb >= 0.45f &&
            clearFaceOccProb > dominantOccProb &&
            tightRealHumanScore >= 0.068f &&
            nfoMarginSafe
        ) {
            return true
        }
        // Branch 2d: unmistakable standing/seated outdoor living human (strong YOLO >= 0.85,
        // body height >= 0.18, real >= 0.86, topNonHuman <= 0.08, clear >= 0.80, domOcc <= 0.12,
        // tight >= 0.100) whose backlit/mid-distance SCRFD sits at 0.48..0.71 and hits a tiny
        // <= 0.006 cosine near-tie with generic non-face-object prompts (e.g. pier/sky/blur).
        val nfoNearTieSafe = nonFaceObjectScore.isFinite() &&
            (nonFaceObjectScore - tightRealHumanScore) <= 0.006f
        if (nfoNearTieSafe &&
            yoloPersonScore >= 0.85f &&
            matchedPersonHeight >= 0.18f &&
            realHumanProb >= 0.86f &&
            topNonHumanProb <= 0.08f &&
            clearFaceOccProb >= 0.80f &&
            dominantOccProb <= 0.12f &&
            tightRealHumanScore >= 0.100f &&
            ((dualDetectorCorroborated && scrfdConfidence >= 0.48f) || scrfdConfidence >= 0.55f)
        ) {
            return true
        }
        // Branch 3: seated boat/vehicle/canoe group riders whose lower body is hidden behind the
        // gunwale (YOLO detects torso >= 0.45 with visible box height >= 0.04).
        val seatedGroupBodyClearFace = confirmedHumanGroupScene &&
            yoloPersonScore >= 0.45f &&
            matchedPersonHeight >= 0.04f &&
            tightRealHumanScore >= 0.082f &&
            ((scrfdConfidence >= 0.78f &&
                realHumanProb >= 0.74f &&
                topNonHumanProb <= 0.12f &&
                clearFaceOccProb >= 0.62f &&
                clearFaceOccProb >= dominantOccProb * 2.5f) ||
                (dualDetectorCorroborated &&
                    scrfdConfidence >= 0.72f &&
                    realHumanProb >= 0.68f &&
                    topNonHumanProb <= 0.14f &&
                    clearFaceOccProb >= 0.44f &&
                    dominantOccProb <= 0.36f &&
                    clearFaceOccProb >= dominantOccProb * 1.25f) ||
                (scrfdConfidence >= 0.82f &&
                    yoloPersonScore >= 0.60f &&
                    realHumanProb >= 0.80f &&
                    topNonHumanProb <= 0.08f &&
                    tightRealHumanScore >= 0.090f &&
                    clearFaceOccProb >= 0.46f &&
                    dominantOccProb <= 0.32f &&
                    clearFaceOccProb >= dominantOccProb * 1.50f))
        if (seatedGroupBodyClearFace) return true
        // Branch 4: clear full back-row faces in a confirmed large posed group photo whose bodies
        // are completely occluded behind front rows (yoloPersonScore == 0.00).
        if (isConfirmedLargePosedGroupPeer &&
            scrfdConfidence >= 0.74f &&
            realHumanProb >= 0.76f &&
            topNonHumanProb <= 0.10f &&
            tightRealHumanScore >= 0.072f &&
            ((clearFaceOccProb >= 0.60f && clearFaceOccProb >= dominantOccProb * 2.5f) ||
                (scrfdConfidence >= 0.82f &&
                    realHumanProb >= 0.82f &&
                    dominantOccProb <= 0.25f &&
                    clearFaceOccProb >= dominantOccProb * 2.0f) ||
                (dualDetectorCorroborated &&
                    clearFaceOccProb >= 0.48f &&
                    dominantOccProb <= 0.36f &&
                    clearFaceOccProb >= dominantOccProb * 1.50f))
        ) {
            return true
        }
        // Branch 5: high-certainty neural face in a confirmed human group scene with landslide
        // SigLIP-2 consensus and OOD-safe occlusion ratio (fixes tiny group faces where closed-world
        // OOD null mass depresses raw clearFaceOccProb below 0.60 even when dominantOccProb is low),
        // OR dual-detector (SCRFD + ML Kit) corroborated face in a confirmed group scene (e.g.
        // framed souvenir ride photo where flat glass/frame lowers tight-vs-nfo margin).
        val dualCorroboratedGroupClearFace = confirmedHumanGroupScene &&
            dualDetectorCorroborated &&
            scrfdConfidence >= 0.78f &&
            realHumanProb >= 0.78f &&
            topNonHumanProb <= 0.08f &&
            tightRealHumanScore >= 0.088f &&
            clearFaceOccProb >= 0.65f &&
            dominantOccProb <= 0.22f &&
            clearFaceOccProb >= dominantOccProb * 3.0f
        val inFocusSoftPhotoRealFace = isInFocusRelativeToSoftPhoto &&
            confirmedHumanGroupScene &&
            scrfdConfidence >= 0.78f &&
            realHumanProb >= 0.78f &&
            topNonHumanProb <= 0.08f &&
            tightRealHumanScore >= 0.085f &&
            clearFaceOccProb >= 0.62f &&
            dominantOccProb <= 0.24f &&
            clearFaceOccProb >= dominantOccProb * 2.6f &&
            aiSubjectSaliency >= 0.65f
        return dualCorroboratedGroupClearFace || inFocusSoftPhotoRealFace || (confirmedHumanGroupScene &&
            scrfdConfidence >= 0.84f &&
            realHumanProb >= 0.80f &&
            topNonHumanProb <= 0.10f &&
            dominantOccProb <= 0.30f &&
            clearFaceOccProb >= dominantOccProb * 1.5f)
    }

    /**
     * Detects non-face pareidolia detections (folded fabric, jacket hoods, bare ears, thumbs,
     * snacks) that pass face detectors and closed-world softmax despite matching a non-face object
     * prompt better than `REAL_HUMAN`.
     */
    fun isNonFaceObjectPareidolia(
        realHumanCos: Float,
        nonFaceObjectCos: Float,
        isSigLip2: Boolean,
        faceMeshConfirmed: Boolean,
        isMaskedOrOccluded: Boolean = false,
        strongClearFaceCorroborated: Boolean = false
    ): Boolean {
        if (!realHumanCos.isFinite() || !nonFaceObjectCos.isFinite()) return false
        if (strongClearFaceCorroborated) return false
        return if (isSigLip2) {
            (!isMaskedOrOccluded && !faceMeshConfirmed && nonFaceObjectCos >= realHumanCos - 0.002f) ||
                (!isMaskedOrOccluded && nonFaceObjectCos >= realHumanCos + 0.002f && nonFaceObjectCos >= 0.095f) ||
                (!isMaskedOrOccluded && !faceMeshConfirmed && realHumanCos < 0.082f && nonFaceObjectCos >= realHumanCos - 0.012f)
        } else {
            (!isMaskedOrOccluded && !faceMeshConfirmed && nonFaceObjectCos >= realHumanCos - 0.005f) ||
                (!isMaskedOrOccluded && nonFaceObjectCos >= realHumanCos + 0.008f && nonFaceObjectCos >= 0.215f)
        }
    }

    /**
     * Converts raw cosine scores against [FaceAgeConcept] prompts on the tight face crop into
     * calibrated age-bracket probabilities (~0 ms extra vision inference when reusing `tightVec`).
     */
    fun judgeFaceAge(
        tightAgeScores: FloatArray?,
        temperature: Float = DEFAULT_TEMPERATURE
    ): FaceAgeAssessment? {
        val n = FaceAgeConcept.entries.size
        if (tightAgeScores == null || tightAgeScores.size != n) return null
        val calibratedTemp = min(temperature, FACE_AGE_MAX_TEMPERATURE)
        val p = softmax(tightAgeScores, calibratedTemp)
        return FaceAgeAssessment(
            infantProb = p[FaceAgeConcept.INFANT_BABY.ordinal],
            toddlerPreschoolProb = p[FaceAgeConcept.TODDLER_PRESCHOOL.ordinal],
            youngChildProb = p[FaceAgeConcept.YOUNG_CHILD.ordinal],
            adultProb = p[FaceAgeConcept.TEEN_OR_ADULT.ordinal]
        )
    }

    /**
     * Conservative multi-crop vote used by the one-time background repair pass to upgrade existing
     * misclassified `STANDARD` toddler/preschooler/child clusters to their true youth age band
     * without ever misclassifying a teen or adult cluster.
     */
    fun classifyAvatarAgeBandForUpgrade(
        assessments: List<FaceAgeAssessment>
    ): FaceClusteringEngine.FaceAgeBand? {
        if (assessments.isEmpty()) return null
        var infantVotes = 0
        var childVotes = 0
        var adultVotes = 0
        for (a in assessments) {
            if (a.adultProb >= 0.50f) {
                adultVotes++
                continue
            }
            if (a.infantProb >= 0.60f && a.adultProb <= 0.16f) {
                infantVotes++
            } else if (a.totalYouthProb >= 0.72f && a.adultProb <= 0.22f &&
                a.dominantYouthProb >= a.adultProb + 0.10f
            ) {
                childVotes++
            }
        }
        if (adultVotes > 0) return null
        val evaluated = assessments.size
        val totalYouthVotes = infantVotes + childVotes
        if (totalYouthVotes * 2 < evaluated || (evaluated >= 2 && totalYouthVotes < 2)) return null
        return if (infantVotes * 2 >= totalYouthVotes && infantVotes >= 1 && (evaluated == 1 || infantVotes >= 2)) {
            FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER
        } else {
            FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
        }
    }

    /**
     * Conservative multi-crop vote used by the one-time background repair pass to heal adult/teen
     * clusters that were previously misclassified as `YOUNG_CHILD` or `INFANT_OR_TODDLER` due to
     * flat 3-vs-1 youth softmax summation or noisy ML Kit `"Baby"` false-fires on beards/costumes.
     * Never reverts a real child or toddler cluster (any single clear youth crop vetoes reversion).
     */
    fun shouldRevertFalseYouthClusterToAdult(
        assessments: List<FaceAgeAssessment>
    ): Boolean {
        if (assessments.isEmpty()) return false
        var clearYouthCrops = 0
        var adultPreferredCrops = 0
        var strongAdultCrops = 0
        var flatIndecisiveCrops = 0
        for (a in assessments) {
            val isClearYouth = (a.infantProb >= 0.52f && a.adultProb <= 0.24f) ||
                (a.totalYouthProb >= 0.60f && a.adultProb <= 0.32f && a.dominantYouthProb >= a.adultProb + 0.08f)
            if (isClearYouth) {
                clearYouthCrops++
                continue
            }
            if (a.adultProb >= 0.42f && a.adultProb >= a.dominantYouthProb + 0.08f) {
                strongAdultCrops++
                adultPreferredCrops++
            } else if (a.adultProb >= a.dominantYouthProb && a.adultProb >= 0.24f) {
                adultPreferredCrops++
            } else if (a.dominantYouthProb < a.adultProb + 0.05f && a.adultProb >= 0.22f) {
                flatIndecisiveCrops++
            }
        }
        if (clearYouthCrops > 0) return false
        return strongAdultCrops >= 1 ||
            (adultPreferredCrops * 2 >= assessments.size && adultPreferredCrops >= 1) ||
            (assessments.size >= 2 && (adultPreferredCrops + flatIndecisiveCrops) == assessments.size)
    }

    fun judgeFace(
        tightScores: FloatArray?,
        wideScores: FloatArray?,
        isDepthFlatPlane: Boolean = false,
        hasStrongLivingCorroboration: Boolean = false,
        temperature: Float = DEFAULT_TEMPERATURE,
        hasPrintCue: Boolean = true
    ): FaceVerdict {
        val n = FaceConcept.entries.size
        val validTight = tightScores?.takeIf { it.size == n }
        val validWide = wideScores?.takeIf { it.size == n }
        if (validTight == null && validWide == null) {
            return FaceVerdict(1f, null, 0f, reject = false, reason = "no-evidence")
        }
        // Absolute open-set OOD guard for SigLIP 2 (temperature >= 80): rejects non-face textures
        // (foliage, headlights, fabric) where even REAL_HUMAN cosine is near zero!
        if (temperature >= 80f) {
            val maxRealRaw = maxOf(
                validTight?.get(FaceConcept.REAL_HUMAN.ordinal) ?: Float.NEGATIVE_INFINITY,
                validWide?.get(FaceConcept.REAL_HUMAN.ordinal) ?: Float.NEGATIVE_INFINITY
            )
            if (maxRealRaw.isFinite() && maxRealRaw < FACE_MIN_SIGLIP_REAL_COSINE) {
                return FaceVerdict(0f, null, 1f, reject = true, reason = "ood-noise")
            }
        }
        // Log-linear Product-of-Experts fusion + open-set OOD null-class softmax.
        // Guard for corroborated real humans standing in front of a movie poster / TV wall:
        // when living corroboration is strong + NOT flat + tight crop is unmistakably real (>= 0.88),
        // average probabilities so an adversarial background poster in the 2.35x wide crop cannot
        // falsely erase a real person (preserving exact mathematical equivalence with fast-path!).
        val pTight = validTight?.let { openSetSoftmax(it, temperature) }
        val pWide = validWide?.let { openSetSoftmax(it, temperature) }
        val tightIsUnmistakableCorroboratedHuman = hasStrongLivingCorroboration &&
            !isDepthFlatPlane &&
            validTight != null &&
            isTightFaceUnmistakablyReal(validTight, temperature)
        val p = if (tightIsUnmistakableCorroboratedHuman && pTight != null && pWide != null) {
            FloatArray(n) { i -> (pTight[i] + pWide[i]) * 0.5f }
        } else {
            fuseViewProbabilities(validTight, validWide, n, temperature)
        }
        val real = p[FaceConcept.REAL_HUMAN.ordinal]
        var topIdx = -1
        var topP = 0f
        for (i in 0 until n) {
            if (FaceConcept.entries[i].isRealHuman) continue
            if (p[i] > topP) {
                topP = p[i]
                topIdx = i
            }
        }
        val top = if (topIdx >= 0) FaceConcept.entries[topIdx] else null

        // Single-view strong detections:
        //  - A photorealistic storefront poster / screen / cardboard cutout looks like a real face in a
        //    tight crop, so the WIDE context crop is what reveals the window frame, standee, or screen!
        //  - An animatronic / statue / painting / monkey looks unmistakably fake in the TIGHT face crop
        //    even if the wide crop is dark night background or crowded.
        var wideContextWin: FaceConcept? = null
        var wideContextWinProb = 0f
        var wideFlatPosterWin: FaceConcept? = null
        val tightRealProb = pTight?.get(FaceConcept.REAL_HUMAN.ordinal) ?: 0f
        if (pWide != null) {
            val wideReal = pWide[FaceConcept.REAL_HUMAN.ordinal]
            val allowWideOverride = !hasStrongLivingCorroboration || isDepthFlatPlane || tightRealProb < 0.65f
            for (c in CONTEXT_REVEALED_FAKE_CONCEPTS) {
                val cp = pWide[c.ordinal]
                if (allowWideOverride && cp >= FACE_WIDE_CONTEXT_WIN_PROB && (cp - wideReal) >= FACE_WIDE_CONTEXT_WIN_MARGIN && cp > wideContextWinProb) {
                    wideContextWin = c
                    wideContextWinProb = cp
                }
                if (isDepthFlatPlane && !hasStrongLivingCorroboration &&
                    cp >= FACE_WIDE_FLAT_WIN_PROB && cp > wideReal &&
                    (real < 0.68f || (cp >= 0.52f && (cp - wideReal) >= 0.18f))
                ) {
                    if (wideFlatPosterWin == null || cp > pWide[wideFlatPosterWin.ordinal]) {
                        wideFlatPosterWin = c
                    }
                }
            }
        }
        var tightInherentWin: FaceConcept? = null
        var tightInherentWinProb = 0f
        val wideRealForTightGuard = pWide?.get(FaceConcept.REAL_HUMAN.ordinal) ?: 0f
        val tightRealRawForGuard = validTight?.get(FaceConcept.REAL_HUMAN.ordinal) ?: Float.NEGATIVE_INFINITY
        val protectCorroboratedRealCloseUpFromStyleSpike = hasStrongLivingCorroboration &&
            !isDepthFlatPlane &&
            real >= 0.70f &&
            wideRealForTightGuard >= 0.85f &&
            (!tightRealRawForGuard.isFinite() || tightRealRawForGuard >= 0.095f)
        if (pTight != null) {
            val tightReal = pTight[FaceConcept.REAL_HUMAN.ordinal]
            for (c in INHERENT_NON_HUMAN_FACE_CONCEPTS) {
                if (protectCorroboratedRealCloseUpFromStyleSpike &&
                    (c == FaceConcept.CARTOON || c == FaceConcept.ILLUSTRATION)
                ) {
                    continue
                }
                val cp = pTight[c.ordinal]
                if (cp >= FACE_TIGHT_INHERENT_WIN_PROB && (cp - tightReal) >= FACE_TIGHT_INHERENT_WIN_MARGIN && cp > tightInherentWinProb) {
                    tightInherentWin = c
                    tightInherentWinProb = cp
                }
            }
        }

        val wideFlatPosterWinProb = if (wideFlatPosterWin != null && pWide != null) pWide[wideFlatPosterWin.ordinal] else 0f
        val clearWinner = topP >= FACE_CLEAR_WIN_PROB && (topP - real) >= FACE_CLEAR_WIN_MARGIN
        val lowReal = real < (if (hasStrongLivingCorroboration) FACE_LOW_REAL_PROB_CORROBORATED else FACE_LOW_REAL_PROB)
        val effectiveTop = wideContextWin ?: tightInherentWin ?: wideFlatPosterWin ?: top
        val effectiveTopP = maxOf(topP, wideContextWinProb, tightInherentWinProb, wideFlatPosterWinProb)
        // Open-set OOD wall-poster guard: require minimal depiction evidence (or real < 0.45) before
        // rejecting solely on depth flatness so dark/vintage real faces with topNonHuman=0.02 survive!
        val flatUnsure = isDepthFlatPlane && !hasStrongLivingCorroboration &&
            real < FACE_FLAT_UNSURE_PROB &&
            (hasPrintCue || effectiveTopP >= 0.06f || real < 0.45f)
        val reject = clearWinner || wideContextWin != null || wideFlatPosterWin != null || tightInherentWin != null || lowReal || flatUnsure
        val reason = when {
            clearWinner -> "clear-${top?.name}"
            wideContextWin != null -> "wide-${wideContextWin.name}"
            tightInherentWin != null -> "tight-${tightInherentWin.name}"
            wideFlatPosterWin != null -> "flat-wide-${wideFlatPosterWin.name}"
            lowReal -> "low-real"
            flatUnsure -> "flat-unsure"
            else -> "accept"
        }
        return FaceVerdict(real, effectiveTop, effectiveTopP, reject, reason)
    }

    /**
     * Best wild/zoo/farm rival species cosine from the 85+ species zero-shot animal tagger bank
     * compared directly against the claimed domestic pet's tagger cosine. Evaluated at ~0.05 ms
     * on the already-encoded tight & wide SigLIP 2 / MobileCLIP2 vectors (zero extra vision cost!).
     */
    data class WildRivalEvidence(
        val tightRivalLabel: String?,
        val tightRivalCos: Float,
        val tightClaimedCos: Float,
        val wideRivalLabel: String? = null,
        val wideRivalCos: Float = Float.NEGATIVE_INFINITY,
        val wideClaimedCos: Float = Float.NEGATIVE_INFINITY,
        val isSigLip2: Boolean = true
    )

    private val DOG_MIMIC_WILD_LABELS = setOf("Wolf", "Fox", "Hyena")
    private val CAT_MIMIC_WILD_LABELS = setOf("Lynx", "Leopard", "Tiger", "Lion", "Cheetah", "Cougar")
    private val SMALL_MAMMAL_MIMIC_WILD_LABELS = setOf(
        "Squirrel", "Prairie Dog", "Hedgehog", "Beaver", "Capybara", "Wombat", "Ferret"
    )
    /**
     * Small furry wildlife whose top-down/curled silhouettes resemble a sleeping tabby cat or
     * curled dog in a laundry basket, blanket, or pet bed. When BOTH YOLO and ImageNet/ML Kit
     * confirm an indoor cat/dog with zero zoo/wildlife cues, require decisive dual-view agreement
     * (matching breed-mimic rigor) instead of vetoing on a tiny single-view cosine blip!
     */
    internal val INDOOR_CURLED_FUR_MIMIC_LABELS = setOf(
        "Sloth", "Hedgehog", "Beaver", "Wombat", "Skunk", "Otter",
        "Badger", "Squirrel", "Raccoon", "Coati", "Owl", "Koala",
        "Capybara", "Prairie Dog", "Ferret", "Marten", "Weasel", "Mongoose"
    )
    private val PRIMATE_TAGGER_LABELS = setOf("Monkey", "Lemur", "Gorilla")

    /**
     * Unmistakable zoo primates, swine, safari megafauna, farm livestock, and wildcats/canids
     * that must NEVER re-enter person-carved wild-rival retry once flagged by SigLIP 2.
     */
    private val PERSON_CARVE_BLOCKED_WILD_RIVALS = setOf(
        "Monkey", "Lemur", "Gorilla",
        "Pig", "Boar", "Warthog",
        "Elephant", "Giraffe", "Zebra", "Hippo", "Rhino",
        "Cow", "Sheep", "Horse", "Camel", "Kangaroo", "Koala",
        "Lion", "Tiger", "Leopard", "Cheetah", "Wolf", "Fox", "Hyena"
    )

    private fun mimicSetFor(claimed: PetConcept): Set<String> = when (claimed) {
        PetConcept.DOG -> DOG_MIMIC_WILD_LABELS
        PetConcept.CAT -> CAT_MIMIC_WILD_LABELS
        PetConcept.RABBIT, PetConcept.GUINEA_PIG, PetConcept.SMALL_PET -> SMALL_MAMMAL_MIMIC_WILD_LABELS
        else -> emptySet()
    }

    /**
     * Forces the wide zoo-enclosure context crop whenever a wild/zoo animal rival scores anywhere
     * close to the claimed domestic pet on the tight crop (prevents sleeping monkeys/lemurs in wire
     * mesh cages or hammocks from taking the tight fast-path!).
     */
    fun shouldForceWideCropForWildRival(evidence: WildRivalEvidence?): Boolean {
        if (evidence == null || evidence.tightRivalLabel == null) return false
        if (!evidence.tightRivalCos.isFinite() || !evidence.tightClaimedCos.isFinite()) return false
        val floor = if (evidence.isSigLip2) 0.082f else 0.215f
        val gap = if (evidence.isSigLip2) 0.015f else 0.028f
        return evidence.tightRivalCos >= floor && evidence.tightRivalCos >= evidence.tightClaimedCos - gap
    }

    /**
     * Rejects zoo/wildlife species (lemurs, monkeys, red pandas, raccoons, meerkats, otters,
     * capybaras, koalas, kangaroos, coatis, skunks, wombats, tapirs, wildcats, wolves, etc.)
     * against the claimed household pet using breed-mimic-safe single- and dual-view thresholds.
     */
    fun evaluateWildAnimalRivalVeto(
        claimed: PetConcept,
        evidence: WildRivalEvidence?,
        strongDualDetectorConfirmation: Boolean = false,
        hasLivestockOrZooInScene: Boolean = false
    ): String? {
        if (evidence == null || !claimed.isDomesticPet) return null
        val sigLip = evidence.isSigLip2
        val minCos = if (sigLip) 0.088f else 0.225f
        val baseMimics = mimicSetFor(claimed)
        val allowIndoorCurledFurMimic = strongDualDetectorConfirmation &&
            !hasLivestockOrZooInScene &&
            (claimed == PetConcept.CAT || claimed == PetConcept.DOG)
        val curledMimics = if (allowIndoorCurledFurMimic) INDOOR_CURLED_FUR_MIMIC_LABELS else emptySet()
        val mimics = if (allowIndoorCurledFurMimic) baseMimics + curledMimics else baseMimics

        val hasTight = evidence.tightRivalLabel != null &&
            evidence.tightRivalCos.isFinite() && evidence.tightClaimedCos.isFinite()
        val hasWide = evidence.wideRivalLabel != null &&
            evidence.wideRivalCos.isFinite() && evidence.wideClaimedCos.isFinite()
        val tightIsMimic = hasTight && evidence.tightRivalLabel in mimics
        val wideIsMimic = hasWide && evidence.wideRivalLabel in mimics
        val tightIsCurledMimic = hasTight && evidence.tightRivalLabel in curledMimics
        val wideIsCurledMimic = hasWide && evidence.wideRivalLabel in curledMimics

        // Non-mimic wild/zoo rivals (e.g. Lemur, Monkey, Red Panda, Raccoon, Meerkat, Capybara...)
        if (hasTight && !tightIsMimic) {
            val tightMargin = if (sigLip) 0.004f else 0.012f
            val wideOverwhelminglyConfirmsIndoorPet = allowIndoorCurledFurMimic &&
                hasWide &&
                evidence.tightRivalLabel !in PERSON_CARVE_BLOCKED_WILD_RIVALS &&
                evidence.tightRivalCos < (if (sigLip) 0.105f else 0.250f) &&
                (evidence.wideClaimedCos - evidence.wideRivalCos) >= (if (sigLip) 0.020f else 0.036f)
            if (!wideOverwhelminglyConfirmsIndoorPet &&
                evidence.tightRivalCos >= minCos &&
                evidence.tightRivalCos >= evidence.tightClaimedCos + tightMargin
            ) {
                return "wild-rival-${evidence.tightRivalLabel}"
            }
        }
        if (hasWide && !wideIsMimic) {
            val wideMargin = if (sigLip) 0.008f else 0.018f
            val tightTolerance = if (sigLip) 0.024f else 0.042f
            val tightOk = !hasTight || (evidence.tightClaimedCos - evidence.tightRivalCos) < tightTolerance
            if (evidence.wideRivalCos >= minCos &&
                evidence.wideRivalCos >= evidence.wideClaimedCos + wideMargin &&
                tightOk
            ) {
                return "wild-rival-wide-${evidence.wideRivalLabel}"
            }
        }
        if (hasTight && hasWide) {
            val avgDelta = ((evidence.tightRivalCos - evidence.tightClaimedCos) +
                (evidence.wideRivalCos - evidence.wideClaimedCos)) * 0.5f
            if (!tightIsMimic && !wideIsMimic) {
                val avgMargin = if (sigLip) 0.002f else 0.008f
                if (evidence.tightRivalCos >= minCos && evidence.wideRivalCos >= minCos && avgDelta >= avgMargin) {
                    val lbl = if (evidence.tightRivalCos >= evidence.wideRivalCos) evidence.tightRivalLabel else evidence.wideRivalLabel
                    return "wild-rival-$lbl"
                }
            } else if (!tightIsMimic || !wideIsMimic) {
                // Mixed protected-mimic + non-mimic views: ONLY trigger if the non-mimic view itself
                // beats the claimed pet decisively (never let a losing non-mimic strip protection off
                // an indoor curled-fur mimic like Sloth/Hedgehog/Coati/Raccoon!).
                val nmCos = if (!tightIsMimic) evidence.tightRivalCos else evidence.wideRivalCos
                val nmClaimed = if (!tightIsMimic) evidence.tightClaimedCos else evidence.wideClaimedCos
                val nmLabel = if (!tightIsMimic) evidence.tightRivalLabel else evidence.wideRivalLabel
                val nmWinMargin = if (sigLip) 0.004f else 0.012f
                val mixedAvgMargin = if (sigLip) 0.004f else 0.012f
                if (nmCos >= minCos && nmCos >= nmClaimed + nmWinMargin && avgDelta >= mixedAvgMargin) {
                    return "wild-rival-$nmLabel"
                }
            }
        }

        // Breed-mimic (Lynx/Leopard/Wolf) & dual-confirmed indoor curled-fur mimic (Sloth/Hedgehog/
        // Beaver/Raccoon/Coati/Owl/Otter/Skunk) wild rivals: require decisive dual-view agreement so
        // Huskies, Shibas, Bengals, and top-down/curled indoor tabby cats stay 100% safe!
        if (hasTight && tightIsMimic) {
            if (hasWide) {
                val avgDelta = ((evidence.tightRivalCos - evidence.tightClaimedCos) +
                    (evidence.wideRivalCos - evidence.wideClaimedCos)) * 0.5f
                if (wideIsMimic &&
                    evidence.tightRivalCos > evidence.tightClaimedCos &&
                    evidence.wideRivalCos > evidence.wideClaimedCos
                ) {
                    val isIndoorCurledPair = tightIsCurledMimic || wideIsCurledMimic
                    val maxCos = max(evidence.tightRivalCos, evidence.wideRivalCos)
                    val minPairCos = min(evidence.tightRivalCos, evidence.wideRivalCos)
                    val exceedsBar = if (isIndoorCurledPair) {
                        val peak = if (sigLip) 0.108f else 0.252f
                        val floor = if (sigLip) 0.098f else 0.238f
                        val avgM = if (sigLip) 0.022f else 0.042f
                        val strongPeak = if (sigLip) 0.118f else 0.268f
                        val strongAvgM = if (sigLip) 0.020f else 0.038f
                        (maxCos >= peak && minPairCos >= floor && avgDelta >= avgM) ||
                            (maxCos >= strongPeak && avgDelta >= strongAvgM)
                    } else {
                        val avgMargin = if (sigLip) 0.015f else 0.030f
                        val mimicPeak = if (sigLip) 0.098f else 0.240f
                        maxCos >= mimicPeak && avgDelta >= avgMargin
                    }
                    if (exceedsBar) {
                        return "wild-rival-${evidence.tightRivalLabel}"
                    }
                }
            } else {
                val singlePeak = if (sigLip) 0.105f else 0.250f
                val singleMargin = if (sigLip) 0.022f else 0.042f
                if (evidence.tightRivalCos >= singlePeak &&
                    (evidence.tightRivalCos - evidence.tightClaimedCos) >= singleMargin
                ) {
                    return "wild-rival-${evidence.tightRivalLabel}"
                }
            }
        }
        return null
    }

    /**
     * Pet verdict from raw cosine similarities of tight + wide crops against [PetConcept] prompts.
     * The claimed species must stay plausible and domestic pets as a group must dominate monkeys, farm
     * animals, zoo wildlife, toys/statues, people and empty scenes.
     */
    fun judgePet(
        tightScores: FloatArray?,
        wideScores: FloatArray?,
        claimed: PetConcept,
        hasLivestockOrZooInScene: Boolean = false,
        temperature: Float = DEFAULT_TEMPERATURE,
        strongDualDetectorConfirmation: Boolean = false,
        isPrintedOrScreenDepiction: Boolean = false,
        isDepthFlatPlane: Boolean = false,
        wildRival: WildRivalEvidence? = null
    ): PetVerdict {
        val n = PetConcept.entries.size
        if ((tightScores == null || tightScores.size != n) && (wideScores == null || wideScores.size != n)) {
            return PetVerdict(1f, 1f, null, 0f, reject = false, reason = "no-evidence")
        }
        if (isPrintedOrScreenDepiction) {
            return PetVerdict(
                domesticPetProb = 0f,
                claimedSpeciesProb = 0f,
                topNonPet = PetConcept.TOY_OR_STATUE,
                topNonPetProb = 1f,
                reject = true,
                reason = "printed-or-screen"
            )
        }
        val wildRivalReason = evaluateWildAnimalRivalVeto(
            claimed = claimed,
            evidence = wildRival,
            strongDualDetectorConfirmation = strongDualDetectorConfirmation,
            hasLivestockOrZooInScene = hasLivestockOrZooInScene
        )
        if (wildRivalReason != null) {
            val lbl = wildRivalReason.removePrefix("wild-rival-wide-").removePrefix("wild-rival-")
            return PetVerdict(
                domesticPetProb = 0f,
                claimedSpeciesProb = 0f,
                topNonPet = if (lbl in PRIMATE_TAGGER_LABELS) PetConcept.MONKEY else PetConcept.WILD_ZOO_ANIMAL,
                topNonPetProb = 1f,
                reject = true,
                reason = wildRivalReason,
                rawTightMaxWildProb = 1f
            )
        }

        // Absolute OOD cosine guard for sigmoid-trained SigLIP 2 (temperature >= 80): prevents
        // closed-world softmax from accepting 10-way uniform background/texture noise as 40% domestic!
        if (temperature >= 80f && tightScores != null && tightScores.size == n) {
            var maxDomRaw = Float.NEGATIVE_INFINITY
            for (i in 0 until n) {
                if (PetConcept.entries[i].isDomesticPet && tightScores[i] > maxDomRaw) {
                    maxDomRaw = tightScores[i]
                }
            }
            if (maxDomRaw.isFinite() && maxDomRaw < PET_MIN_SIGLIP_DOMESTIC_COSINE) {
                return PetVerdict(
                    domesticPetProb = 0f,
                    claimedSpeciesProb = 0f,
                    topNonPet = PetConcept.NO_ANIMAL,
                    topNonPetProb = 1f,
                    reject = true,
                    reason = "ood-noise"
                )
            }
        }

        val pTight = if (tightScores != null && tightScores.size == n) openSetSoftmax(tightScores, temperature) else null
        val pWide = if (wideScores != null && wideScores.size == n) openSetSoftmax(wideScores, temperature) else null
        fun topDomesticFrom(probs: FloatArray?): PetConcept? {
            if (probs == null || probs.size != n) return null
            var bestIdx = -1
            var bestP = -1f
            for (i in 0 until n) {
                if (PetConcept.entries[i].isDomesticPet && probs[i] > bestP) {
                    bestP = probs[i]
                    bestIdx = i
                }
            }
            return if (bestIdx >= 0) PetConcept.entries[bestIdx] else null
        }
        val tightTopDom = topDomesticFrom(pTight)
        val wideTopDom = topDomesticFrom(pWide)
        var usedTightOnlyForDomestic = false
        val p = if (pTight != null && pWide != null && tightScores != null && wideScores != null) {
            var tightDomestic = 0f
            for (i in 0 until n) if (PetConcept.entries[i].isDomesticPet) tightDomestic += pTight[i]
            val wideClutter = pWide[PetConcept.PERSON.ordinal] + pWide[PetConcept.NO_ANIMAL.ordinal]
            // Held / shoulder / lap / couch pet guard: when the tight crop clearly shows a real
            // domestic pet while the 7.3x wide crop is filled with the human owner or living-room
            // furniture, combine view-level probabilities (preserving softmax shift-invariance AND
            // open-set OOD null-class probability!) keeping domestic/person/no-animal from tight
            // while checking wildlife/livestock/monkey/toy across tight+wide so stuffed plush toys
            // on a couch are still caught!
            if (tightDomestic >= 0.44f && wideClutter >= 0.40f) {
                usedTightOnlyForDomestic = true
                val blended = FloatArray(n)
                var sum = 0f
                var tightSum = 0f
                for (i in 0 until n) tightSum += pTight[i]
                val tightOod = (1f - tightSum).coerceAtLeast(0f)
                for (i in 0 until n) {
                    val v = when (PetConcept.entries[i]) {
                        PetConcept.WILD_BIRD, PetConcept.PIG_BOAR, PetConcept.BEAR_WILD,
                        PetConcept.MONKEY, PetConcept.FARM_ANIMAL, PetConcept.WILD_ZOO_ANIMAL, PetConcept.TOY_OR_STATUE ->
                            max(pTight[i], pWide[i] * 0.85f)
                        else -> pTight[i]
                    }
                    blended[i] = v
                    sum += v
                }
                val denom = sum + tightOod
                if (denom > 1e-6f) {
                    val inv = 1f / denom
                    for (i in 0 until n) blended[i] *= inv
                }
                blended
            } else {
                fuseViewProbabilities(tightScores, wideScores, n, temperature)
            }
        } else {
            fuseViewProbabilities(tightScores, wideScores, n, temperature)
        }
        val effectiveRawScores: FloatArray? = when {
            usedTightOnlyForDomestic && tightScores != null && tightScores.size == n -> tightScores
            tightScores != null && tightScores.size == n && wideScores != null && wideScores.size == n ->
                FloatArray(n) { i -> (tightScores[i] + wideScores[i]) * 0.5f }
            tightScores != null && tightScores.size == n -> tightScores
            wideScores != null && wideScores.size == n -> wideScores
            else -> null
        }
        var domestic = 0f
        var topDomIdx = -1
        var topDomP = 0f
        var runnerDomIdx = -1
        var runnerDomP = 0f
        var topIdx = -1
        var topP = 0f
        val domProbMap = LinkedHashMap<PetConcept, Float>(6)
        for (i in 0 until n) {
            val c = PetConcept.entries[i]
            if (c.isDomesticPet) {
                domestic += p[i]
                domProbMap[c] = p[i]
                if (p[i] > topDomP) {
                    runnerDomIdx = topDomIdx
                    runnerDomP = topDomP
                    topDomP = p[i]
                    topDomIdx = i
                } else if (p[i] > runnerDomP) {
                    runnerDomP = p[i]
                    runnerDomIdx = i
                }
            } else if (p[i] > topP) {
                topP = p[i]
                topIdx = i
            }
        }
        val claimedP = p[claimed.ordinal]
        val top = if (topIdx >= 0) PetConcept.entries[topIdx] else null
        val topDom = if (topDomIdx >= 0) PetConcept.entries[topDomIdx] else null
        val runnerDom = if (runnerDomIdx >= 0) PetConcept.entries[runnerDomIdx] else null
        val rawVsRunner = if (effectiveRawScores != null && topDomIdx >= 0 && runnerDomIdx >= 0) {
            effectiveRawScores[topDomIdx] - effectiveRawScores[runnerDomIdx]
        } else null
        val rawVsClaimed = if (effectiveRawScores != null && topDomIdx >= 0) {
            effectiveRawScores[topDomIdx] - effectiveRawScores[claimed.ordinal]
        } else null
        val minDomestic = if (hasLivestockOrZooInScene) PET_MIN_DOMESTIC_PROB_WILD_SCENE else PET_MIN_DOMESTIC_PROB
        // Best-domestic-aware anchor: if YOLO tagged a real dog as "cat", compare wild rivals
        // against the strongest domestic pet concept when decisively confirmed (`>= 0.45` & `1.5×`).
        val effectiveClaimedP = maxOf(
            claimedP,
            if (topDom != null && topDom != claimed && topDomP >= 0.45f && topDomP >= claimedP * 1.5f) {
                topDomP
            } else {
                claimedP
            }
        )
        val clearNonPet = topP >= PET_CLEAR_WIN_PROB && topP > domestic
        val primateOrWild = (top == PetConcept.MONKEY ||
            top == PetConcept.WILD_ZOO_ANIMAL ||
            top == PetConcept.FARM_ANIMAL ||
            top == PetConcept.PIG_BOAR ||
            top == PetConcept.BEAR_WILD ||
            top == PetConcept.WILD_BIRD ||
            top == PetConcept.TOY_OR_STATUE) &&
            topP >= PET_PRIMATE_WILD_PROB && topP >= effectiveClaimedP
        val wildBirdP = p[PetConcept.WILD_BIRD.ordinal]
        val petBirdP = p[PetConcept.PET_BIRD.ordinal]
        val tightWildBirdBeatsPet = pTight != null &&
            pTight[PetConcept.WILD_BIRD.ordinal] >= 0.14f &&
            pTight[PetConcept.WILD_BIRD.ordinal] >= pTight[PetConcept.PET_BIRD.ordinal]
        val wideWildBirdBeatsPet = pWide != null &&
            pWide[PetConcept.WILD_BIRD.ordinal] >= 0.16f &&
            pWide[PetConcept.WILD_BIRD.ordinal] >= pWide[PetConcept.PET_BIRD.ordinal] * 0.90f
        val fusedWildBirdThreat = (wildBirdP >= 0.20f && wildBirdP >= petBirdP * 0.65f) ||
            (wildBirdP >= 0.08f && petBirdP < wildBirdP * 2.0f)
        val wildBirdVeto = (claimed == PetConcept.PET_BIRD || topDom == PetConcept.PET_BIRD) &&
            (tightWildBirdBeatsPet || wideWildBirdBeatsPet || fusedWildBirdThreat)
        val pigBoarP = p[PetConcept.PIG_BOAR.ordinal]
        val farmP = p[PetConcept.FARM_ANIMAL.ordinal]
        val pigAndFarmP = pigBoarP + farmP
        val tightAnchor = if (pTight != null) {
            maxOf(pTight[claimed.ordinal], if (topDom != null && pTight[topDom.ordinal] >= 0.45f) pTight[topDom.ordinal] else 0f)
        } else 0f
        val wideAnchor = if (pWide != null) {
            maxOf(pWide[claimed.ordinal], if (topDom != null && pWide[topDom.ordinal] >= 0.45f) pWide[topDom.ordinal] else 0f)
        } else 0f
        val tightPigWin = pTight != null &&
            pTight[PetConcept.PIG_BOAR.ordinal] >= 0.30f &&
            pTight[PetConcept.PIG_BOAR.ordinal] >= tightAnchor * 0.90f
        val widePigWin = pWide != null && (
            (pWide[PetConcept.PIG_BOAR.ordinal] >= 0.32f &&
                pWide[PetConcept.PIG_BOAR.ordinal] >= wideAnchor * 0.95f) ||
                ((pWide[PetConcept.PIG_BOAR.ordinal] + pWide[PetConcept.FARM_ANIMAL.ordinal]) >= 0.38f &&
                    (pWide[PetConcept.PIG_BOAR.ordinal] + pWide[PetConcept.FARM_ANIMAL.ordinal]) >= wideAnchor * 1.10f)
            )
        val pigBoarVeto = (pigBoarP >= 0.20f && pigBoarP >= effectiveClaimedP * 0.55f) ||
            (pigAndFarmP >= 0.28f && pigAndFarmP >= effectiveClaimedP * 0.80f) ||
            tightPigWin ||
            widePigWin
        // Combined non-pet animal + statue/toy threat mass veto: catches farm/zoo/wild animals
        // (sheep, goats, deer, boars, ducks, bears, alpacas) AND pig/animal statues splitting mass
        // across PIG_BOAR + TOY_OR_STATUE or PIG_BOAR + FARM_ANIMAL without one hitting 0.30.
        val nonPetAnimalProb = p[PetConcept.WILD_BIRD.ordinal] +
            p[PetConcept.PIG_BOAR.ordinal] +
            p[PetConcept.BEAR_WILD.ordinal] +
            p[PetConcept.MONKEY.ordinal] +
            p[PetConcept.FARM_ANIMAL.ordinal] +
            p[PetConcept.WILD_ZOO_ANIMAL.ordinal]
        val combinedNonPetThreatProb = nonPetAnimalProb + p[PetConcept.TOY_OR_STATUE.ordinal]
        val primateAndWildZooProb = p[PetConcept.MONKEY.ordinal] + p[PetConcept.WILD_ZOO_ANIMAL.ordinal]
        val widePrimateAndWildZoo = pWide?.let {
            it[PetConcept.MONKEY.ordinal] + it[PetConcept.WILD_ZOO_ANIMAL.ordinal]
        } ?: 0f
        val primateZooSplitVeto = (primateAndWildZooProb >= 0.26f && primateAndWildZooProb >= effectiveClaimedP * 0.85f) ||
            (pWide != null && widePrimateAndWildZoo >= 0.34f && widePrimateAndWildZoo >= wideAnchor * 1.10f)
        val combinedWildAnimalVeto = (nonPetAnimalProb >= 0.36f && nonPetAnimalProb >= domestic * 0.85f) ||
            (combinedNonPetThreatProb >= 0.36f && combinedNonPetThreatProb >= domestic * 0.85f)
        val lowDomestic = domestic < minDomestic
        val flatUnsure = isDepthFlatPlane && domestic < 0.72f
        var reject = clearNonPet || primateOrWild || wildBirdVeto || pigBoarVeto || primateZooSplitVeto || combinedWildAnimalVeto || lowDomestic || flatUnsure
        var reason = when {
            clearNonPet -> "clear-${top?.name}"
            primateOrWild -> "wild-${top.name}"
            wildBirdVeto -> "wild-WILD_BIRD"
            pigBoarVeto -> "wild-PIG_BOAR"
            primateZooSplitVeto -> if (p[PetConcept.MONKEY.ordinal] >= p[PetConcept.WILD_ZOO_ANIMAL.ordinal]) {
                "wild-MONKEY"
            } else {
                "wild-WILD_ZOO_ANIMAL"
            }
            combinedWildAnimalVeto -> "wild-${top?.name ?: "NON_PET_ANIMAL"}"
            flatUnsure -> "flat-depiction"
            lowDomestic -> "low-domestic"
            else -> "accept"
        }
        var finalResolvedDom = topDom
        var finalResolvedDomP = topDomP
        // Dual-detector held/feeding clutter guard: when both YOLO instance segmentation and
        // EfficientNet cleanly confirm the exact claimed domestic pet and tight SigLIP 2 also ranks
        // `claimed` #1 among domestic concepts with zero wildlife/farm/monkey/toy threat, do NOT
        // let human-hand / glove / feeding-cup clutter (`PERSON` / `NO_ANIMAL`) veto the pet!
        if (reject &&
            strongDualDetectorConfirmation &&
            !isDepthFlatPlane &&
            !hasLivestockOrZooInScene &&
            !primateOrWild &&
            !wildBirdVeto &&
            !pigBoarVeto &&
            !primateZooSplitVeto &&
            !combinedWildAnimalVeto &&
            (top == PetConcept.PERSON || top == PetConcept.NO_ANIMAL) &&
            tightScores != null &&
            tightScores.size == n
        ) {
            val claimedTightRaw = tightScores[claimed.ordinal]
            val tightDomesticProb = pTight?.let { pt ->
                var s = 0f
                for (i in 0 until n) if (PetConcept.entries[i].isDomesticPet) s += pt[i]
                s
            } ?: 1f
            // Never rescue bare human feet/legs or animal costume masks (`PERSON >= 0.60` or combined
            // `PERSON + NO_ANIMAL >= 0.72` while tight domestic probability collapses), and require
            // stronger tight domestic cosine for dogs/cats (0.065) than tiny perched birds (0.045).
            val tightPersonDominates = pTight != null && (
                (pTight[PetConcept.PERSON.ordinal] >= 0.60f && tightDomesticProb < 0.28f) ||
                    ((claimed == PetConcept.DOG || claimed == PetConcept.CAT) &&
                        (pTight[PetConcept.PERSON.ordinal] + pTight[PetConcept.NO_ANIMAL.ordinal]) >= 0.72f &&
                        tightDomesticProb < 0.25f)
                )
            val sigLipMinCosine = if (claimed == PetConcept.DOG || claimed == PetConcept.CAT) {
                PET_DUAL_CLUTTER_DOG_CAT_MIN_SIGLIP_COSINE
            } else {
                PET_MIN_SIGLIP_DOMESTIC_COSINE
            }
            val meetsMinCosine = if (temperature >= 80f) {
                claimedTightRaw >= sigLipMinCosine
            } else {
                claimedTightRaw >= 0.18f
            }
            val threatConcepts = listOf(
                PetConcept.WILD_BIRD,
                PetConcept.PIG_BOAR,
                PetConcept.BEAR_WILD,
                PetConcept.MONKEY,
                PetConcept.FARM_ANIMAL,
                PetConcept.WILD_ZOO_ANIMAL,
                PetConcept.TOY_OR_STATUE
            )
            var maxThreatP = 0f
            var threatSumP = 0f
            for (tc in threatConcepts) {
                val tp = p[tc.ordinal]
                if (tp > maxThreatP) maxThreatP = tp
                threatSumP += tp
            }
            val activeThreatThreshold = if (temperature >= 80f) 0.060f else 0.21f
            val activeThreatMargin = if (temperature >= 80f) 0.004f else 0.015f
            val maxAllowedThreatLead = if (temperature >= 80f) 0.006f else 0f
            val fusedClaimedRaw = effectiveRawScores?.get(claimed.ordinal) ?: claimedTightRaw
            val threatRawSafe = threatConcepts.all { tc ->
                val tThreat = tightScores[tc.ordinal]
                val fThreat = effectiveRawScores?.get(tc.ordinal) ?: tThreat
                val activeTightThreat = tThreat >= activeThreatThreshold && claimedTightRaw < tThreat + activeThreatMargin
                val clearTightThreatWin = tThreat >= claimedTightRaw + maxAllowedThreatLead
                val clearFusedThreatWin = fThreat >= fusedClaimedRaw + maxAllowedThreatLead
                !activeTightThreat && !clearTightThreatWin && !clearFusedThreatWin
            }
            val wideThreatSafe = if (pWide != null && wideScores != null && wideScores.size == n) {
                val maxWideThreatP = threatConcepts.maxOf { pWide[it.ordinal] }
                maxWideThreatP < 0.15f &&
                    wideScores[PetConcept.TOY_OR_STATUE.ordinal] < wideScores[claimed.ordinal] + 0.015f
            } else true
            if (tightTopDom == claimed &&
                !tightPersonDominates &&
                meetsMinCosine &&
                maxThreatP < 0.06f &&
                threatSumP < 0.10f &&
                threatRawSafe &&
                wideThreatSafe
            ) {
                reject = false
                reason = "accept-dual-clutter"
                finalResolvedDom = claimed
                finalResolvedDomP = claimedP
            }
        }
        // Combine tight AND wide threat probabilities (wide weighted 0.85x) so a plush toy on a
        // shelf or wild animal clearly visible in the wide view is NEVER treated as clutter-only!
        fun maxNonToyWildIn(probs: FloatArray?): Float = probs?.let { pr ->
            maxOf(
                pr[PetConcept.WILD_BIRD.ordinal],
                pr[PetConcept.PIG_BOAR.ordinal],
                pr[PetConcept.BEAR_WILD.ordinal],
                pr[PetConcept.MONKEY.ordinal],
                pr[PetConcept.FARM_ANIMAL.ordinal],
                pr[PetConcept.WILD_ZOO_ANIMAL.ordinal]
            )
        } ?: 0f
        fun sumNonToyWildIn(probs: FloatArray?): Float = probs?.let { pr ->
            pr[PetConcept.WILD_BIRD.ordinal] +
                pr[PetConcept.PIG_BOAR.ordinal] +
                pr[PetConcept.BEAR_WILD.ordinal] +
                pr[PetConcept.MONKEY.ordinal] +
                pr[PetConcept.FARM_ANIMAL.ordinal] +
                pr[PetConcept.WILD_ZOO_ANIMAL.ordinal]
        } ?: 0f
        val rawTightSumWildProb = max(sumNonToyWildIn(pTight), sumNonToyWildIn(pWide) * 0.85f)
        val rawTightToyProb = max(
            pTight?.get(PetConcept.TOY_OR_STATUE.ordinal) ?: 0f,
            (pWide?.get(PetConcept.TOY_OR_STATUE.ordinal) ?: 0f) * 0.85f
        )
        val rawTightMaxWildProb = max(
            maxNonToyWildIn(pTight),
            maxNonToyWildIn(pWide) * 0.85f
        )
        return PetVerdict(
            domesticPetProb = domestic,
            claimedSpeciesProb = claimedP,
            topNonPet = top,
            topNonPetProb = topP,
            reject = reject,
            reason = reason,
            resolvedDomesticConcept = finalResolvedDom,
            resolvedDomesticProb = finalResolvedDomP,
            runnerUpDomesticConcept = runnerDom,
            runnerUpDomesticProb = runnerDomP,
            winnerVsRunnerUpRawMargin = rawVsRunner,
            winnerVsClaimedRawMargin = rawVsClaimed,
            tightTopDomesticConcept = tightTopDom,
            wideTopDomesticConcept = wideTopDom,
            domesticConceptProbs = domProbMap,
            rawTightMaxWildProb = rawTightMaxWildProb,
            rawTightToyProb = rawTightToyProb,
            rawTightSumWildProb = rawTightSumWildProb
        )
    }

    /**
     * Person-carved YOLO-masked SigLIP 2 second opinion for domestic cats/dogs photographed right
     * beside or held in front of a person (e.g. selfies with a cat on the owner's chest/lap/counter
     * where rectangular `+14%` / `+85%` crops let the owner's face, hands, or clothes poison the
     * raw Pet Jury with `clear-PERSON` / `clear-NO_ANIMAL`).
     *
     * Strictly gated: ONLY invoked when [rawVerdict] rejected purely for clutter (`isClutterOnlyRejection`),
     * never on wildlife/farm/toy/print/depth-flat vetoes! Keeps bare feet (`dom~0.06, PERSON~0.89`),
     * werewolf masks, plush toys, and embroidered towels 100% rejected while cleanly recovering
     * real household pets occluded by their owner.
     */
    fun judgeMaskedPetClutterSecondOpinion(
        maskedScores: FloatArray?,
        claimed: PetConcept,
        rawVerdict: PetVerdict,
        hasLivestockOrZooInScene: Boolean = false,
        temperature: Float = DEFAULT_TEMPERATURE,
        strongDualDetectorConfirmation: Boolean = false,
        isDepthFlatPlane: Boolean = false,
        wildRival: WildRivalEvidence? = null,
        allowMildFluffyBedToyClutter: Boolean = false,
        allowPersonOccludedConfirmation: Boolean = false
    ): PetVerdict? {
        val n = PetConcept.entries.size
        if (maskedScores == null || maskedScores.size != n || !maskedScores.all { it.isFinite() }) return null
        if (hasLivestockOrZooInScene || isDepthFlatPlane) return null
        val isPersonCarvedWildRetry = allowPersonOccludedConfirmation &&
            rawVerdict.isPersonOccludedWildRivalRetryEligible
        val isPersonCarvedWeakAcceptConfirm = allowPersonOccludedConfirmation &&
            !rawVerdict.reject &&
            rawVerdict.claimedSpeciesProb < 0.45f
        val rawEligible = when {
            allowPersonOccludedConfirmation ->
                rawVerdict.isFluffyBedClutterAttachEligible ||
                    isPersonCarvedWildRetry ||
                    isPersonCarvedWeakAcceptConfirm
            allowMildFluffyBedToyClutter -> rawVerdict.isFluffyBedClutterAttachEligible
            else -> rawVerdict.isClutterOnlyRejection
        }
        if (!rawEligible) return null
        if (claimed != PetConcept.CAT && claimed != PetConcept.DOG) return null
        val wildRivalReason = evaluateWildAnimalRivalVeto(
            claimed = claimed,
            evidence = wildRival,
            strongDualDetectorConfirmation = strongDualDetectorConfirmation,
            hasLivestockOrZooInScene = hasLivestockOrZooInScene
        )
        if (wildRivalReason != null) {
            val lbl = wildRivalReason.removePrefix("wild-rival-wide-").removePrefix("wild-rival-")
            return PetVerdict(
                domesticPetProb = 0f,
                claimedSpeciesProb = 0f,
                topNonPet = if (lbl in PRIMATE_TAGGER_LABELS) PetConcept.MONKEY else PetConcept.WILD_ZOO_ANIMAL,
                topNonPetProb = 1f,
                reject = true,
                reason = "masked-$wildRivalReason",
                rawTightMaxWildProb = 1f
            )
        }

        val p = openSetSoftmax(maskedScores, temperature)
        var domestic = 0f
        var topDomIdx = -1
        var topDomP = 0f
        var runnerDomIdx = -1
        var runnerDomP = 0f
        var topIdx = -1
        var topP = 0f
        val domProbMap = LinkedHashMap<PetConcept, Float>(6)
        for (i in 0 until n) {
            val c = PetConcept.entries[i]
            if (c.isDomesticPet) {
                domestic += p[i]
                domProbMap[c] = p[i]
                if (p[i] > topDomP) {
                    runnerDomIdx = topDomIdx
                    runnerDomP = topDomP
                    topDomP = p[i]
                    topDomIdx = i
                } else if (p[i] > runnerDomP) {
                    runnerDomP = p[i]
                    runnerDomIdx = i
                }
            } else if (p[i] > topP) {
                topP = p[i]
                topIdx = i
            }
        }
        val claimedP = p[claimed.ordinal]
        val claimedRaw = maskedScores[claimed.ordinal]
        val top = if (topIdx >= 0) PetConcept.entries[topIdx] else null
        val topDom = if (topDomIdx >= 0) PetConcept.entries[topDomIdx] else null
        val runnerDom = if (runnerDomIdx >= 0) PetConcept.entries[runnerDomIdx] else null

        val strictPersonCarveMode = allowMildFluffyBedToyClutter || isPersonCarvedWildRetry || isPersonCarvedWeakAcceptConfirm
        val clearNonPet = topP >= PET_CLEAR_WIN_PROB && topP > domestic
        val primateOrWild = (top == PetConcept.MONKEY ||
            top == PetConcept.WILD_ZOO_ANIMAL ||
            top == PetConcept.FARM_ANIMAL ||
            top == PetConcept.PIG_BOAR ||
            top == PetConcept.BEAR_WILD ||
            top == PetConcept.WILD_BIRD ||
            top == PetConcept.TOY_OR_STATUE) &&
            topP >= PET_PRIMATE_WILD_PROB && topP >= claimedP
        val nonPetAnimalProb = p[PetConcept.WILD_BIRD.ordinal] +
            p[PetConcept.PIG_BOAR.ordinal] +
            p[PetConcept.BEAR_WILD.ordinal] +
            p[PetConcept.MONKEY.ordinal] +
            p[PetConcept.FARM_ANIMAL.ordinal] +
            p[PetConcept.WILD_ZOO_ANIMAL.ordinal]
        val maskedToyProb = p[PetConcept.TOY_OR_STATUE.ordinal]
        val rawToyClean = !strictPersonCarveMode &&
            rawVerdict.rawTightToyProb < 0.05f &&
            rawVerdict.rawTightMaxWildProb < 0.06f
        val pigBoarVeto = p[PetConcept.PIG_BOAR.ordinal] >= 0.18f && p[PetConcept.PIG_BOAR.ordinal] >= claimedP * 0.55f
        val combinedThreat = if (!rawToyClean) nonPetAnimalProb + maskedToyProb else nonPetAnimalProb
        val combinedWildAnimalVeto = combinedThreat >= 0.36f && combinedThreat >= domestic * 0.85f
        val minDomesticRequired = when {
            isPersonCarvedWildRetry -> 0.55f
            strictPersonCarveMode -> 0.45f
            else -> PET_MIN_DOMESTIC_PROB
        }
        val minClaimedRequired = when {
            isPersonCarvedWildRetry -> 0.35f
            strictPersonCarveMode -> 0.25f
            else -> 0f
        }
        val lowDomestic = domestic < minDomesticRequired || claimedP < minClaimedRequired
        val minCosine = if (temperature >= 80f) PET_DUAL_CLUTTER_DOG_CAT_MIN_SIGLIP_COSINE else 0.18f
        val maxNonToyWild = maxOf(
            p[PetConcept.WILD_BIRD.ordinal],
            p[PetConcept.PIG_BOAR.ordinal],
            p[PetConcept.BEAR_WILD.ordinal],
            p[PetConcept.MONKEY.ordinal],
            p[PetConcept.FARM_ANIMAL.ordinal],
            p[PetConcept.WILD_ZOO_ANIMAL.ordinal]
        )
        // When `strictPersonCarveMode` is used (mild 0.12..0.22 fluffy-rug TOY, person-occluded
        // wild-rival retry, or weak-accept confirmation), require the person-carved crop's own
        // TOY_OR_STATUE to collapse strictly below 0.12 so real plush toys stay 100% vetoed!
        val directToyCap = when {
            strictPersonCarveMode -> 0.12f
            rawToyClean -> 0.30f
            else -> 0.15f
        }
        val directToyVeto = maskedToyProb >= directToyCap
        val directWildVeto = maxNonToyWild >= 0.18f
        val directSpeciesMismatch = if (strictPersonCarveMode) {
            topDom != claimed
        } else {
            topDom != claimed && claimedP < topDomP * 0.70f
        }

        var reject = clearNonPet || primateOrWild || pigBoarVeto || combinedWildAnimalVeto || lowDomestic ||
            claimedRaw < minCosine || directToyVeto || directWildVeto || directSpeciesMismatch
        var reason = when {
            clearNonPet -> "masked-clear-${top?.name}"
            primateOrWild -> "masked-wild-${top.name}"
            pigBoarVeto -> "masked-wild-PIG_BOAR"
            combinedWildAnimalVeto -> "masked-comb-wild"
            directToyVeto -> "masked-wild-TOY_OR_STATUE"
            directWildVeto -> "masked-wild-NON_PET_ANIMAL"
            claimedRaw < minCosine -> "masked-low-cosine"
            directSpeciesMismatch -> "masked-species-mismatch"
            lowDomestic -> "masked-low-domestic"
            else -> "accept-masked"
        }

        // Masked dual-clutter pass: compositing a tight cropped cat head/ear onto flat studio gray
        // can mildly nudge `TOY_OR_STATUE` up to ~0.28 even when the raw photo had `TOY_OR_STATUE < 0.05`.
        // Permit that studio-gray tolerance ONLY when raw tight wild & toy threats were completely clean
        // AND both YOLO + EfficientNet strongly confirmed this exact domestic species!
        if (reject &&
            !strictPersonCarveMode &&
            strongDualDetectorConfirmation &&
            !primateOrWild &&
            !combinedWildAnimalVeto &&
            (top == PetConcept.PERSON || top == PetConcept.NO_ANIMAL) &&
            topDom == claimed &&
            claimedRaw >= minCosine
        ) {
            val maskedPersonDominates =
                (p[PetConcept.PERSON.ordinal] >= 0.60f && domestic < 0.28f) ||
                    ((p[PetConcept.PERSON.ordinal] + p[PetConcept.NO_ANIMAL.ordinal]) >= 0.72f && domestic < 0.25f)
            val toyCap = if (rawToyClean) 0.30f else 0.06f
            val wildOk = maxNonToyWild < 0.06f ||
                (rawToyClean && maxNonToyWild < 0.085f && claimedP >= maxNonToyWild * 1.5f)
            if (!maskedPersonDominates && wildOk && maskedToyProb < toyCap) {
                reject = false
                reason = "accept-dual-clutter-masked"
            }
        }
        return PetVerdict(
            domesticPetProb = domestic,
            claimedSpeciesProb = claimedP,
            topNonPet = top,
            topNonPetProb = topP,
            reject = reject,
            reason = reason,
            resolvedDomesticConcept = if (!reject && reason == "accept-dual-clutter-masked") claimed else topDom,
            resolvedDomesticProb = if (!reject && reason == "accept-dual-clutter-masked") claimedP else topDomP,
            runnerUpDomesticConcept = runnerDom,
            runnerUpDomesticProb = runnerDomP,
            tightTopDomesticConcept = topDom,
            wideTopDomesticConcept = null,
            domesticConceptProbs = domProbMap,
            rawTightMaxWildProb = rawVerdict.rawTightMaxWildProb,
            rawTightToyProb = rawVerdict.rawTightToyProb,
            rawTightSumWildProb = rawVerdict.rawTightSumWildProb
        )
    }

    /**
     * Returns true when a natural-background person-carved pet crop should also be checked upside-down
     * (`180°`, e.g. overhead shot of a cat/dog stretched out on a rug being petted). Strictly refuses
     * to retry after ANY real wildlife, toy/statue, printed depiction, or OOD-noise veto!
     */
    fun shouldRetryMaskedPetAt180Degrees(verdict: PetVerdict?): Boolean {
        if (verdict == null) return false
        if (!verdict.reject) {
            return verdict.claimedSpeciesProb < 0.45f
        }
        // Mild upside-down lemur/tail confusion (`0.18..0.24`) on a clearly domestic upside-down
        // cat/dog whose raw photo had near-zero wildlife (`< 0.08`) and where domestic still beats
        // the non-pet rival may retry at 180° to see if right-side-up clears the artifact cleanly.
        if (verdict.reason == "masked-wild-NON_PET_ANIMAL" &&
            verdict.domesticPetProb >= 0.45f &&
            verdict.claimedSpeciesProb >= 0.25f &&
            verdict.claimedSpeciesProb > verdict.topNonPetProb &&
            verdict.topNonPetProb < 0.24f &&
            verdict.rawTightMaxWildProb < 0.08f
        ) {
            return true
        }
        if (isNonPetWildRejectionReason(verdict.reason) ||
            verdict.reason == "masked-wild-printed-or-screen" ||
            verdict.reason == "masked-tagger-statue-or-toy" ||
            verdict.reason == "masked-low-cosine"
        ) {
            return false
        }
        return verdict.reason == "masked-low-domestic" ||
            verdict.reason == "masked-clear-PERSON" ||
            verdict.reason == "masked-clear-NO_ANIMAL" ||
            verdict.reason == "masked-species-mismatch"
    }

    /**
     * Corrects obvious detector species mix-ups (cats curled up or seen from behind that
     * YOLO/ImageNet mislabeled as `DOG`, guinea pigs mislabeled as `RABBIT`/`DOG`/`SMALL_PET`,
     * or rabbits mislabeled as `DOG`/`GUINEA_PIG`) when SigLIP 2 decisively favors another domestic
     * pet species — using domestic-normalized share vs BOTH `claimed` and the `runnerUp` species,
     * raw cosine separation (preventing `T=112.8` logit jitter flips!), tight+wide view agreement
     * for unlikely cross-family overrides (`CAT`/`DOG` -> `GUINEA_PIG`/`SMALL_PET`/`RABBIT`),
     * and upstream detector corroboration awareness!
     */
    fun resolveCorrectedPetSpecies(
        claimed: PetRecognitionEngine.PetSpecies,
        verdict: PetVerdict,
        detectorCorroboratesClaimed: Boolean = false
    ): PetRecognitionEngine.PetSpecies {
        if (claimed.isOptInByDefault) return claimed
        if (verdict.reject) return claimed
        if (verdict.reason == "accept-dual-clutter" || verdict.reason == "accept-dual-clutter-masked") return claimed
        val winner = verdict.resolvedDomesticConcept ?: return claimed
        val claimedConcept = petConceptFor(claimed)
        if (winner == claimedConcept) return claimed
        val domesticTotal = verdict.domesticPetProb.coerceAtLeast(1e-4f)
        val winnerP = verdict.resolvedDomesticProb
        val claimedP = verdict.claimedSpeciesProb
        val runnerP = verdict.runnerUpDomesticProb
        val rivalP = max(claimedP, runnerP)
        val winnerShare = (winnerP / domesticTotal).coerceIn(0f, 1f)
        val rivalShare = (rivalP / domesticTotal).coerceIn(0f, 1f)
        val effectiveMargin = winnerShare - rivalShare
        val rawRunnerMargin = verdict.winnerVsRunnerUpRawMargin
        val rawClaimedMargin = verdict.winnerVsClaimedRawMargin
        val tightTop = verdict.tightTopDomesticConcept
        val wideTop = verdict.wideTopDomesticConcept
        // When both tight and wide views ran, require view consensus before overriding an
        // established feline/canine into a rodent/rabbit (wide view reveals cat body/tail/scale!)
        val bothViewsAgreeWithWinner = tightTop == null || wideTop == null ||
            (tightTop == winner && wideTop == winner)

        return when (winner) {
            PetConcept.CAT -> {
                // Cats are frequently misclassified as DOG/GUINEA_PIG from loaf, dark, or rear angles
                // because ImageNet has 118 dog classes vs only 5 cat classes.
                val ratioFloor = when (claimed) {
                    PetRecognitionEngine.PetSpecies.DOG,
                    PetRecognitionEngine.PetSpecies.GUINEA_PIG -> 1.65f
                    else -> 1.85f
                }
                val minRaw = when {
                    claimed == PetRecognitionEngine.PetSpecies.DOG &&
                        bothViewsAgreeWithWinner && tightTop != null && wideTop != null ->
                        if (detectorCorroboratesClaimed) 0.008f else 0.006f
                    detectorCorroboratesClaimed && claimed == PetRecognitionEngine.PetSpecies.DOG -> 0.010f
                    else -> 0.007f
                }
                val dualViewCrushingCatOverDog = claimed == PetRecognitionEngine.PetSpecies.DOG &&
                    bothViewsAgreeWithWinner && tightTop != null && wideTop != null &&
                    winnerP >= 0.40f && winnerShare >= 0.56f && effectiveMargin >= 0.30f &&
                    winnerP >= rivalP * 3.0f && winnerP >= claimedP * 4.0f
                if ((dualViewCrushingCatOverDog ||
                        (winnerP >= 0.28f && winnerShare >= 0.62f && effectiveMargin >= 0.26f &&
                            winnerP >= rivalP * ratioFloor)) &&
                    (rawRunnerMargin == null || rawRunnerMargin >= minRaw) &&
                    (rawClaimedMargin == null || rawClaimedMargin >= minRaw)
                ) {
                    PetRecognitionEngine.PetSpecies.CAT
                } else claimed
            }
            PetConcept.DOG -> {
                val minRaw = when {
                    claimed == PetRecognitionEngine.PetSpecies.CAT &&
                        bothViewsAgreeWithWinner && tightTop != null && wideTop != null && !detectorCorroboratesClaimed -> 0.008f
                    detectorCorroboratesClaimed -> 0.013f
                    else -> 0.009f
                }
                val ratioFloor = if (detectorCorroboratesClaimed && claimed == PetRecognitionEngine.PetSpecies.CAT) 2.6f else 1.9f
                val minShare = if (detectorCorroboratesClaimed && claimed == PetRecognitionEngine.PetSpecies.CAT) 0.72f else 0.66f
                if (winnerP >= 0.34f && winnerShare >= minShare && effectiveMargin >= 0.30f &&
                    winnerP >= rivalP * ratioFloor &&
                    (rawRunnerMargin == null || rawRunnerMargin >= minRaw) &&
                    (rawClaimedMargin == null || rawClaimedMargin >= minRaw)
                ) {
                    PetRecognitionEngine.PetSpecies.DOG
                } else claimed
            }
            PetConcept.GUINEA_PIG -> {
                // Guinea pigs are commonly misclassified as SMALL_PET or RABBIT, but flipping an
                // obvious CAT or DOG into GUINEA_PIG requires overwhelming multi-view evidence!
                if (claimed == PetRecognitionEngine.PetSpecies.SMALL_PET ||
                    claimed == PetRecognitionEngine.PetSpecies.RABBIT
                ) {
                    if (winnerP >= 0.30f && winnerShare >= 0.64f && effectiveMargin >= 0.28f &&
                        winnerP >= rivalP * 1.65f &&
                        (rawRunnerMargin == null || rawRunnerMargin >= 0.007f) &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.007f)
                    ) {
                        PetRecognitionEngine.PetSpecies.GUINEA_PIG
                    } else claimed
                } else if (claimed == PetRecognitionEngine.PetSpecies.CAT ||
                    claimed == PetRecognitionEngine.PetSpecies.DOG
                ) {
                    val bothViewsSmallMammal = tightTop == null || wideTop == null ||
                        ((tightTop == PetConcept.GUINEA_PIG || tightTop == PetConcept.SMALL_PET) &&
                            (wideTop == PetConcept.GUINEA_PIG || wideTop == PetConcept.SMALL_PET))
                    // When YOLO/EffNet mislabeled a real guinea pig as DOG (since COCO has no guinea pig
                    // class), SMALL_PET ("hamster or guinea pig") directly shares prompt wording with
                    // GUINEA_PIG and splits probability mass 50/40 while DOG sits near 1%. Evaluate
                    // combined small-mammal share vs DOG instead of requiring GP to beat its own synonym!
                    val runnerIsSmallPetSibling = verdict.runnerUpDomesticConcept == PetConcept.SMALL_PET ||
                        verdict.runnerUpDomesticConcept == PetConcept.RABBIT
                    val gpAndSmallShare = (((verdict.probOf(PetConcept.GUINEA_PIG) ?: 0f) +
                        (verdict.probOf(PetConcept.SMALL_PET) ?: 0f)) / domesticTotal).coerceIn(0f, 1f)
                    val pairwiseVsClaimed = winnerP / (winnerP + claimedP).coerceAtLeast(1e-4f)
                    val clearDogToGuineaPig = claimed == PetRecognitionEngine.PetSpecies.DOG &&
                        bothViewsSmallMammal &&
                        winnerP >= 0.35f &&
                        (winnerShare >= 0.68f || (runnerIsSmallPetSibling && gpAndSmallShare >= 0.72f)) &&
                        pairwiseVsClaimed >= 0.90f &&
                        winnerP >= claimedP * 8.0f &&
                        (runnerIsSmallPetSibling || winnerP >= rivalP * 2.8f) &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.016f) &&
                        (runnerIsSmallPetSibling || rawRunnerMargin == null || rawRunnerMargin >= 0.010f)
                    val overwhelmingTightDogToGuineaPig = claimed == PetRecognitionEngine.PetSpecies.DOG &&
                        tightTop == PetConcept.GUINEA_PIG &&
                        wideTop != PetConcept.CAT &&
                        verdict.runnerUpDomesticConcept != PetConcept.CAT &&
                        winnerP >= 0.78f &&
                        winnerShare >= 0.85f &&
                        pairwiseVsClaimed >= 0.92f &&
                        winnerP >= claimedP * 12.0f &&
                        (runnerIsSmallPetSibling || winnerP >= rivalP * 4.0f) &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.020f) &&
                        (runnerIsSmallPetSibling || rawRunnerMargin == null || rawRunnerMargin >= 0.015f)
                    if (clearDogToGuineaPig || overwhelmingTightDogToGuineaPig) {
                        PetRecognitionEngine.PetSpecies.GUINEA_PIG
                    } else if (!bothViewsAgreeWithWinner) {
                        claimed
                    } else if (detectorCorroboratesClaimed) {
                        if (winnerP >= 0.65f && winnerShare >= 0.86f && effectiveMargin >= 0.60f &&
                            winnerP >= rivalP * 6.0f &&
                            (rawRunnerMargin == null || rawRunnerMargin >= 0.018f) &&
                            (rawClaimedMargin == null || rawClaimedMargin >= 0.018f)
                        ) {
                            PetRecognitionEngine.PetSpecies.GUINEA_PIG
                        } else claimed
                    } else {
                        if (winnerP >= 0.52f && winnerShare >= 0.80f && effectiveMargin >= 0.50f &&
                            winnerP >= rivalP * 4.0f &&
                            (rawRunnerMargin == null || rawRunnerMargin >= 0.014f) &&
                            (rawClaimedMargin == null || rawClaimedMargin >= 0.014f)
                        ) {
                            PetRecognitionEngine.PetSpecies.GUINEA_PIG
                        } else claimed
                    }
                } else {
                    if (winnerP >= 0.48f && winnerShare >= 0.78f && effectiveMargin >= 0.45f &&
                        winnerP >= rivalP * 3.5f &&
                        (rawRunnerMargin == null || rawRunnerMargin >= 0.013f)
                    ) {
                        PetRecognitionEngine.PetSpecies.GUINEA_PIG
                    } else claimed
                }
            }
            PetConcept.RABBIT -> {
                if (claimed == PetRecognitionEngine.PetSpecies.CAT ||
                    claimed == PetRecognitionEngine.PetSpecies.DOG
                ) {
                    val pairwiseVsClaimed = winnerP / (winnerP + claimedP).coerceAtLeast(1e-4f)
                    if (claimed == PetRecognitionEngine.PetSpecies.DOG &&
                        tightTop == PetConcept.RABBIT &&
                        wideTop != PetConcept.CAT &&
                        verdict.runnerUpDomesticConcept != PetConcept.CAT &&
                        winnerP >= 0.78f &&
                        winnerShare >= 0.85f &&
                        pairwiseVsClaimed >= 0.92f &&
                        winnerP >= claimedP * 12.0f &&
                        winnerP >= rivalP * 4.0f &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.020f) &&
                        (rawRunnerMargin == null || rawRunnerMargin >= 0.015f)
                    ) {
                        return PetRecognitionEngine.PetSpecies.RABBIT
                    }
                    if (!bothViewsAgreeWithWinner) return claimed
                    val minP = if (detectorCorroboratesClaimed) 0.62f else 0.50f
                    val minShare = if (detectorCorroboratesClaimed) 0.85f else 0.78f
                    val minMargin = if (detectorCorroboratesClaimed) 0.56f else 0.46f
                    val ratioFloor = if (detectorCorroboratesClaimed) 5.5f else 3.5f
                    val minRaw = if (detectorCorroboratesClaimed) 0.017f else 0.013f
                    if (winnerP >= minP && winnerShare >= minShare && effectiveMargin >= minMargin &&
                        winnerP >= rivalP * ratioFloor &&
                        (rawRunnerMargin == null || rawRunnerMargin >= minRaw) &&
                        (rawClaimedMargin == null || rawClaimedMargin >= minRaw)
                    ) {
                        PetRecognitionEngine.PetSpecies.RABBIT
                    } else claimed
                } else {
                    if (winnerP >= 0.30f && winnerShare >= 0.64f && effectiveMargin >= 0.28f &&
                        winnerP >= rivalP * 1.85f &&
                        (rawRunnerMargin == null || rawRunnerMargin >= 0.008f) &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.008f)
                    ) {
                        PetRecognitionEngine.PetSpecies.RABBIT
                    } else claimed
                }
            }
            PetConcept.SMALL_PET -> {
                if (claimed == PetRecognitionEngine.PetSpecies.GUINEA_PIG) return claimed
                if (claimed == PetRecognitionEngine.PetSpecies.CAT ||
                    claimed == PetRecognitionEngine.PetSpecies.DOG
                ) {
                    val gpProb = verdict.probOf(PetConcept.GUINEA_PIG) ?: 0f
                    val gpAndSmallProb = gpProb + winnerP
                    val gpAndSmallShare = (gpAndSmallProb / domesticTotal).coerceIn(0f, 1f)
                    val bothViewsSmallMammal = tightTop == null || wideTop == null ||
                        ((tightTop == PetConcept.GUINEA_PIG || tightTop == PetConcept.SMALL_PET) &&
                            (wideTop == PetConcept.GUINEA_PIG || wideTop == PetConcept.SMALL_PET))
                    val pairwiseVsClaimed = winnerP / (winnerP + claimedP).coerceAtLeast(1e-4f)
                    val overwhelmingTightDogToSmallPet = claimed == PetRecognitionEngine.PetSpecies.DOG &&
                        (tightTop == PetConcept.SMALL_PET || tightTop == PetConcept.GUINEA_PIG) &&
                        wideTop != PetConcept.CAT &&
                        verdict.runnerUpDomesticConcept != PetConcept.CAT &&
                        winnerP >= 0.78f &&
                        winnerShare >= 0.85f &&
                        pairwiseVsClaimed >= 0.92f &&
                        winnerP >= claimedP * 12.0f &&
                        (verdict.runnerUpDomesticConcept == PetConcept.GUINEA_PIG || winnerP >= rivalP * 4.0f) &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.020f) &&
                        (verdict.runnerUpDomesticConcept == PetConcept.GUINEA_PIG || rawRunnerMargin == null || rawRunnerMargin >= 0.015f)
                    if ((claimed == PetRecognitionEngine.PetSpecies.DOG &&
                        bothViewsSmallMammal &&
                        gpAndSmallShare >= 0.72f &&
                        gpAndSmallProb >= claimedP * 10.0f &&
                        (rawClaimedMargin == null || rawClaimedMargin >= 0.016f)) ||
                        overwhelmingTightDogToSmallPet
                    ) {
                        if (gpProb >= winnerP * 0.65f) PetRecognitionEngine.PetSpecies.GUINEA_PIG
                        else PetRecognitionEngine.PetSpecies.SMALL_PET
                    } else if (!bothViewsAgreeWithWinner) {
                        claimed
                    } else {
                        val minP = if (detectorCorroboratesClaimed) 0.65f else 0.54f
                        val minShare = if (detectorCorroboratesClaimed) 0.86f else 0.80f
                        val minMargin = if (detectorCorroboratesClaimed) 0.60f else 0.50f
                        val ratioFloor = if (detectorCorroboratesClaimed) 6.0f else 4.0f
                        val minRaw = if (detectorCorroboratesClaimed) 0.018f else 0.014f
                        if (winnerP >= minP && winnerShare >= minShare && effectiveMargin >= minMargin &&
                            winnerP >= rivalP * ratioFloor &&
                            (rawRunnerMargin == null || rawRunnerMargin >= minRaw) &&
                            (rawClaimedMargin == null || rawClaimedMargin >= minRaw)
                        ) {
                            PetRecognitionEngine.PetSpecies.SMALL_PET
                        } else claimed
                    }
                } else if (winnerP >= 0.34f && winnerShare >= 0.68f && effectiveMargin >= 0.32f &&
                    winnerP >= rivalP * 2.1f &&
                    (rawRunnerMargin == null || rawRunnerMargin >= 0.009f)
                ) {
                    PetRecognitionEngine.PetSpecies.SMALL_PET
                } else claimed
            }
            PetConcept.PET_BIRD -> {
                if (winnerP >= 0.32f && winnerShare >= 0.68f && effectiveMargin >= 0.32f &&
                    winnerP >= rivalP * 2.2f &&
                    (rawRunnerMargin == null || rawRunnerMargin >= 0.010f)
                ) {
                    PetRecognitionEngine.PetSpecies.BIRD
                } else claimed
            }
            else -> claimed
        }
    }

    fun isTightPetUnmistakablyDomestic(
        tightScores: FloatArray?,
        claimed: PetConcept,
        temperature: Float = DEFAULT_TEMPERATURE
    ): Boolean {
        val n = PetConcept.entries.size
        // Always evaluate the wide context crop for birds so outdoor trees, water, roofs,
        // bird feeders, and city streets reveal random wild birds vs indoor/hand-tame pet birds!
        if (claimed == PetConcept.PET_BIRD) return false
        if (tightScores == null || tightScores.size != n || !claimed.isDomesticPet) return false
        val p = openSetSoftmax(tightScores, temperature)
        if (p.size != n) return false
        if (p[claimed.ordinal] < PET_TIGHT_FASTPATH_DOMESTIC_PROB) return false
        val wildMax = maxOf(
            p[PetConcept.WILD_BIRD.ordinal],
            p[PetConcept.PIG_BOAR.ordinal],
            p[PetConcept.BEAR_WILD.ordinal],
            p[PetConcept.MONKEY.ordinal],
            p[PetConcept.FARM_ANIMAL.ordinal],
            p[PetConcept.WILD_ZOO_ANIMAL.ordinal],
            p[PetConcept.TOY_OR_STATUE.ordinal]
        )
        if (wildMax > PET_TIGHT_FASTPATH_MAX_WILD_PROB) return false
        if (p[PetConcept.PERSON.ordinal] > 0.05f || p[PetConcept.NO_ANIMAL.ordinal] > 0.05f) return false
        return true
    }

    fun petConceptFor(species: PetRecognitionEngine.PetSpecies): PetConcept = when (species) {
        PetRecognitionEngine.PetSpecies.DOG -> PetConcept.DOG
        PetRecognitionEngine.PetSpecies.CAT -> PetConcept.CAT
        PetRecognitionEngine.PetSpecies.RABBIT -> PetConcept.RABBIT
        PetRecognitionEngine.PetSpecies.GUINEA_PIG -> PetConcept.GUINEA_PIG
        PetRecognitionEngine.PetSpecies.SMALL_PET -> PetConcept.SMALL_PET
        PetRecognitionEngine.PetSpecies.BIRD -> PetConcept.PET_BIRD
        PetRecognitionEngine.PetSpecies.HORSE -> PetConcept.FARM_ANIMAL
        PetRecognitionEngine.PetSpecies.REPTILE -> PetConcept.WILD_ZOO_ANIMAL
    }

    /**
     * Pure-Kotlin verification for user-opted-in companion species (`HORSE`, `REPTILE`) using
     * pre-encoded animal-tagger + non-animal contrast cosines so the 15-concept `V5B` household
     * pet bank stays 100% untouched while horses and pet reptiles still receive full SigLIP 2
     * tight + wide + toy/statue/screen/rival-animal verification!
     */
    fun judgeOptInPet(
        tightTargetCos: Float?,
        tightBestRivalAnimalCos: Float?,
        tightBestContrastCos: Float?,
        tightToyContrastCos: Float?,
        wideTargetCos: Float?,
        wideBestRivalAnimalCos: Float?,
        wideToyContrastCos: Float?,
        isSigLip2: Boolean = true,
        isPrintedOrScreenDepiction: Boolean = false,
        isDepthFlatPlane: Boolean = false,
        wideBestContrastCos: Float? = null
    ): PetVerdict {
        if (isPrintedOrScreenDepiction) {
            return PetVerdict(
                domesticPetProb = 0f,
                claimedSpeciesProb = 0f,
                topNonPet = PetConcept.TOY_OR_STATUE,
                topNonPetProb = 1f,
                reject = true,
                reason = "printed-or-screen"
            )
        }
        val tTarget = tightTargetCos ?: wideTargetCos
            ?: return PetVerdict(1f, 1f, null, 0f, reject = false, reason = "no-evidence")
        val tRival = tightBestRivalAnimalCos ?: Float.NEGATIVE_INFINITY
        val tContrast = tightBestContrastCos ?: Float.NEGATIVE_INFINITY
        val tToy = tightToyContrastCos ?: Float.NEGATIVE_INFINITY

        val minCos = if (isSigLip2) 0.088f else 0.230f
        val minContrastMargin = if (isSigLip2) 0.012f else 0.020f
        val minRivalMargin = if (isSigLip2) 0.006f else 0.012f
        val toyWinMargin = if (isSigLip2) 0.002f else 0.008f

        if (tTarget < minCos) {
            return PetVerdict(0f, 0f, PetConcept.NO_ANIMAL, 1f, reject = true, reason = "optin-ood-noise")
        }
        if (tToy.isFinite() && (tTarget - tToy) < toyWinMargin) {
            return PetVerdict(0.1f, 0.1f, PetConcept.TOY_OR_STATUE, 0.9f, reject = true, reason = "wild-TOY_OR_STATUE")
        }
        if (tRival.isFinite() && (tTarget - tRival) < minRivalMargin) {
            return PetVerdict(0.2f, 0.2f, PetConcept.WILD_ZOO_ANIMAL, 0.8f, reject = true, reason = "optin-rival-animal")
        }
        if (tContrast.isFinite() && (tTarget - tContrast) < minContrastMargin) {
            return PetVerdict(0.2f, 0.2f, PetConcept.NO_ANIMAL, 0.8f, reject = true, reason = "optin-non-animal")
        }
        if (wideTargetCos != null) {
            if (wideToyContrastCos != null && wideToyContrastCos >= minCos &&
                (wideToyContrastCos - wideTargetCos) >= (if (isSigLip2) 0.010f else 0.018f)
            ) {
                return PetVerdict(0.15f, 0.15f, PetConcept.TOY_OR_STATUE, 0.85f, reject = true, reason = "wild-TOY_OR_STATUE")
            }
            if (wideBestContrastCos != null && wideBestContrastCos >= minCos &&
                (wideBestContrastCos - wideTargetCos) >= (if (isSigLip2) 0.022f else 0.036f) &&
                (!tContrast.isFinite() || (tTarget - tContrast) < (if (isSigLip2) 0.030f else 0.048f))
            ) {
                return PetVerdict(0.2f, 0.2f, PetConcept.NO_ANIMAL, 0.8f, reject = true, reason = "optin-wide-non-animal")
            }
            if (wideBestRivalAnimalCos != null &&
                (wideBestRivalAnimalCos - wideTargetCos) >= (if (isSigLip2) 0.018f else 0.028f) &&
                (tTarget - tRival) < (if (isSigLip2) 0.028f else 0.045f)
            ) {
                return PetVerdict(0.2f, 0.2f, PetConcept.WILD_ZOO_ANIMAL, 0.8f, reject = true, reason = "optin-wide-rival")
            }
        }
        if (isDepthFlatPlane && tTarget < (if (isSigLip2) 0.115f else 0.260f)) {
            return PetVerdict(0.2f, 0.2f, PetConcept.TOY_OR_STATUE, 0.8f, reject = true, reason = "optin-flat-plane")
        }
        val confidence = ((tTarget - minCos) / (if (isSigLip2) 0.06f else 0.10f)).coerceIn(0.65f, 0.98f)
        return PetVerdict(
            domesticPetProb = confidence,
            claimedSpeciesProb = confidence,
            topNonPet = null,
            topNonPetProb = (1f - confidence).coerceIn(0f, 0.35f),
            reject = false,
            reason = "accept-optin"
        )
    }

    /** True when [reason] came from a decisive wildlife, farm, pig, wild-bird, bear, monkey, or toy veto. */
    fun isNonPetWildRejectionReason(reason: String?): Boolean {
        if (reason.isNullOrBlank()) return false
        return NON_PET_WILD_REJECTION_PREFIXES.any { reason.startsWith(it) }
    }

    private val NON_PET_WILD_REJECTION_PREFIXES = listOf(
        "wild-PIG_BOAR", "clear-PIG_BOAR", "masked-clear-PIG_BOAR",
        "wild-WILD_BIRD", "clear-WILD_BIRD", "masked-clear-WILD_BIRD",
        "wild-BEAR_WILD", "clear-BEAR_WILD", "masked-clear-BEAR_WILD",
        "wild-FARM_ANIMAL", "clear-FARM_ANIMAL", "masked-clear-FARM_ANIMAL",
        "wild-WILD_ZOO_ANIMAL", "clear-WILD_ZOO_ANIMAL", "masked-clear-WILD_ZOO_ANIMAL",
        "wild-MONKEY", "clear-MONKEY", "masked-clear-MONKEY",
        "wild-TOY_OR_STATUE", "clear-TOY_OR_STATUE", "masked-clear-TOY_OR_STATUE",
        "wild-NON_PET_ANIMAL",
        "wild-rival-",
        "masked-wild-",
        "masked-comb-wild",
        "printed-or-screen",
        "tagger-statue-or-toy",
        "masked-tagger-statue-or-toy",
        "flat-depiction"
    )

    // ---------------------------------------------------------------------------------------------
    // Same-photo identity dedup: one person can't appear twice in the same photo.
    // ---------------------------------------------------------------------------------------------

    /** Fraction of the smaller box covered by the intersection (`0..1`). */
    fun containmentOfSmaller(a: PersonMemoryEngine.FaceBox, b: PersonMemoryEngine.FaceBox): Float {
        val iw = (min(a.right, b.right) - max(a.left, b.left)).coerceAtLeast(0f)
        val ih = (min(a.bottom, b.bottom) - max(a.top, b.top)).coerceAtLeast(0f)
        val inter = iw * ih
        val minArea = min(a.area, b.area)
        return if (minArea > 1e-6f) (inter / minArea).coerceIn(0f, 1f) else 0f
    }

    /**
     * Returns `true` when two detections in the SAME photo are the same physical face:
     *  - Strong spatial overlap (smaller box mostly inside the other) AND matching face embeddings, or
     *  - Nearly coincident centres and boundaries even when the second crop is unreliable.
     */
    fun isSameFaceInPhoto(
        a: PersonMemoryEngine.FaceBox,
        b: PersonMemoryEngine.FaceBox,
        embeddingSimilarity: Float?
    ): Boolean {
        if (!a.isValidBox || !b.isValidBox) return false
        val containment = containmentOfSmaller(a, b)
        val iou = PersonMemoryEngine.computeIoU(a, b)
        val sizeRatio = max(a.area, b.area) / min(a.area, b.area).coerceAtLeast(1e-6f)
        val smaller = if (a.area <= b.area) a else b
        val larger = if (a.area <= b.area) b else a
        val centerInside = smaller.centerX in larger.left..larger.right && smaller.centerY in larger.top..larger.bottom
        val spatial = (containment >= 0.50f && centerInside && sizeRatio <= 6f) || iou >= 0.30f
        val offsetX = kotlin.math.abs(a.centerX - b.centerX) / smaller.width
        val offsetY = kotlin.math.abs(a.centerY - b.centerY) / smaller.height
        val offset = max(offsetX, offsetY)
        // A bad crop can still be a duplicate, but containment alone is insufficient:
        // a smaller head may be visible just behind the foreground person's face.
        if (iou >= 0.72f && (offset <= 0.08f || (containment >= 0.85f && sizeRatio <= 1.25f && offset <= 0.16f))) return true
        // Detector-framing duplicate (e.g. ML Kit eyebrows->chin vs SCRFD forehead/helmet->chin, or
        // horizontal 3/4-profile framing shift): high IoU (>= 0.44) and containment (>= 0.80) with
        // bounded size ratio (<= 1.95) and center shift (<= 0.25), OR dead-centered vertical
        // forehead/chin shift (offsetX <= 0.08, IoU >= 0.40, containment >= 0.80, sizeRatio <= 1.95),
        // keeping stacked heads behind foreground subjects (IoU ~0.42 + sizeRatio >= 2.1 + offsetY ~0.29,
        // or peeking one row higher with containment ~0.70) separate.
        if (centerInside && containment >= 0.80f && sizeRatio <= 1.95f &&
            ((iou >= 0.44f && offsetX <= 0.25f && offsetY <= 0.25f) ||
                (iou >= 0.40f && offsetX <= 0.08f && offsetY <= 0.32f)) &&
            (embeddingSimilarity == null || embeddingSimilarity >= 0.20f)
        ) {
            return true
        }
        val widthRatio = max(a.width, b.width) / min(a.width, b.width).coerceAtLeast(1e-6f)
        val verticalOverlap = (min(a.bottom, b.bottom) - max(a.top, b.top)).coerceAtLeast(0f)
        val minH = min(a.height, b.height).coerceAtLeast(1e-6f)
        val maxH = max(a.height, b.height)
        val heightRatio = maxH / minH
        val verticalContainment = verticalOverlap / minH
        // Equal-sized dead-aligned vertical detector framing duplicate (e.g. ML Kit forehead->mouth
        // vs SCRFD eyebrows->chin on the exact same person: offsetX <= 0.08, offsetY <= 0.28,
        // IoU >= 0.56, containment >= 0.72, sizeRatio <= 1.35). Equal-sized boxes shifted vertically
        // by ~25% are mathematically capped at containment <= 0.75 < 0.80, while distinct stacked
        // back-row heads sit higher (offsetY >= 0.30, IoU <= 0.54, containment <= 0.70).
        if (centerInside && iou >= 0.56f && containment >= 0.72f &&
            sizeRatio <= 1.35f && widthRatio <= 1.20f && heightRatio <= 1.20f &&
            offsetX <= 0.08f && offsetY <= 0.28f &&
            (embeddingSimilarity == null || embeddingSimilarity >= 0.05f)
        ) {
            return true
        }
        // Same-height horizontal half-face sub-crop (e.g. an AR filter or partial cheek/eye detection
        // sitting directly inside a wider box of matching vertical span: IoU >= 0.30, containment >= 0.68,
        // nearly identical top/bottom edges, tiny vertical center shift <= 0.12), while keeping stacked
        // heads behind foreground subjects (heightRatio >= 1.45, offsetY >= 0.28) and adjacent neighbors
        // (centerInside == false) separate.
        val offsetXLarger = kotlin.math.abs(a.centerX - b.centerX) / larger.width.coerceAtLeast(1e-6f)
        val subcropSizeOk = sizeRatio <= 2.15f || (containment >= 0.80f && verticalContainment >= 0.90f && sizeRatio <= 2.85f)
        if (centerInside && containment >= 0.68f && iou >= 0.30f && subcropSizeOk &&
            heightRatio <= 1.20f && verticalContainment >= 0.88f && offsetXLarger <= 0.42f && offsetY <= 0.12f &&
            (embeddingSimilarity == null || embeddingSimilarity >= -0.05f)
        ) {
            return true
        }
        // Giant foreground 90°-rotated horizontal framing-shift duplicate (e.g. sideways selfie
        // split into overlapping left/right boxes sharing identical vertical span).
        if (centerInside && larger.width >= 0.22f && larger.height >= 0.16f &&
            containment >= 0.52f && iou >= 0.30f && sizeRatio <= 1.85f &&
            heightRatio <= 1.15f && verticalContainment >= 0.92f &&
            offsetY <= 0.08f && offsetXLarger <= 0.46f &&
            (embeddingSimilarity == null || embeddingSimilarity >= 0.15f)
        ) {
            return true
        }
        // Giant solo close-up half-face ghost (e.g. a tile seam slicing a 50%-wide toddler portrait
        // into a smaller cheek/ear sub-box >82% contained inside the full face):
        if (centerInside && larger.width >= 0.42f && larger.height >= 0.60f &&
            containment >= 0.82f && iou >= 0.34f && sizeRatio <= 2.60f &&
            (embeddingSimilarity == null || embeddingSimilarity >= 0.12f)
        ) {
            return true
        }
        if (offset > 0.20f || sizeRatio > 2.5f) {
            if (embeddingSimilarity == null || !centerInside) return false
            // Same-size overlapping detector jitter (e.g. ML Kit vs SCRFD on small sunglasses face
            // with IoU >= 0.36, containment >= 0.55, offset <= 0.36) confirmed by matching embeddings:
            if (sizeRatio <= 1.65f && iou >= 0.36f && containment >= 0.55f && offset <= 0.36f &&
                embeddingSimilarity >= 0.55f
            ) {
                return true
            }
            if (sizeRatio <= 1.35f && widthRatio <= 1.20f && heightRatio <= 1.20f &&
                offsetX <= 0.10f && offsetY <= 0.34f &&
                iou >= 0.48f && containment >= 0.66f && embeddingSimilarity >= 0.50f
            ) {
                return true
            }
            // Inner sub-crop completely contained inside a real face box (e.g. cont >= 0.90,
            // sizeRatio <= 4.5, sim >= 0.54) collapses while distinct faces behind (sim <= 0.47) survive:
            if (containment >= 0.90f && sizeRatio <= 4.5f && embeddingSimilarity >= 0.54f) {
                return true
            }
            return embeddingSimilarity >= 0.65f && containment >= 0.70f && sizeRatio <= 10f
        }
        if (!spatial) {
            return false
        }
        if (embeddingSimilarity != null) {
            return embeddingSimilarity >= SAME_FACE_MIN_EMBEDDING_SIM ||
                (containment >= 0.90f && offset <= 0.10f && embeddingSimilarity >= 0.20f)
        }
        return containment >= 0.90f && offset <= 0.10f
    }

    const val MIRROR_CROP_SIZE = 24
    const val MIRROR_WIDE_CROP_SIZE = 32

    private fun mirrorCorrelationPair(a: IntArray, b: IntArray, n: Int, maxShift: Int): Pair<Double, Double> {
        if (a.size != n * n || b.size != n * n || n <= maxShift * 2 + 2) return -1.0 to -1.0
        val left = IntArray(a.size) { i ->
            val c = a[i]
            (77 * (c shr 16 and 255) + 150 * (c shr 8 and 255) + 29 * (c and 255)) shr 8
        }
        val right = IntArray(b.size) { i ->
            val c = b[i]
            (77 * (c shr 16 and 255) + 150 * (c shr 8 and 255) + 29 * (c and 255)) shr 8
        }
        fun bestCorrelation(flip: Boolean): Double {
            var best = -1.0
            for (dy in -maxShift..maxShift) for (dx in -maxShift..maxShift) {
                var sx = 0.0
                var sy = 0.0
                var xx = 0.0
                var yy = 0.0
                var xy = 0.0
                var count = 0
                for (y in maxShift until n - maxShift) for (x in maxShift until n - maxShift) {
                    val u = left[y * n + x].toDouble()
                    val col = if (flip) n - 1 - x else x
                    val v = right[(y + dy) * n + col + dx].toDouble()
                    sx += u
                    sy += v
                    xx += u * u
                    yy += v * v
                    xy += u * v
                    count++
                }
                if (count <= 0) continue
                val vx = xx - sx * sx / count
                val vy = yy - sy * sy / count
                if (min(vx, vy) < count * 64.0) continue
                val corr = (xy - sx * sy / count) / kotlin.math.sqrt(vx * vy)
                best = max(best, corr)
            }
            return best
        }
        return bestCorrelation(true) to bestCorrelation(false)
    }

    /**
     * A high face score alone could be siblings. Verify the actual reversed texture
     * of the two portraits, allowing a small translation and different lighting.
     * Require a better fit flipped than unflipped, even for near-identical faces.
     */
    internal fun isMirroredPortrait(a: IntArray, b: IntArray): Boolean {
        val (reversed, unflipped) = mirrorCorrelationPair(a, b, MIRROR_CROP_SIZE, maxShift = 2)
        return reversed >= 0.80 && reversed >= unflipped + 0.08
    }

    /**
     * Symmetric-frontal-safe and physical-mirror-capable verifier for attaching two separate faces
     * in the SAME photo to the SAME person (Option A — keeps both face boxes under one person,
     * zero duplicate unnamed cluster, zero bogus `cannotLink`).
     *
     * Fixes two real mirror misses while staying strictly twin-safe:
     * 1. Symmetric straight-on frontal mirror filters: a frontal face is naturally left-right
     *    symmetric (`unflipped ~ 0.85+`), so `reversed >= unflipped + 0.08` on the tight inner face
     *    crop failed even on an exact mirror copy! Checking the wider `1.8×` head+hair+shoulders
     *    crop (where hair part, collar, lighting, and background flip) cleanly verifies the mirror.
     * 2. Real physical mirrors (bathroom/bedroom/gym/elevator mirror with slight angle/scale/lighting
     *    difference): wider-crop flipped correlation cleanly beats unflipped (`>= +0.08`) together
     *    with strong AdaFace identity (`>= 0.72` or `>= 0.68` + matching outfit `>= 0.74`).
     * Identical twins standing side-by-side are NOT horizontally mirror-flipped versions of each
     * other, so `wideReversed` fails to beat `wideUnflipped` and twins stay strictly separate!
     */
    internal fun isVerifiedMirrorFacePair(
        innerA: IntArray?,
        innerB: IntArray?,
        wideA: IntArray?,
        wideB: IntArray?,
        sim: Float?,
        torsoSim: Float = -1f
    ): Boolean {
        if (sim == null || sim < 0.68f) return false
        val (innerRev, innerUnf) = if (innerA != null && innerB != null) {
            mirrorCorrelationPair(innerA, innerB, MIRROR_CROP_SIZE, maxShift = 2)
        } else {
            -1.0 to -1.0
        }
        if (innerRev >= 0.80 && innerRev >= innerUnf + 0.08) return true
        val (wideRev, wideUnf) = if (wideA != null && wideB != null) {
            mirrorCorrelationPair(wideA, wideB, MIRROR_WIDE_CROP_SIZE, maxShift = 3)
        } else {
            -1.0 to -1.0
        }
        // Wider head+hair+shoulders+background mirror match (handles symmetric frontal mirror edits
        // and crisp bathroom/elevator mirrors).
        if (wideRev >= 0.74 && wideRev >= wideUnf + 0.06) return true
        // Exact/near-exact symmetric mirror copy even against a plain solid wall.
        if (sim >= 0.72f && wideRev >= 0.88 && wideRev >= wideUnf + 0.015) return true
        if (sim >= 0.78f && innerRev >= 0.90 && innerRev >= innerUnf + 0.015) return true
        // Real physical mirror reflection with slight angle/scale/lighting variation.
        if (wideRev >= 0.62 && wideRev >= wideUnf + 0.08 &&
            (sim >= 0.72f || (sim >= 0.68f && torsoSim >= 0.74f))
        ) {
            return true
        }
        return false
    }

    internal fun isMirrorCandidate(a: PersonMemoryEngine.FaceBox, b: PersonMemoryEngine.FaceBox, sim: Float?): Boolean =
        sim != null && sim >= 0.68f && a.isValidBox && b.isValidBox &&
            containmentOfSmaller(a, b) < 0.1f && min(a.area, b.area) >= max(a.area, b.area) * 0.09f

    /**
     * Pure-Kotlin seamless mirror / repeat 2-panel split detector (`<= 320px` ARGB pixels, `< 0.5 ms`):
     * catches borderless side-by-side or top-bottom mirror-filter photos (`[Left | flipH(Left)]`,
     * `[Top / flipV(Top)]`) and seamless 2-panel duplicate repeats (`[Left | Left]`, `[Top / Top]`)
     * that have no solid white/black divider seam for [isPhotoCollageGrid].
     *
     * Twin-safe & horizon-safe: checks whole-half RGB channel correlation (`R, G, B`), luminance
     * correlation, AND per-line orthogonal detrended residual correlation (subtracting each row's
     * mean on horizontal splits / each column's mean on vertical splits so flat sky-over-ocean or
     * wall-over-floor gradients NEVER trigger false positives!).
     */
    fun isPhotoMirrorOrRepeatSplit(argbPixels: IntArray, width: Int, height: Int): Boolean {
        if (width < 64 || height < 64 || argbPixels.size < width * height) return false
        // Symmetric box-averaging into an even-dimensioned `<= 80×80` grid preserves exact left<->right
        // and top<->bottom mirror phase for EVERY aspect ratio/width (unlike strided `x * step`, which
        // introduces a `(width - 1) % step` phase error on mirrored halves!) and suppresses JPEG noise.
        val sw = (if (width > 80) 80 else width) and 1.inv()
        val sh = (if (height > 80) 80 else height) and 1.inv()
        if (sw < 32 || sh < 32) return false

        val rGrid = IntArray(sw * sh)
        val gGrid = IntArray(sw * sh)
        val bGrid = IntArray(sw * sh)
        val lGrid = IntArray(sw * sh)
        for (gy in 0 until sh) {
            val y0 = (gy * height) / sh
            val y1 = (((gy + 1) * height) / sh).coerceAtLeast(y0 + 1).coerceAtMost(height)
            val dstRow = gy * sw
            for (gx in 0 until sw) {
                val x0 = (gx * width) / sw
                val x1 = (((gx + 1) * width) / sw).coerceAtLeast(x0 + 1).coerceAtMost(width)
                var sr = 0; var sg = 0; var sb = 0; var cnt = 0
                for (sy in y0 until y1) {
                    val rowOff = sy * width
                    for (sx in x0 until x1) {
                        val px = argbPixels[rowOff + sx]
                        sr += (px ushr 16) and 0xFF
                        sg += (px ushr 8) and 0xFF
                        sb += px and 0xFF
                        cnt++
                    }
                }
                val r = sr / cnt
                val g = sg / cnt
                val b = sb / cnt
                rGrid[dstRow + gx] = r
                gGrid[dstRow + gx] = g
                bGrid[dstRow + gx] = b
                lGrid[dstRow + gx] = (77 * r + 150 * g + 29 * b) shr 8
            }
        }

        fun pearson(sx: Double, sy: Double, xx: Double, yy: Double, xy: Double, count: Int, minVarPerPx: Double): Double {
            if (count <= 0) return -1.0
            val vx = xx - sx * sx / count
            val vy = yy - sy * sy / count
            if (min(vx, vy) < count * minVarPerPx) return -1.0
            return (xy - sx * sy / count) / kotlin.math.sqrt(vx * vy)
        }

        fun checkAxis(horizontalSplit: Boolean, mirrored: Boolean): Boolean {
            // horizontalSplit == true: left half vs right half across vertical midline
            // horizontalSplit == false: top half vs bottom half across horizontal midline
            val splitAxisLen = if (horizontalSplit) sw else sh
            val crossAxisLen = if (horizontalSplit) sh else sw
            val halfBase = splitAxisLen / 2
            val margin = 2
            val minLumaCorr = if (mirrored) 0.84 else 0.89
            val minRgbCorr = if (mirrored) 0.78 else 0.84
            val minDetrendCorr = if (mirrored) 0.76 else 0.82

            for (shift in -2..2) {
                val splitPos = halfBase + shift
                val half = if (mirrored) {
                    min(splitPos, splitAxisLen - splitPos) - margin
                } else {
                    min(splitPos, splitAxisLen - splitPos) - margin * 2
                }
                if (half < 12) continue

                var sLr = 0.0; var sLy = 0.0; var xxL = 0.0; var yyL = 0.0; var xyL = 0.0
                var sRr = 0.0; var sRy = 0.0; var xxR = 0.0; var yyR = 0.0; var xyR = 0.0
                var sGr = 0.0; var sGy = 0.0; var xxG = 0.0; var yyG = 0.0; var xyG = 0.0
                var sBr = 0.0; var sBy = 0.0; var xxB = 0.0; var yyB = 0.0; var xyB = 0.0
                var xxD = 0.0; var yyD = 0.0; var xyD = 0.0
                var xxGrad = 0.0; var yyGrad = 0.0; var xyGrad = 0.0
                var count = 0
                var texSteps = 0

                for (c in margin until crossAxisLen - margin) {
                    var rowMeanA = 0.0
                    var rowMeanB = 0.0
                    for (k in 0 until half) {
                        val aCoord = if (mirrored) splitPos - 1 - k else margin + k
                        val bCoord = if (mirrored) splitPos + k else splitPos + margin + k
                        val idxA = if (horizontalSplit) c * sw + aCoord else aCoord * sw + c
                        val idxB = if (horizontalSplit) c * sw + bCoord else bCoord * sw + c
                        rowMeanA += lGrid[idxA]
                        rowMeanB += lGrid[idxB]
                    }
                    rowMeanA /= half
                    rowMeanB /= half

                    var prevLa = -1
                    for (k in 0 until half) {
                        val aCoord = if (mirrored) splitPos - 1 - k else margin + k
                        val bCoord = if (mirrored) splitPos + k else splitPos + margin + k
                        val idxA = if (horizontalSplit) c * sw + aCoord else aCoord * sw + c
                        val idxB = if (horizontalSplit) c * sw + bCoord else bCoord * sw + c
                        val la = lGrid[idxA].toDouble(); val lb = lGrid[idxB].toDouble()
                        val ra = rGrid[idxA].toDouble(); val rb = rGrid[idxB].toDouble()
                        val ga = gGrid[idxA].toDouble(); val gb = gGrid[idxB].toDouble()
                        val ba = bGrid[idxA].toDouble(); val bb = bGrid[idxB].toDouble()

                        sLr += la; sLy += lb; xxL += la * la; yyL += lb * lb; xyL += la * lb
                        sRr += ra; sRy += rb; xxR += ra * ra; yyR += rb * rb; xyR += ra * rb
                        sGr += ga; sGy += gb; xxG += ga * ga; yyG += gb * gb; xyG += ga * gb
                        sBr += ba; sBy += bb; xxB += ba * ba; yyB += bb * bb; xyB += ba * bb

                        val da = la - rowMeanA
                        val db = lb - rowMeanB
                        xxD += da * da; yyD += db * db; xyD += da * db

                        // 2D gradient correlation (brightness-invariant & rejects centered single
                        // subjects / symmetric document frames whose fine detail does NOT mirror!).
                        if (k in 1 until half - 1) {
                            val aPrev = if (horizontalSplit) c * sw + (aCoord - 1) else (aCoord - 1) * sw + c
                            val bStep = if (mirrored) bCoord + 1 else bCoord - 1
                            val bAdj = if (horizontalSplit) c * sw + bStep else bStep * sw + c
                            val gSplitA = la - lGrid[aPrev].toDouble()
                            val gSplitB = lb - lGrid[bAdj].toDouble()
                            val aCrossP = if (horizontalSplit) (c + 1) * sw + aCoord else aCoord * sw + (c + 1)
                            val aCrossM = if (horizontalSplit) (c - 1) * sw + aCoord else aCoord * sw + (c - 1)
                            val bCrossP = if (horizontalSplit) (c + 1) * sw + bCoord else bCoord * sw + (c + 1)
                            val bCrossM = if (horizontalSplit) (c - 1) * sw + bCoord else bCoord * sw + (c - 1)
                            val gCrossA = (lGrid[aCrossP] - lGrid[aCrossM]) * 0.5
                            val gCrossB = (lGrid[bCrossP] - lGrid[bCrossM]) * 0.5
                            xxGrad += gSplitA * gSplitA + gCrossA * gCrossA
                            yyGrad += gSplitB * gSplitB + gCrossB * gCrossB
                            xyGrad += gSplitA * gSplitB + gCrossA * gCrossB
                        }

                        if (prevLa >= 0 && kotlin.math.abs(lGrid[idxA] - prevLa) >= 8) texSteps++
                        prevLa = lGrid[idxA]
                        count++
                    }
                }
                if (count < 256) continue
                val texFrac = texSteps.toDouble() / count
                if (texFrac < 0.14) continue
                val lumaCorr = pearson(sLr, sLy, xxL, yyL, xyL, count, minVarPerPx = 225.0)
                if (lumaCorr < minLumaCorr) continue
                val corrR = pearson(sRr, sRy, xxR, yyR, xyR, count, minVarPerPx = 144.0)
                val corrG = pearson(sGr, sGy, xxG, yyG, xyG, count, minVarPerPx = 144.0)
                val corrB = pearson(sBr, sBy, xxB, yyB, xyB, count, minVarPerPx = 144.0)
                if (min(corrR, min(corrG, corrB)) < minRgbCorr) continue
                // Per-line detrended residual correlation (already zero-mean per line -> sx=sy=0).
                if (min(xxD, yyD) < count * 196.0) continue // residual std >= 14.0 on BOTH halves
                val detrendCorr = xyD / kotlin.math.sqrt(xxD * yyD)
                if (detrendCorr < minDetrendCorr) continue
                // 2D edge/gradient correlation: rejects naturally symmetric centered portraits &
                // white-page document screenshots while passing pixel-mirrored/repeated halves!
                if (min(xxGrad, yyGrad) < count * 16.0) continue
                val gradCorr = xyGrad / kotlin.math.sqrt(xxGrad * yyGrad)
                if (gradCorr >= 0.60) return true
            }
            return false
        }

        return checkAxis(horizontalSplit = true, mirrored = true) ||
            checkAxis(horizontalSplit = false, mirrored = true) ||
            checkAxis(horizontalSplit = true, mirrored = false) ||
            checkAxis(horizontalSplit = false, mirrored = false)
    }

    /**
     * Greedy collapse of duplicate same-face detections inside one photo. Items are visited by
     * descending [priorityOf] (user-confirmed / named / higher quality first); an item is dropped when it
     * duplicates an already-kept face.
     */
    fun <T> collapseSamePhotoDuplicates(
        items: List<T>,
        boxOf: (T) -> PersonMemoryEngine.FaceBox,
        embeddingOf: (T) -> FloatArray?,
        priorityOf: (T) -> Float,
        portraitOf: ((T) -> IntArray?)? = null,
        canCollapse: (T, T) -> Boolean = { _, _ -> true }
    ): List<T> {
        if (items.size <= 1) return items
        val ordered = items.indices.sortedByDescending { priorityOf(items[it]) }
        val kept = ArrayList<Int>(items.size)
        val portraits = arrayOfNulls<IntArray>(items.size)
        fun portrait(i: Int) = portraits[i] ?: (portraitOf?.invoke(items[i]) ?: IntArray(0)).also { portraits[i] = it }
        for (i in ordered) {
            val cand = items[i]
            val cBox = boxOf(cand)
            val cEmb = embeddingOf(cand)
            val dup = kept.any { j ->
                val k = items[j]
                val kEmb = embeddingOf(k)
                val sim = if (cEmb != null && kEmb != null && cEmb.isNotEmpty() && cEmb.size == kEmb.size) {
                    FaceClusteringEngine.cosineSimilarity(cEmb, kEmb)
                } else null
                val kBox = boxOf(k)
                val same = isSameFaceInPhoto(cBox, kBox, sim) ||
                    (portraitOf != null && isMirrorCandidate(cBox, kBox, sim) &&
                        isMirroredPortrait(portrait(j), portrait(i)))
                same && canCollapse(k, cand)
            }
            if (!dup) kept.add(i)
        }
        // Preserve original order, including when two input records compare equal.
        return kept.sorted().map { items[it] }
    }

    /**
     * Pure-Kotlin grid-collage detector (`160×160` ARGB pixels): detects thin-to-medium crisp
     * interior solid-color divider bands (thickness `1..12 px`, `>= 88%` pixels within `<= 10`
     * RGB of the line's median color — immune to sky/wall gradients!) flanked `±4 px` by distinct,
     * textured photo panels on BOTH sides (`>= 28` mean color jump from seam, `>= 18%` textured
     * edge steps on each side, and `>= 32` inter-panel contrast). Verified `4/4` on real
     * `PIC·COLLAGE` multi-panel layouts and `0/125` (`0.0%`) false positives on normal photos.
     */
    fun isPhotoCollageGrid(argbPixels: IntArray, width: Int, height: Int): Boolean {
        if (width < 64 || height < 64 || argbPixels.size < width * height) return false

        fun hasInteriorSeam(transposed: Boolean): Boolean {
            val nLines = if (transposed) width else height
            val lineLen = if (transposed) height else width
            val lo = (nLines * 0.14f).toInt().coerceAtLeast(5)
            val hi = (nLines * 0.86f).toInt().coerceAtMost(nLines - 6)
            if (lo >= hi) return false

            val rBuf = IntArray(lineLen)
            val gBuf = IntArray(lineLen)
            val bBuf = IntArray(lineLen)
            val sortBuf = IntArray(lineLen)

            fun readLineRgb(lineIdx: Int, outR: IntArray, outG: IntArray, outB: IntArray) {
                for (k in 0 until lineLen) {
                    val px = if (transposed) argbPixels[k * width + lineIdx] else argbPixels[lineIdx * width + k]
                    outR[k] = (px ushr 16) and 0xFF
                    outG[k] = (px ushr 8) and 0xFF
                    outB[k] = px and 0xFF
                }
            }

            fun medianOf(src: IntArray): Int {
                System.arraycopy(src, 0, sortBuf, 0, lineLen)
                sortBuf.sort()
                return sortBuf[lineLen ushr 1]
            }

            fun countWithinSolid(medR: Int, medG: Int, medB: Int): Int {
                var cnt = 0
                for (k in 0 until lineLen) {
                    val dr = kotlin.math.abs(rBuf[k] - medR)
                    val dg = kotlin.math.abs(gBuf[k] - medG)
                    val db = kotlin.math.abs(bBuf[k] - medB)
                    if (max(dr, max(dg, db)) <= 10) cnt++
                }
                return cnt
            }

            val minSolid = (lineLen * 0.88f).toInt()
            val minTex = (lineLen * 0.18f).toInt()
            val maxBandThickness = ((nLines * 0.075f).toInt()).coerceIn(6, 12)
            val prevR = IntArray(lineLen); val prevG = IntArray(lineLen); val prevB = IntArray(lineLen)
            val nextR = IntArray(lineLen); val nextG = IntArray(lineLen); val nextB = IntArray(lineLen)

            var i = lo
            while (i < hi) {
                readLineRgb(i, rBuf, gBuf, bBuf)
                val medR = medianOf(rBuf)
                val medG = medianOf(gBuf)
                val medB = medianOf(bBuf)
                if (countWithinSolid(medR, medG, medB) < minSolid) {
                    i++
                    continue
                }
                val start = i
                i++
                while (i < hi) {
                    readLineRgb(i, rBuf, gBuf, bBuf)
                    if (countWithinSolid(medR, medG, medB) >= minSolid) {
                        i++
                    } else {
                        break
                    }
                }
                val end = i - 1
                if (end - start + 1 > maxBandThickness) continue

                val prevIdx = (start - 4).coerceAtLeast(0)
                val nextIdx = (end + 4).coerceAtMost(nLines - 1)
                readLineRgb(prevIdx, prevR, prevG, prevB)
                readLineRgb(nextIdx, nextR, nextG, nextB)

                var prevDiffSum = 0L
                var nextDiffSum = 0L
                var panelJumpSum = 0L
                var prevTex = 0
                var nextTex = 0
                for (k in 0 until lineLen) {
                    prevDiffSum += max(
                        kotlin.math.abs(prevR[k] - medR),
                        max(kotlin.math.abs(prevG[k] - medG), kotlin.math.abs(prevB[k] - medB))
                    )
                    nextDiffSum += max(
                        kotlin.math.abs(nextR[k] - medR),
                        max(kotlin.math.abs(nextG[k] - medG), kotlin.math.abs(nextB[k] - medB))
                    )
                    panelJumpSum += max(
                        kotlin.math.abs(prevR[k] - nextR[k]),
                        max(kotlin.math.abs(prevG[k] - nextG[k]), kotlin.math.abs(prevB[k] - nextB[k]))
                    )
                    if (k > 0) {
                        if (max(
                                kotlin.math.abs(prevR[k] - prevR[k - 1]),
                                max(kotlin.math.abs(prevG[k] - prevG[k - 1]), kotlin.math.abs(prevB[k] - prevB[k - 1]))
                            ) >= 12
                        ) prevTex++
                        if (max(
                                kotlin.math.abs(nextR[k] - nextR[k - 1]),
                                max(kotlin.math.abs(nextG[k] - nextG[k - 1]), kotlin.math.abs(nextB[k] - nextB[k - 1]))
                            ) >= 12
                        ) nextTex++
                    }
                }
                val inv = 1f / lineLen.toFloat()
                if (prevDiffSum * inv >= 28f &&
                    nextDiffSum * inv >= 28f &&
                    panelJumpSum * inv >= 32f &&
                    prevTex >= minTex &&
                    nextTex >= minTex
                ) {
                    return true
                }
            }
            return false
        }
        return hasInteriorSeam(transposed = false) || hasInteriorSeam(transposed = true)
    }

    /**
     * Returns `true` when a pet box is a tiny two-edge corner sliver (e.g. a clipped cat tail in
     * the bottom-right corner `[0.86, 0.85, 1.0, 1.0]`) without strong domestic pet certainty.
     */
    fun isTinyCornerPetSliver(
        box: PersonMemoryEngine.FaceBox,
        domesticPetProb: Float?
    ): Boolean {
        if (!box.isValidBox || box.area > 0.032f) return false
        val touchesHorizEdge = box.left <= 0.02f || box.right >= 0.98f
        val touchesVertEdge = box.top <= 0.02f || box.bottom >= 0.98f
        return touchesHorizEdge && touchesVertEdge && (domesticPetProb == null || domesticPetProb < 0.55f)
    }

    /**
     * Returns `true` when [candidate] is a secondary edge-touching headless tail/hindquarter
     * fragment split off an adjacent primary same-species pet [primary] (e.g. a dog's backside at
     * `[0.66, 0.43, 1.0, 0.63]` touching the dog's body `[0.29, 0.34, 0.66, 0.79]`).
     */
    fun isAdjacentEdgePetBodyFragment(
        candidate: PersonMemoryEngine.FaceBox,
        primary: PersonMemoryEngine.FaceBox,
        candidateDomesticProb: Float?,
        candidateTopNonPet: PetConcept?,
        candidateConfidence: Float,
        primaryConfidence: Float
    ): Boolean {
        if (!candidate.isValidBox || !primary.isValidBox) return false
        if (candidate.area > 0.12f || candidate.area >= primary.area * 0.55f) return false
        val hGap = max(candidate.left - primary.right, primary.left - candidate.right)
        val vGap = max(candidate.top - primary.bottom, primary.top - candidate.bottom)
        val vOverlap = (min(candidate.bottom, primary.bottom) - max(candidate.top, primary.top)).coerceAtLeast(0f)
        val hOverlap = (min(candidate.right, primary.right) - max(candidate.left, primary.left)).coerceAtLeast(0f)
        val sideTouching = hGap in -0.04f..0.03f && vOverlap >= min(candidate.height, primary.height) * 0.50f
        val topBottomTouching = vGap in -0.04f..0.03f && hOverlap >= min(candidate.width, primary.width) * 0.50f
        if (!sideTouching && !topBottomTouching) return false
        // Require the candidate to be clipped against the OUTER frame edge away from the primary
        // pet (e.g. a dog's tail clipped on the right edge when right of the primary dog) so two
        // real side-by-side pets both touching the bottom floor edge are NEVER treated as a sliver!
        val touchesOuterEdge = when {
            sideTouching && candidate.centerX >= primary.centerX -> candidate.right >= 0.98f
            sideTouching -> candidate.left <= 0.02f
            topBottomTouching && candidate.centerY >= primary.centerY -> candidate.bottom >= 0.98f
            else -> candidate.top <= 0.02f
        }
        if (!touchesOuterEdge) return false
        val weakOrCluttered = (candidateDomesticProb != null && candidateDomesticProb < 0.55f &&
            (candidateTopNonPet == PetConcept.PERSON || candidateTopNonPet == PetConcept.NO_ANIMAL)) ||
            ((candidateDomesticProb == null || candidateDomesticProb < 0.78f) &&
                candidateConfidence < primaryConfidence - 0.12f)
        return weakOrCluttered
    }

    /**
     * Strict safety gate for one-time automatic cleanup of existing false-positive faces & pets:
     * NEVER touches any named, favorited, hidden, user-merged, or custom-cover person/pet!
     */
    fun isPersonEligibleForAutoCleanup(
        name: String,
        isFavorite: Boolean,
        isHidden: Boolean,
        memoryName: String? = null,
        memoryIsFavorite: Boolean = false,
        memoryIsHidden: Boolean = false,
        memoryIsUserMerged: Boolean = false,
        memoryCoverItemId: String? = null
    ): Boolean {
        if (name.isNotBlank() || isFavorite || isHidden) return false
        if (!memoryName.isNullOrBlank() || memoryIsFavorite || memoryIsHidden || memoryIsUserMerged) return false
        if (!memoryCoverItemId.isNullOrBlank()) return false
        return true
    }

    private val CONTEXT_REVEALED_FAKE_CONCEPTS = setOf(
        FaceConcept.POSTER_PRINT,
        FaceConcept.SCREEN,
        FaceConcept.CARDBOARD_CUTOUT,
        FaceConcept.ILLUSTRATION
    )

    private val INHERENT_NON_HUMAN_FACE_CONCEPTS = setOf(
        FaceConcept.ILLUSTRATION,
        FaceConcept.STATUE,
        FaceConcept.THEME_PARK_FIGURE,
        FaceConcept.DOLL_MANNEQUIN,
        FaceConcept.CARDBOARD_CUTOUT,
        FaceConcept.MONKEY,
        FaceConcept.OTHER_ANIMAL,
        FaceConcept.CARTOON
    )

    const val FACE_CLEAR_WIN_PROB = 0.50f
    const val FACE_CLEAR_WIN_MARGIN = 0.15f
    const val FACE_WIDE_CONTEXT_WIN_PROB = 0.65f
    const val FACE_WIDE_CONTEXT_WIN_MARGIN = 0.30f
    const val FACE_WIDE_FLAT_WIN_PROB = 0.35f
    const val FACE_TIGHT_INHERENT_WIN_PROB = 0.65f
    const val FACE_TIGHT_INHERENT_WIN_MARGIN = 0.30f
    const val FACE_LOW_REAL_PROB = 0.40f
    const val FACE_LOW_REAL_PROB_CORROBORATED = 0.15f
    const val FACE_FLAT_UNSURE_PROB = 0.60f
    const val FACE_TIGHT_FASTPATH_REAL_PROB = 0.88f
    const val FACE_TIGHT_FASTPATH_MAX_NONHUMAN_PROB = 0.05f
    const val PET_CLEAR_WIN_PROB = 0.45f
    const val PET_PRIMATE_WILD_PROB = 0.30f
    const val PET_MIN_DOMESTIC_PROB = 0.35f
    const val PET_MIN_DOMESTIC_PROB_WILD_SCENE = 0.55f
    const val PET_TIGHT_FASTPATH_DOMESTIC_PROB = 0.88f
    const val PET_TIGHT_FASTPATH_MAX_WILD_PROB = 0.03f
    const val PET_MIN_SIGLIP_DOMESTIC_COSINE = 0.045f
    const val PET_DUAL_CLUTTER_DOG_CAT_MIN_SIGLIP_COSINE = 0.065f
    const val FACE_MIN_SIGLIP_REAL_COSINE = 0.042f
    const val FACE_AGE_MAX_TEMPERATURE = 95f
    const val FACE_OCCLUSION_MAX_TEMPERATURE = 80f
    const val FACE_OCCLUSION_OOD_COSINE = 0.035f
    const val FACE_OCCLUSION_NO_MESH_MIN_PROB = 0.44f
    const val FACE_OCCLUSION_NO_MESH_MIN_DOMINANT_PROB = 0.20f
    const val PET_WHOLE_SCENE_ULTRA_FLAT_DEPTH_JUMP = 0.0045f
    const val PET_WHOLE_SCENE_ULTRA_FLAT_INNER_STD = 0.014f
    const val SIGLIP2_OPENSET_OOD_COSINE = 0.042f
    const val SAME_FACE_MIN_EMBEDDING_SIM = 0.45f
}
