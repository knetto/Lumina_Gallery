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

    /** Pet concepts: the first four are real domestic pets. */
    enum class PetConcept(val isDomesticPet: Boolean) {
        DOG(true),
        CAT(true),
        RABBIT_SMALL_PET(true),
        PET_BIRD(true),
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
        val reason: String
    )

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
        val p = softmax(tightScores, temperature)
        if (p[FaceConcept.REAL_HUMAN.ordinal] < FACE_TIGHT_FASTPATH_REAL_PROB) return false
        for (i in 0 until n) {
            if (FaceConcept.entries[i].isRealHuman) continue
            if (p[i] > FACE_TIGHT_FASTPATH_MAX_NONHUMAN_PROB) return false
        }
        return true
    }

    /**
     * Face verdict from raw cosine similarities of the tight + wide crops against [FaceConcept] prompts.
     *
     * Rejects when:
     *  1. A single non-human concept clearly wins (`p >= 0.50` and beats real-human by `>= 0.15`), or
     *  2. Real-human probability is low (`< 0.25`) — the crop looks like several kinds of fake at once, or
     *  3. The verdict is unsure (`realHuman < 0.45`) AND depth says the face sits on a flat 2D plane.
     *
     * [hasStrongLivingCorroboration] (e.g. a smiling, eyes-open, high-SCRFD face filling the frame with a
     * confirmed YOLO body) relaxes rule 2 & 3 so real-but-unusual photos (heavy filters, stage lighting)
     * are never removed by an unsure verdict.
     */
    fun judgeFace(
        tightScores: FloatArray?,
        wideScores: FloatArray?,
        isDepthFlatPlane: Boolean = false,
        hasStrongLivingCorroboration: Boolean = false,
        temperature: Float = DEFAULT_TEMPERATURE
    ): FaceVerdict {
        val n = FaceConcept.entries.size
        if ((tightScores == null || tightScores.size != n) && (wideScores == null || wideScores.size != n)) {
            return FaceVerdict(1f, null, 0f, reject = false, reason = "no-evidence")
        }
        val p = averageProbabilities(listOf(tightScores, wideScores), n, temperature)
        val pTight = if (tightScores != null && tightScores.size == n) softmax(tightScores, temperature) else null
        val pWide = if (wideScores != null && wideScores.size == n) softmax(wideScores, temperature) else null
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
                if (isDepthFlatPlane && !hasStrongLivingCorroboration && cp >= FACE_WIDE_FLAT_WIN_PROB && cp > wideReal) {
                    if (wideFlatPosterWin == null || cp > pWide[wideFlatPosterWin.ordinal]) {
                        wideFlatPosterWin = c
                    }
                }
            }
        }
        var tightInherentWin: FaceConcept? = null
        var tightInherentWinProb = 0f
        if (pTight != null) {
            val tightReal = pTight[FaceConcept.REAL_HUMAN.ordinal]
            for (c in INHERENT_NON_HUMAN_FACE_CONCEPTS) {
                val cp = pTight[c.ordinal]
                if (cp >= FACE_TIGHT_INHERENT_WIN_PROB && (cp - tightReal) >= FACE_TIGHT_INHERENT_WIN_MARGIN && cp > tightInherentWinProb) {
                    tightInherentWin = c
                    tightInherentWinProb = cp
                }
            }
        }

        val clearWinner = topP >= FACE_CLEAR_WIN_PROB && (topP - real) >= FACE_CLEAR_WIN_MARGIN
        val lowReal = real < (if (hasStrongLivingCorroboration) FACE_LOW_REAL_PROB_CORROBORATED else FACE_LOW_REAL_PROB)
        val flatUnsure = isDepthFlatPlane && !hasStrongLivingCorroboration && real < FACE_FLAT_UNSURE_PROB
        val reject = clearWinner || wideContextWin != null || wideFlatPosterWin != null || tightInherentWin != null || lowReal || flatUnsure
        val effectiveTop = top ?: wideContextWin ?: tightInherentWin ?: wideFlatPosterWin
        val effectiveTopP = maxOf(topP, wideContextWinProb, tightInherentWinProb)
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
     * Pet verdict from raw cosine similarities of tight + wide crops against [PetConcept] prompts.
     * The claimed species must stay plausible and domestic pets as a group must dominate monkeys, farm
     * animals, zoo wildlife, toys/statues, people and empty scenes.
     */
    fun judgePet(
        tightScores: FloatArray?,
        wideScores: FloatArray?,
        claimed: PetConcept,
        hasLivestockOrZooInScene: Boolean = false,
        temperature: Float = DEFAULT_TEMPERATURE
    ): PetVerdict {
        val n = PetConcept.entries.size
        if ((tightScores == null || tightScores.size != n) && (wideScores == null || wideScores.size != n)) {
            return PetVerdict(1f, 1f, null, 0f, reject = false, reason = "no-evidence")
        }
        val p = averageProbabilities(listOf(tightScores, wideScores), n, temperature)
        var domestic = 0f
        var topIdx = -1
        var topP = 0f
        for (i in 0 until n) {
            val c = PetConcept.entries[i]
            if (c.isDomesticPet) {
                domestic += p[i]
            } else if (p[i] > topP) {
                topP = p[i]
                topIdx = i
            }
        }
        val claimedP = p[claimed.ordinal]
        val top = if (topIdx >= 0) PetConcept.entries[topIdx] else null
        val minDomestic = if (hasLivestockOrZooInScene) PET_MIN_DOMESTIC_PROB_WILD_SCENE else PET_MIN_DOMESTIC_PROB
        val clearNonPet = topP >= PET_CLEAR_WIN_PROB && topP > domestic
        val primateOrWild = (top == PetConcept.MONKEY || top == PetConcept.WILD_ZOO_ANIMAL || top == PetConcept.FARM_ANIMAL) &&
            topP >= PET_PRIMATE_WILD_PROB && topP >= claimedP
        val lowDomestic = domestic < minDomestic
        val reject = clearNonPet || primateOrWild || lowDomestic
        val reason = when {
            clearNonPet -> "clear-${top?.name}"
            primateOrWild -> "wild-${top.name}"
            lowDomestic -> "low-domestic"
            else -> "accept"
        }
        return PetVerdict(domestic, claimedP, top, topP, reject, reason)
    }

    fun petConceptFor(species: PetRecognitionEngine.PetSpecies): PetConcept = when (species) {
        PetRecognitionEngine.PetSpecies.DOG -> PetConcept.DOG
        PetRecognitionEngine.PetSpecies.CAT -> PetConcept.CAT
        PetRecognitionEngine.PetSpecies.RABBIT,
        PetRecognitionEngine.PetSpecies.SMALL_PET -> PetConcept.RABBIT_SMALL_PET
        PetRecognitionEngine.PetSpecies.BIRD -> PetConcept.PET_BIRD
    }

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
     *  - Near-total overlap (`>= 0.80` containment, comparable size) even when embeddings are missing.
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
        if (!spatial) return false
        if (embeddingSimilarity != null) {
            return embeddingSimilarity >= SAME_FACE_MIN_EMBEDDING_SIM ||
                (containment >= 0.80f && sizeRatio <= 2.5f && embeddingSimilarity >= 0.20f)
        }
        return containment >= 0.80f && sizeRatio <= 2.5f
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
        priorityOf: (T) -> Float
    ): List<T> {
        if (items.size <= 1) return items
        val ordered = items.sortedByDescending(priorityOf)
        val kept = ArrayList<T>(items.size)
        for (cand in ordered) {
            val cBox = boxOf(cand)
            val cEmb = embeddingOf(cand)
            val dup = kept.any { k ->
                val kEmb = embeddingOf(k)
                val sim = if (cEmb != null && kEmb != null && cEmb.isNotEmpty() && cEmb.size == kEmb.size) {
                    FaceClusteringEngine.cosineSimilarity(cEmb, kEmb)
                } else null
                isSameFaceInPhoto(cBox, boxOf(k), sim)
            }
            if (!dup) kept.add(cand)
        }
        // Preserve original relative order for stable face indices
        val keptSet = kept.toHashSet()
        return items.filter { it in keptSet }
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
    const val SAME_FACE_MIN_EMBEDDING_SIM = 0.45f
}
