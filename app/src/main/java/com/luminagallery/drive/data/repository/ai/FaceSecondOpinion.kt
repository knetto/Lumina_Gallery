package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment

/** Reconsider a narrow miss only when the primary matcher has a clear visual leader. */
internal object FaceSecondOpinion {
    internal const val MIN_SECOND_OPINION_SIM = 0.48f
    internal const val MIN_DUAL_CONSENSUS_SCORE = 0.45f
    internal const val LVFACE_MIN_SECOND_OPINION_SIM = 0.48f
    internal const val LVFACE_MIN_DUAL_CONSENSUS_SCORE = 0.465f

    internal fun dualModelConsensusScore(glintSim: Float, adaFaceSim: Float): Float =
        (0.55f * glintSim + 0.45f * adaFaceSim).coerceIn(-1f, 1f)

    /**
     * Breaks an ambiguous tie between the top-2 rival human clusters (e.g. siblings, twins, or
     * lookalikes within the primary backbone's ambiguity margin `< 0.06f`) using calibrated
     * `0.55 * Primary + 0.45 * Secondary` dual-backbone consensus (`AdaFace-IR101 + LVFace-S`
     * cuts verification errors by 59% on clean portraits and 33% on small faces on 1,058-face eval).
     *
     * Strict safety invariants:
     *  - Adults only (`!face.ageBand.isYouth`), non-side-profile, `512-d`.
     *  - Both top-2 candidates must be scored by the secondary backbone (`verify`), and the
     *    winner must beat the runner-up by `>= minConsensusMargin (0.055f)` in consensus space
     *    AND `>= minSecondarySim (0.48f)` on the secondary backbone itself.
     *  - Never bypasses forbidden/unavailable/same-photo/negative-prototype/youth firewalls.
     */
    fun disambiguateAmbiguousRivals(
        face: PhotoFaceForAssignment,
        candidates: List<ClusterCandidate>,
        unavailable: Set<String>,
        rejectedPairs: Set<String>,
        minSecondarySim: Float = LVFACE_MIN_SECOND_OPINION_SIM,
        minConsensusMargin: Float = 0.055f,
        others: List<PhotoFaceForAssignment> = emptyList(),
        verify: (String) -> Float?
    ): FaceClusteringEngine.MatchResult? {
        if (face.ageBand.isYouth || face.isSideProfileOnly || face.isBackgroundPasserby || face.isUnclearBlurryOnly || face.embedding.size != 512) return null
        val engine = FaceClusteringEngine
        var firstCand: ClusterCandidate? = null
        var firstSim = -1f
        var secondCand: ClusterCandidate? = null
        var secondSim = -1f
        for (person in candidates) {
            if (person.centroid.size != 512) continue
            val score = similarity(face, person)
            if (score > firstSim) {
                secondCand = firstCand
                secondSim = firstSim
                firstCand = person
                firstSim = score
            } else if (score > secondSim) {
                secondCand = person
                secondSim = score
            }
        }
        val c1 = firstCand ?: return null
        val c2 = secondCand ?: return null
        // Only engage when primary backbone genuinely has a close ambiguous tie above the adult floor!
        val baseFloor = engine.adultVisualFloorForModelVersion(512, c1.embeddingModelVersion, isSingletonTarget = c1.sampleCount <= 1)
        if (firstSim < baseFloor - 0.015f || firstSim - secondSim >= 0.065f) return null
        if (c1.ageBand.isYouth || c2.ageBand.isYouth) return null

        val v1 = verify(c1.personId) ?: return null
        val v2 = verify(c2.personId) ?: return null
        if (!v1.isFinite() || !v2.isFinite()) return null

        val cons1 = dualModelConsensusScore(firstSim, v1)
        val cons2 = dualModelConsensusScore(secondSim, v2)
        val firstWins = cons1 >= cons2
        val winCand = if (firstWins) c1 else c2
        val loseCand = if (firstWins) c2 else c1
        val wp = if (firstWins) firstSim else secondSim
        val ws = if (firstWins) v1 else v2
        val wc = if (firstWins) cons1 else cons2
        val lc = if (firstWins) cons2 else cons1
        if (winCand.personId in unavailable || winCand.personId in face.forbiddenPersonIds) return null
        if (winCand.sampleCount < 2 && !winCand.isNamed && !winCand.isFavorite) return null
        if (winCand.ageBand.isYouth) return null
        // Enforce user-rejected lookalike sibling separation with a stricter consensus margin.
        val isRejectedRivalPair = engine.isRejectedPair(winCand, loseCand, rejectedPairs)
        val effectiveMargin = if (isRejectedRivalPair) maxOf(minConsensusMargin, 0.085f) else minConsensusMargin
        if (ws < minSecondarySim || wc - lc < effectiveMargin) return null
        val winFloor = engine.adultVisualFloorForModelVersion(512, winCand.embeddingModelVersion, isSingletonTarget = false)
        if (wp < winFloor - 0.015f || wc < winFloor) return null
        // Require a healthy centroid floor so a single noisy prototype cannot drive a tie-break.
        val centroidCos = engine.cosineSimilarity(face.embedding, winCand.centroid)
        if (centroidCos < 0.28f) return null
        // Same-photo rival protection: do not steal winCand if another face in this photo beats us cleanly.
        if (others.any { other ->
                other.faceIndex != face.faceIndex &&
                    other.embedding.size == 512 &&
                    winCand.personId !in other.forbiddenPersonIds &&
                    similarity(other, winCand) >= wp + 0.03f
            }
        ) {
            return null
        }
        // Full subspace-aware negative prototype safety check
        val negCheck = engine.evaluateNegativeRepulsionWithSubspace(
            query = face.embedding,
            candidateCentroid = winCand.centroid,
            negativePrototypes = winCand.negativePrototypes,
            positiveRawSim = wp
        )
        if (negCheck.isHardVeto) return null
        return FaceClusteringEngine.MatchResult(
            personId = winCand.personId,
            similarity = wc,
            rawVisualSimilarity = wp,
            requiredThreshold = winFloor
        )
    }

    fun retry(
        face: PhotoFaceForAssignment,
        others: List<PhotoFaceForAssignment>,
        candidates: List<ClusterCandidate>,
        unavailable: Set<String>,
        rejectedPairs: Set<String>,
        minSecondOpinionSim: Float = MIN_SECOND_OPINION_SIM,
        minDualConsensusScore: Float = MIN_DUAL_CONSENSUS_SCORE,
        allowSteepProfile: Boolean = false,
        verify: (String) -> Float?
    ): FaceClusteringEngine.MatchResult? {
        // AdaFace / LVFace second-opinion excels on low-res, blurry, sunglasses & readable background
        // cameos where the primary backbone misses narrowly; LVFace-S ViT (`allowSteepProfile = true`)
        // can also verify corroborated 45–62° angled adult faces with a stricter ViT floor.
        if (face.ageBand.isYouth || (face.isSideProfileOnly && !allowSteepProfile) || face.embedding.size != 512) return null
        val isDegradedOrBg = face.isBackgroundPasserby || face.isUnclearBlurryOnly || face.isSideProfileOnly
        val engine = FaceClusteringEngine
        var leader: ClusterCandidate? = null
        var best = -1f
        var runnerUp = -1f
        // Even excluded or already claimed identities count as lookalikes.
        for (person in candidates) {
            val score = similarity(face, person)
            if (score > best) {
                runnerUp = best
                leader = person
                best = score
            } else runnerUp = maxOf(runnerUp, score)
        }
        val winner = leader ?: return null
        val id = winner.personId
        val winnerAdultDelta = if (!winner.ageBand.isYouth) {
            engine.adultCosineDeltaForModelVersion(512, winner.embeddingModelVersion)
        } else 0f
        val qualityPenalty = if (face.qualityScore < 0.35f) engine.SMALL_FACE_MATCH_PENALTY else 0f
        val baseRawFloor = when {
            face.isSideProfileOnly -> engine.ARCFACE_CLUSTER_MATCH_THRESHOLD
            isDegradedOrBg -> engine.ARCFACE_BACKGROUND_PASSERBY_MIN_RAW_SIM
            else -> engine.ARCFACE_CLUSTER_MATCH_THRESHOLD
        } + winnerAdultDelta
        val upperFloor = when {
            face.isSideProfileOnly -> maxOf(engine.ARCFACE_SIDE_PROFILE_MIN_EFF_SIM, engine.ARCFACE_CLUSTER_MATCH_THRESHOLD + qualityPenalty)
            isDegradedOrBg -> maxOf(engine.ARCFACE_BACKGROUND_PASSERBY_MIN_EFF_SIM, engine.ARCFACE_CLUSTER_MATCH_THRESHOLD + qualityPenalty)
            else -> engine.ARCFACE_CLUSTER_MATCH_THRESHOLD + qualityPenalty
        } + winnerAdultDelta
        val baseBand = if (isDegradedOrBg) 0.055f else engine.MAX_CALIBRATION_RELAXATION
        val minBand = baseRawFloor - baseBand
        if (best < minBand || best >= upperFloor ||
            best - runnerUp < (if (isDegradedOrBg) .10f else .09f) || id in unavailable || id in face.forbiddenPersonIds ||
            winner.ageBand.isYouth ||
            winner.sampleCount < 2 || !(winner.isNamed || winner.isFavorite) ||
            winner.centroid.size != 512 || engine.cosineSimilarity(face.embedding, winner.centroid) < .38f + winnerAdultDelta ||
            others.any { it.faceIndex != face.faceIndex && similarity(it, winner) >= best - .06f }
        ) return null

        val calibrate = engine.onDemandClusterCalibrations(candidates, rejectedPairs)
        val original = calibrate(winner)
        if (original.thresholdDelta > 0f || original.extraAmbiguityMargin > 0f) return null
        // Run all the usual negative-prototype, ambiguity and calibration checks before inference.
        val relaxBand = baseBand + qualityPenalty
        val relaxDelta = -relaxBand
        val match = engine.findBestMatchingCluster(
            embedding = face.embedding, candidates = candidates,
            forbiddenPersonIds = face.forbiddenPersonIds + unavailable,
            faceAgeBand = face.ageBand, faceQuality = face.qualityScore, photoEpochMs = face.photoEpochMs,
            context = face.context, rejectedPairs = rejectedPairs,
            calibrations = { candidate ->
                if (candidate.personId == id) original.copy(thresholdDelta = relaxDelta)
                else calibrate(candidate)
            },
            maxCalibrationRelaxationOverride = relaxBand,
            minAdultAllowedOverride = minBand
        ) ?: return null
        if (match.personId != id || match.rawVisualSimilarity < minBand) return null
        val second = verify(id) ?: return null
        val requiredSecond = when {
            face.isSideProfileOnly -> minSecondOpinionSim + 0.06f
            isDegradedOrBg -> minSecondOpinionSim + 0.04f
            else -> minSecondOpinionSim
        }
        val consensus = dualModelConsensusScore(match.rawVisualSimilarity, second)
        val requiredConsensus = if (isDegradedOrBg) minDualConsensusScore + 0.04f else minDualConsensusScore + 0.02f
        val accepted = second in requiredSecond..1.00001f ||
            (second >= requiredSecond - 0.02f && consensus >= requiredConsensus)
        return match.takeIf { accepted }
    }

    private fun similarity(face: PhotoFaceForAssignment, person: ClusterCandidate): Float {
        fun score(v: FloatArray) = if (v.size == face.embedding.size)
            FaceClusteringEngine.cosineSimilarity(face.embedding, v) else -1f
        val protoMax = person.prototypes
            .asSequence()
            .filter { person.ageBand.isYouth || !it.ageBand.isYouth }
            .maxOfOrNull { score(it.embedding) }
            ?: -1f
        return maxOf(score(person.centroid), protoMax)
    }
}
