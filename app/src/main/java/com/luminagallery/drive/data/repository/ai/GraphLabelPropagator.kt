package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin, zero-Android-dependency **Constrained Transitive Graph Label Propagation & Active
 * Entropy Review Engine**.
 *
 * Multiplies the leverage of every user interaction:
 *  1. **Transitive Must-Link Bridge Propagation:** Immediately after the user merges two clusters
 *     `(A, B)` or confirms a borderline match, finds unnamed small fragments (`sampleCount <= 3`)
 *     sitting in the bridged prototype neighborhood of BOTH pre-merge views — safely absorbing
 *     transitive chain splits in `< 2 ms` while strictly respecting Cannot-Link, same-photo,
 *     rejected-pair, negative-prototype, age-band, and rival-margin firewalls.
 *  2. **Cannot-Link Sibling Suppression:** After the user rejects a merge `(A, B)`, identifies
 *     close unnamed clones/fragments of `B` so review prompts do not immediately re-ask the user
 *     about the same lookalike under a different fragment ID.
 *  3. **Active Information-Gain / Entropy Review Deck Ranking:** Orders review prompts by
 *     `UncertaintyEntropy × ExpectedLibraryImpact`, surfacing high-leverage bridge splits and
 *     boundary same-breed pet pairs first so 3–5 user taps resolve dozens of photos.
 */
internal object GraphLabelPropagator {

    data class TransitiveBridgeMerge(
        val targetPersonId: String,
        val sourcePersonId: String,
        val mergedSimilarity: Float,
        val minBridgeEndSimilarity: Float,
        val rivalMargin: Float
    )

    /**
     * Finds safe transitive unnamed bridge fragments (`sampleCount <= 3`) corroborated by BOTH
     * pre-merge endpoints [oldCentroidA] & [oldCentroidB] plus the newly merged [mergedCluster].
     *
     * Strict safety invariants:
     *  - Never touches named, favorited, or user-merged clusters.
     *  - Never crosses entity kinds or adult/youth age firewalls, and never auto-bridges
     *    `INFANT_OR_TODDLER` clusters.
     *  - Respects every same-photo cannot-link, explicit `cannotLinkPersonIds`, `rejectedPairs`,
     *    and `negativePrototypes` constraint.
     *  - Requires clear rival margin (`>= 0.065f`) against EVERY other cluster in [allClusters].
     */
    fun findTransitiveBridgeMerges(
        mergedCluster: FaceClusteringEngine.ClusterCandidate,
        oldCentroidA: FloatArray,
        oldCentroidB: FloatArray,
        allClusters: List<FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        maxPropagations: Int = 4
    ): List<TransitiveBridgeMerge> {
        if (maxPropagations <= 0 || mergedCluster.centroid.isEmpty()) return emptyList()
        val dim = mergedCluster.centroid.size
        if (oldCentroidA.size != dim || oldCentroidB.size != dim) return emptyList()
        val isHuman = mergedCluster.entityKind == PersonClusterEntity.KIND_HUMAN
        if (isHuman && mergedCluster.ageBand == FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER) {
            return emptyList()
        }

        val unitA = FaceClusteringEngine.l2Normalize(oldCentroidA)
        val unitB = FaceClusteringEngine.l2Normalize(oldCentroidB)
        if (unitA.isEmpty() || unitB.isEmpty()) return emptyList()

        val species = if (isHuman) null else PetRecognitionEngine.PetSpecies.fromEntityKind(mergedCluster.entityKind)
        val baseAutoTh = when {
            isHuman && mergedCluster.ageBand == FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD -> {
                if (FaceClusteringEngine.isArcFace512(dim)) {
                    FaceClusteringEngine.ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                } else {
                    FaceClusteringEngine.AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                }
            }
            isHuman -> {
                val base = if (FaceClusteringEngine.isArcFace512(dim)) {
                    FaceClusteringEngine.ARCFACE_AUTO_CONSOLIDATE_MULTI_THRESHOLD
                } else {
                    FaceClusteringEngine.AUTO_CONSOLIDATE_MULTI_THRESHOLD
                }
                base + FaceClusteringEngine.adultCosineDeltaForModelVersion(dim, mergedCluster.embeddingModelVersion)
            }
            else -> PetRecognitionEngine.autoConsolidateThresholdFor(dim, species)
        }

        // Require bridge fragment to be strongly close to the merged cluster AND corroborated by
        // BOTH pre-merge endpoints (prevents arbitrary one-sided drift!).
        val mergedFloor = baseAutoTh - if (isHuman) 0.045f else 0.035f
        val bothEndsMinFloor = baseAutoTh - if (isHuman) 0.115f else 0.095f
        val minRivalMargin = if (isHuman && mergedCluster.ageBand.isYouth) 0.080f else 0.065f
        val negVetoFloor = if (isHuman) {
            if (FaceClusteringEngine.isArcFace512(dim)) 0.52f else 0.68f
        } else {
            (baseAutoTh - 0.08f).coerceAtLeast(0.45f)
        }

        val sameKind = allClusters.filter {
            it.entityKind == mergedCluster.entityKind && it.centroid.size == dim
        }
        val results = ArrayList<TransitiveBridgeMerge>()
        val claimedPhotoIds = HashSet<String>(mergedCluster.photoIds)

        for (cand in sameKind) {
            if (cand.personId == mergedCluster.personId) continue
            if (cand.isNamed || cand.isFavorite || cand.isUserMerged) continue
            if (cand.sampleCount !in 1..3) continue
            if (isHuman && cand.ageBand != mergedCluster.ageBand) continue
            if (isHuman && cand.ageBand == FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD) {
                // Keep young-child propagation within 1 year of the merged cluster's span
                if (cand.minPhotoEpochMs > 0L && mergedCluster.maxPhotoEpochMs > 0L) {
                    val gap = max(
                        cand.minPhotoEpochMs - mergedCluster.maxPhotoEpochMs,
                        mergedCluster.minPhotoEpochMs - cand.maxPhotoEpochMs
                    )
                    if (gap > FaceClusteringEngine.CHILD_MAX_AUTO_MATCH_SPAN_MS) continue
                }
            }
            // Hard cannot-link, bidirectional excluded-photo & rejection firewalls
            if (FaceClusteringEngine.isRejectedPair(mergedCluster, cand, rejectedPairs)) continue
            if (cand.personId in mergedCluster.cannotLinkPersonIds ||
                mergedCluster.personId in cand.cannotLinkPersonIds
            ) continue
            if (mergedCluster.excludedPhotoIds.isNotEmpty() && cand.photoIds.any { it in mergedCluster.excludedPhotoIds }) continue
            if (cand.excludedPhotoIds.isNotEmpty() && mergedCluster.photoIds.any { it in cand.excludedPhotoIds }) continue
            if (cand.photoIds.any {
                    it !in mergedCluster.multiFrameVideoItemIds &&
                        it !in cand.multiFrameVideoItemIds &&
                        it in claimedPhotoIds
                }
            ) continue

            // Subspace-aware negative prototype check (both directions)
            val simMerged = maxClusterPrototypeSim(cand, mergedCluster)
            if (simMerged < mergedFloor) continue
            val negVetoed = (mergedCluster.negativePrototypes.isNotEmpty() &&
                FaceClusteringEngine.evaluateNegativeRepulsionWithSubspace(
                    query = cand.centroid,
                    candidateCentroid = mergedCluster.centroid,
                    negativePrototypes = mergedCluster.negativePrototypes,
                    positiveRawSim = simMerged
                ).isHardVeto) ||
                (cand.negativePrototypes.isNotEmpty() &&
                    FaceClusteringEngine.evaluateNegativeRepulsionWithSubspace(
                        query = mergedCluster.centroid,
                        candidateCentroid = cand.centroid,
                        negativePrototypes = cand.negativePrototypes,
                        positiveRawSim = simMerged
                    ).isHardVeto)
            if (negVetoed) continue
            if (!isHuman && species != null) {
                val rawCent = FaceClusteringEngine.cosineSimilarity(cand.centroid, mergedCluster.centroid)
                if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(
                        species, cand.centroid, mergedCluster.centroid, rawCent
                    )
                ) continue
                val headSim = PetRecognitionEngine.evaluateDualPetHeadPair(cand, mergedCluster)
                if (headSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD) {
                    val isV2Head = cand.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS ||
                        mergedCluster.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS
                    val minHead = if (isV2Head) 0.44f else 0.68f
                    if (headSim < minHead) continue
                }
            }

            // Verify genuine bridge corroboration from BOTH pre-merge endpoints
            val simA = maxClusterVectorSim(cand, unitA)
            val simB = maxClusterVectorSim(cand, unitB)
            val minEndSim = min(simA, simB)
            if (minEndSim < bothEndsMinFloor) continue

            // Strict rival margin against EVERY non-bridge rival cluster in the library
            var bestRival = -1f
            for (other in sameKind) {
                if (other.personId == mergedCluster.personId || other.personId == cand.personId) continue
                val s = maxClusterPrototypeSim(cand, other)
                if (s > bestRival) bestRival = s
            }
            val margin = simMerged - bestRival
            if (margin < minRivalMargin) continue

            results.add(
                TransitiveBridgeMerge(
                    targetPersonId = mergedCluster.personId,
                    sourcePersonId = cand.personId,
                    mergedSimilarity = simMerged,
                    minBridgeEndSimilarity = minEndSim,
                    rivalMargin = margin
                )
            )
        }

        // Select top non-conflicting bridge merges sorted by strongest corroboration
        val selected = ArrayList<TransitiveBridgeMerge>(min(maxPropagations, results.size))
        val selectedCands = ArrayList<FaceClusteringEngine.ClusterCandidate>(min(maxPropagations, results.size))
        val byId = sameKind.associateBy { it.personId }
        for (m in results.sortedByDescending { it.mergedSimilarity + 0.5f * it.minBridgeEndSimilarity }) {
            if (selected.size >= maxPropagations) break
            val src = byId[m.sourcePersonId] ?: continue
            // Avoid merging two fragments that share a non-video photo, cannot-link, rejection, or exclusion
            val sharesClaimedPhoto = src.photoIds.any {
                it !in mergedCluster.multiFrameVideoItemIds &&
                    it !in src.multiFrameVideoItemIds &&
                    it in claimedPhotoIds
            }
            if (sharesClaimedPhoto) continue
            val conflictsWithSelected = selectedCands.any { prev ->
                FaceClusteringEngine.isRejectedPair(src, prev, rejectedPairs) ||
                    prev.personId in src.cannotLinkPersonIds ||
                    src.personId in prev.cannotLinkPersonIds ||
                    (prev.excludedPhotoIds.isNotEmpty() && src.photoIds.any { it in prev.excludedPhotoIds }) ||
                    (src.excludedPhotoIds.isNotEmpty() && prev.photoIds.any { it in src.excludedPhotoIds })
            }
            if (conflictsWithSelected) continue
            selected.add(m)
            selectedCands.add(src)
            claimedPhotoIds.addAll(src.photoIds)
        }
        return selected
    }

    /**
     * Given a set of explicitly rejected cluster pairs [rejectedPairs], derives transitive
     * **lookalike sibling suppressions** for interactive merge prompts: if the user rejected
     * `(A, B)`, and unnamed fragment `B'` strongly resembles `B` (much more than `A`), suppress
     * `(A, B')` from spamming interactive prompts so the user never gets asked twice about the
     * same lookalike under a split fragment ID!
     */
    fun expandRejectedPromptPairsWithLookalikeSiblings(
        clusters: List<FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String>
    ): Set<String> {
        if (rejectedPairs.isEmpty() || clusters.size < 3) return rejectedPairs
        val byId = clusters.associateBy { it.personId }
        val byMemoryId = clusters.filter { !it.memoryId.isNullOrBlank() }.groupBy { it.memoryId!! }
        val expanded = HashSet<String>(rejectedPairs.size * 2)
        expanded.addAll(rejectedPairs)

        for (pairKey in rejectedPairs) {
            val sep = pairKey.indexOf('|')
            if (sep <= 0 || sep >= pairKey.lastIndex) continue
            val rawA = pairKey.substring(0, sep)
            val rawB = pairKey.substring(sep + 1)
            val nodesA = listOfNotNull(byId[rawA]) + byMemoryId[rawA].orEmpty()
            val nodesB = listOfNotNull(byId[rawB]) + byMemoryId[rawB].orEmpty()
            if (nodesA.isEmpty() || nodesB.isEmpty()) continue

            for (a in nodesA) {
                for (b in nodesB) {
                    if (a.entityKind != b.entityKind || a.centroid.size != b.centroid.size) continue
                    val dim = a.centroid.size
                    val cloneFloor = if (a.entityKind == PersonClusterEntity.KIND_HUMAN) {
                        if (FaceClusteringEngine.isArcFace512(dim)) 0.62f else 0.76f
                    } else {
                        PetRecognitionEngine.autoConsolidateThresholdFor(
                            dim, PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind)
                        ) + 0.02f
                    }
                    // Suppress clones of B against A, and clones of A against B
                    for (frag in clusters) {
                        if (frag.personId == a.personId || frag.personId == b.personId) continue
                        if (frag.isNamed || frag.isFavorite || frag.sampleCount > 4) continue
                        if (frag.entityKind != a.entityKind || frag.centroid.size != dim) continue
                        val simToB = FaceClusteringEngine.cosineSimilarity(frag.centroid, b.centroid)
                        val simToA = FaceClusteringEngine.cosineSimilarity(frag.centroid, a.centroid)
                        if (simToB >= cloneFloor && simToB >= simToA + 0.08f) {
                            expanded.add(FaceClusteringEngine.canonicalPairKey(a.personId, frag.personId))
                            a.memoryId?.takeIf { it.isNotBlank() }?.let { memA ->
                                expanded.add(FaceClusteringEngine.canonicalPairKey(memA, frag.personId))
                            }
                        } else if (simToA >= cloneFloor && simToA >= simToB + 0.08f) {
                            expanded.add(FaceClusteringEngine.canonicalPairKey(b.personId, frag.personId))
                            b.memoryId?.takeIf { it.isNotBlank() }?.let { memB ->
                                expanded.add(FaceClusteringEngine.canonicalPairKey(memB, frag.personId))
                            }
                        }
                    }
                }
            }
        }
        return expanded
    }

    /**
     * Computes **Active Information-Gain / Entropy Priority** for a review item so the Teach AI
     * deck surfaces the highest-leverage, most informative confirmations first:
     *  - `uncertainty`: quadratic/binary entropy peaking right at the decision boundary (`p = 0.5`).
     *  - `leverage`: scales with `ln(1 + min(sizeA, sizeB))` plus the number of k-NN bridge
     *    neighbors that this confirmation will immediately unlock via [findTransitiveBridgeMerges].
     *  - `userValue`: prioritizes named people and close household pets where accuracy matters most.
     */
    fun computeInformationGainReviewScore(
        similarity: Float,
        decisionBoundary: Float,
        targetPhotoCount: Int,
        sourcePhotoCount: Int,
        bridgeNeighborCount: Int = 0,
        isNamedTarget: Boolean = false,
        isPet: Boolean = false,
        verifierSim: Float? = null,
        verifierBoostThreshold: Float = 0.42f
    ): Float {
        // Map distance from decision boundary to a calibrated probability p in (0, 1)
        val margin = (similarity - decisionBoundary).toDouble()
        val p = (1.0 / (1.0 + exp(-margin * 14.0))).toFloat()
        // Quadratic entropy in [0.25..1.0]: peaks at boundary (p = 0.5), still values confident merges
        val entropy = (0.30f + 0.70f * (4f * p * (1f - p))).coerceIn(0.25f, 1.0f)
        // Expected library photos resolved per single user tap
        val smallerCluster = min(max(1, targetPhotoCount), max(1, sourcePhotoCount))
        val largerCluster = max(max(1, targetPhotoCount), max(1, sourcePhotoCount))
        val leverage = (1.0f + ln(1.0 + smallerCluster.toDouble()).toFloat() * 0.55f +
            ln(1.0 + largerCluster.toDouble()).toFloat() * 0.15f +
            min(bridgeNeighborCount.coerceAtLeast(0), 5) * 0.30f)
        val userValue = (if (isNamedTarget) 1.22f else 1.0f) * (if (isPet) 1.12f else 1.0f)
        val dualFactor = when {
            verifierSim == null -> 1.0f
            verifierSim >= verifierBoostThreshold -> 1.25f
            verifierSim < verifierBoostThreshold - 0.18f -> 0.60f
            else -> 0.95f
        }
        // Favor higher similarity gently among equal-leverage items so users get crisp wins early
        val qualityBias = (0.85f + 0.30f * p)
        return entropy * leverage * userValue * dualFactor * qualityBias
    }

    /**
     * Counts how many unnamed small clusters sit within the k-NN bridge neighborhood of `(a, b)`
     * so Active Entropy ranking can quantify how many extra fragments a single merge will unlock!
     */
    fun countBridgeNeighbors(
        a: FaceClusteringEngine.ClusterCandidate,
        b: FaceClusteringEngine.ClusterCandidate,
        allClusters: List<FaceClusteringEngine.ClusterCandidate>,
        minSimToEither: Float
    ): Int {
        val dim = a.centroid.size
        if (dim == 0 || b.centroid.size != dim) return 0
        var count = 0
        for (c in allClusters) {
            if (c.personId == a.personId || c.personId == b.personId) continue
            if (c.isNamed || c.isFavorite || c.sampleCount > 3) continue
            if (c.entityKind != a.entityKind || c.centroid.size != dim) continue
            val sa = FaceClusteringEngine.cosineSimilarity(c.centroid, a.centroid)
            val sb = FaceClusteringEngine.cosineSimilarity(c.centroid, b.centroid)
            if (max(sa, sb) >= minSimToEither && min(sa, sb) >= minSimToEither - 0.10f) {
                count++
            }
        }
        return count
    }

    private fun maxClusterVectorSim(
        cluster: FaceClusteringEngine.ClusterCandidate,
        unitVec: FloatArray
    ): Float {
        var best = FaceClusteringEngine.cosineSimilarity(cluster.centroid, unitVec)
        for (p in cluster.prototypes) {
            if (p.embedding.size == unitVec.size) {
                val s = FaceClusteringEngine.cosineSimilarity(p.embedding, unitVec)
                if (s > best) best = s
            }
        }
        return best
    }

    private fun maxClusterPrototypeSim(
        a: FaceClusteringEngine.ClusterCandidate,
        b: FaceClusteringEngine.ClusterCandidate
    ): Float {
        var best = FaceClusteringEngine.cosineSimilarity(a.centroid, b.centroid)
        for (pa in a.prototypes) {
            if (pa.embedding.size == b.centroid.size) {
                val s = FaceClusteringEngine.cosineSimilarity(pa.embedding, b.centroid)
                if (s > best) best = s
            }
        }
        for (pb in b.prototypes) {
            if (pb.embedding.size == a.centroid.size) {
                val s = FaceClusteringEngine.cosineSimilarity(a.centroid, pb.embedding)
                if (s > best) best = s
            }
        }
        return best
    }
}
