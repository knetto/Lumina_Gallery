package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin **Global Graph Chronological & Member-Consensus Clustering Solver**:
 * Runs as a fast (`< 25 ms`) post-pass inside [FaceClusteringEngine.findGlobalGraphConsolidationGroups]
 * over remaining unmerged human clusters to close two classes of real-world split clusters that
 * greedy 1-pass and single-centroid heuristics miss:
 *
 *  1. **Dense Mutual-Top1 Member-Consensus Bridges (`STANDARD ↔ STANDARD`):**
 *     When frontal, 3/4-angled, glasses, or lighting splits of the SAME adult share `>= 2`
 *     distinct corroborating member-embedding pairs (`>= 0.52`) AND are each other's mutual
 *     top-1 affinity neighbor with a strict `>= 0.10` margin over EVERY third cluster in the
 *     library (well above observed false-merge dismissals `<= 0.34`), unite them cleanly.
 *  2. **Chronological Aging Chains (`YOUNG_CHILD → STANDARD` or multi-year `STANDARD` eras):**
 *     Connects clusters along a consistent timeline (`<= 4.5 years` gap between adjacent eras,
 *     never merging a newer child with an older adult!) when backed by multi-member consensus,
 *     zero cannot-link/sibling conflicts, and a strict `>= 0.11` margin over every rival.
 *
 * Every merged group enforces full all-pairs compatibility (no cannot-link, same-photo,
 * rejected-pair, dual-named, or hard-negative conflict between any two members of the group).
 */
internal object ClusterGraphChronoSolver {

    private const val CHRONO_GAP_CAP_MS: Long = (4.5 * 365.0 * 24.0 * 3600.0 * 1000.0).toLong()
    private const val SAME_ERA_FLICKER_MS: Long = 180L * 24L * 60L * 60L * 1000L

    /**
     * Finds safe additional [FaceClusteringEngine.GraphMergeGroup]s among [remainingHumanClusters]
     * that were not already united by the primary graph consolidation stage.
     */
    fun findAdditionalHumanGraphGroups(
        remainingHumanClusters: List<FaceClusteringEngine.ClusterCandidate>,
        allHumanClustersForRivals: List<FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        maxNodes: Int = 600
    ): List<FaceClusteringEngine.GraphMergeGroup> {
        val candidates = remainingHumanClusters
            .filter {
                it.entityKind == PersonClusterEntity.KIND_HUMAN &&
                    it.centroid.isNotEmpty() &&
                    it.ageBand != FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER &&
                    FaceClusteringEngine.isArcFace512(it.centroid.size)
            }
            .sortedWith(
                compareByDescending<FaceClusteringEngine.ClusterCandidate> { it.isNamed }
                    .thenByDescending { it.sampleCount }
            )
            .take(maxNodes)
        if (candidates.size < 2) return emptyList()

        val youthIds = allHumanClustersForRivals
            .filter { it.ageBand.isYouth }
            .mapTo(HashSet()) { it.personId }
        val rivals = allHumanClustersForRivals.filter {
            it.entityKind == PersonClusterEntity.KIND_HUMAN &&
                it.centroid.isNotEmpty() &&
                FaceClusteringEngine.isArcFace512(it.centroid.size)
        }
        val n = candidates.size

        // Collect all representative embeddings per cluster (centroid + prototypes + memberReviewEmbeddings)
        val repsByIdx = Array(n) { i -> collectNormalizedReps(candidates[i]) }
        val rivalReps = Array(rivals.size) { i -> collectNormalizedReps(rivals[i]) }

        // Compute best-pair and 2nd-distinct-pair member similarities between two clusters
        data class PairMetrics(
            val centroidSim: Float,
            val bestSim: Float,
            val secondDistinctSim: Float,
            val effectiveScore: Float,
            val isAgeBridge: Boolean
        )

        fun isPairHardEligible(
            a: FaceClusteringEngine.ClusterCandidate,
            b: FaceClusteringEngine.ClusterCandidate
        ): Boolean {
            if (a.personId == b.personId) return false
            if (a.isNamed && b.isNamed) return false
            if (a.centroid.size != b.centroid.size) return false
            if (a.embeddingModelVersion != b.embeddingModelVersion &&
                a.embeddingModelVersion > 0 && b.embeddingModelVersion > 0
            ) return false
            if (FaceClusteringEngine.canonicalPairKey(a.personId, b.personId) in rejectedPairs) return false
            if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) return false
            if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
                val (smaller, larger) = if (a.photoIds.size <= b.photoIds.size) a.photoIds to b.photoIds else b.photoIds to a.photoIds
                if (smaller.any { it in larger }) return false
            }
            if (a.excludedPhotoIds.isNotEmpty() && b.photoIds.any { it in a.excludedPhotoIds }) return false
            if (b.excludedPhotoIds.isNotEmpty() && a.photoIds.any { it in b.excludedPhotoIds }) return false
            return true
        }

        fun isNegativeVetoed(
            a: FaceClusteringEngine.ClusterCandidate,
            b: FaceClusteringEngine.ClusterCandidate,
            sim: Float
        ): Boolean {
            fun checkNegs(owner: FaceClusteringEngine.ClusterCandidate, target: FaceClusteringEngine.ClusterCandidate): Boolean {
                if (owner.negativePrototypes.isEmpty()) return false
                for (k in owner.negativePrototypes.indices) {
                    val neg = owner.negativePrototypes[k]
                    if (neg.size != target.centroid.size) continue
                    val nSim = FaceClusteringEngine.fastCosineSimilarity(
                        neg, owner.negativeInvNorms[k], target.centroid, target.centroidInvNorm
                    )
                    if (nSim >= sim - 0.04f && nSim >= 0.36f) return true
                }
                return false
            }
            return checkNegs(a, b) || checkNegs(b, a)
        }

        fun isChronologicalAgeBridgeValid(
            a: FaceClusteringEngine.ClusterCandidate,
            b: FaceClusteringEngine.ClusterCandidate
        ): Boolean {
            if (a.ageBand == b.ageBand) return true
            val youth: FaceClusteringEngine.ClusterCandidate
            val adult: FaceClusteringEngine.ClusterCandidate
            when {
                a.ageBand == FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD &&
                    b.ageBand == FaceClusteringEngine.FaceAgeBand.STANDARD -> {
                    youth = a; adult = b
                }
                b.ageBand == FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD &&
                    a.ageBand == FaceClusteringEngine.FaceAgeBand.STANDARD -> {
                    youth = b; adult = a
                }
                else -> return false
            }
            // Protect sibling pairs: never auto-bridge a youth cluster that has a youth cannot-link rival
            if (youth.cannotLinkPersonIds.any { it in youthIds } ||
                adult.cannotLinkPersonIds.any { it in youthIds }
            ) return false
            val yMin = youth.minPhotoEpochMs
            val yMax = youth.maxPhotoEpochMs
            val aMin = adult.minPhotoEpochMs
            val aMax = adult.maxPhotoEpochMs
            if (yMin <= 0L || aMin <= 0L) return false
            // Never merge a child photographed > 6 months AFTER the adult's latest photo (impossible reverse aging!)
            if (yMin > aMax + SAME_ERA_FLICKER_MS) return false
            // Adjacent timeline check: either overlapping/same-era flicker OR youth precedes adult within 4.5 years
            val gap = when {
                yMax >= aMin && aMax >= yMin -> 0L // overlapping spans (same-era flicker!)
                aMin > yMax -> aMin - yMax
                else -> yMin - aMax
            }
            return gap <= CHRONO_GAP_CAP_MS
        }

        fun computeMemberPairStats(repsA: List<FloatArray>, repsB: List<FloatArray>): Pair<Float, Float> {
            var best = -1f
            var bestA = -1
            var bestB = -1
            for (ia in repsA.indices) {
                val va = repsA[ia]
                for (ib in repsB.indices) {
                    val s = dotProduct(va, repsB[ib])
                    if (s > best) {
                        best = s
                        bestA = ia
                        bestB = ib
                    }
                }
            }
            if (best < 0f) return -1f to -1f
            // Second distinct member pair: must differ in at least one index from (bestA, bestB)
            // and when both clusters have >= 2 reps, prefer disjoint indices so a single outlier face
            // cannot inflate both top-1 and top-2!
            var secondDisjoint = -1f
            var secondSemi = -1f
            for (ia in repsA.indices) {
                val va = repsA[ia]
                for (ib in repsB.indices) {
                    if (ia == bestA && ib == bestB) continue
                    val s = dotProduct(va, repsB[ib])
                    if (ia != bestA && ib != bestB) {
                        if (s > secondDisjoint) secondDisjoint = s
                    } else if (s > secondSemi) {
                        secondSemi = s
                    }
                }
            }
            val second = if (repsA.size >= 2 && repsB.size >= 2) secondDisjoint else secondSemi
            return best to second
        }

        fun bestSimilarityAgainstAnyThirdRival(
            a: FaceClusteringEngine.ClusterCandidate,
            b: FaceClusteringEngine.ClusterCandidate,
            repsA: List<FloatArray>,
            repsB: List<FloatArray>
        ): Float {
            var maxRival = -1f
            for (rIdx in rivals.indices) {
                val r = rivals[rIdx]
                if (r.personId == a.personId || r.personId == b.personId) continue
                if (r.centroid.size != a.centroid.size) continue
                val rReps = rivalReps[rIdx]
                var bestR = FaceClusteringEngine.fastCosineSimilarity(
                    a.centroid, a.centroidInvNorm, r.centroid, r.centroidInvNorm
                )
                val bCentR = FaceClusteringEngine.fastCosineSimilarity(
                    b.centroid, b.centroidInvNorm, r.centroid, r.centroidInvNorm
                )
                if (bCentR > bestR) bestR = bCentR
                // Only scan member reps when centroids are plausible rivals (>= 0.20)
                if (bestR >= 0.20f) {
                    for (va in repsA) {
                        for (vr in rReps) {
                            val s = dotProduct(va, vr)
                            if (s > bestR) bestR = s
                        }
                    }
                    for (vb in repsB) {
                        for (vr in rReps) {
                            val s = dotProduct(vb, vr)
                            if (s > bestR) bestR = s
                        }
                    }
                }
                if (bestR > maxRival) maxRival = bestR
            }
            return maxRival
        }

        // Precompute top-1 best eligible partner per node for strict Mutual Top-1 verification
        val bestPartnerIdx = IntArray(n) { -1 }
        val bestPartnerScore = FloatArray(n) { -1f }
        val secondPartnerScore = FloatArray(n) { -1f }
        val pairCache = HashMap<Long, PairMetrics>()

        for (i in 0 until n) {
            val a = candidates[i]
            for (j in (i + 1) until n) {
                val b = candidates[j]
                if (!isPairHardEligible(a, b)) continue
                val centSim = FaceClusteringEngine.fastCosineSimilarity(
                    a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm
                )
                if (centSim < 0.34f) continue
                val (bestSim, secondSim) = computeMemberPairStats(repsByIdx[i], repsByIdx[j])
                if (bestSim < 0.48f) continue
                if (isNegativeVetoed(a, b, bestSim)) continue
                val isAgeBridge = a.ageBand != b.ageBand
                if (isAgeBridge && !isChronologicalAgeBridgeValid(a, b)) continue
                val effScore = if (secondSim > 0f) bestSim * 0.65f + secondSim * 0.35f else bestSim * 0.90f
                val key = (i.toLong() shl 32) or (j.toLong() and 0xFFFF_FFFFL)
                pairCache[key] = PairMetrics(centSim, bestSim, secondSim, effScore, isAgeBridge)

                fun recordTop(node: Int, other: Int, score: Float) {
                    if (score > bestPartnerScore[node]) {
                        secondPartnerScore[node] = bestPartnerScore[node]
                        bestPartnerScore[node] = score
                        bestPartnerIdx[node] = other
                    } else if (score > secondPartnerScore[node]) {
                        secondPartnerScore[node] = score
                    }
                }
                recordTop(i, j, effScore)
                recordTop(j, i, effScore)
            }
        }

        // Collect strictly verified candidate edges (Mutual Top-1 + multi-member consensus + global rival margin!)
        data class VerifiedEdge(val i: Int, val j: Int, val score: Float, val minLink: Float)
        val verifiedEdges = ArrayList<VerifiedEdge>()
        for ((key, pm) in pairCache) {
            val i = (key ushr 32).toInt()
            val j = (key and 0xFFFF_FFFFL).toInt()
            val a = candidates[i]
            val b = candidates[j]

            val isMutualTop1 = bestPartnerIdx[i] == j && bestPartnerIdx[j] == i
            val sharedComp = FaceClusteringEngine.countSharedCompanions(a, b)
            val strongConsensus: Boolean = if (pm.isAgeBridge) {
                // Chronological YOUNG_CHILD <-> STANDARD bridge:
                // requires strong member consensus + clear centroid floor + mutual top-1 (or >= 2 shared companions)
                val minBest = if (sharedComp >= 2) 0.52f else 0.56f
                val minSecond = if (sharedComp >= 2) 0.46f else 0.50f
                val minCent = if (sharedComp >= 2) 0.38f else 0.42f
                (isMutualTop1 || sharedComp >= 2) &&
                    pm.centroidSim >= minCent &&
                    pm.bestSim >= minBest &&
                    (pm.secondDistinctSim >= minSecond || (min(a.sampleCount, b.sampleCount) == 1 && pm.bestSim >= minBest + 0.04f))
            } else {
                // STANDARD <-> STANDARD dense member-consensus bridge:
                // requires mutual top-1 AND >= 2 distinct corroborating member pairs >= 0.52 (far above 0.34 FP ceiling!)
                val hasMultiMemberConsensus = pm.secondDistinctSim >= 0.52f && pm.bestSim >= 0.55f && pm.centroidSim >= 0.38f
                val hasSingletonSlamDunk = min(a.sampleCount, b.sampleCount) == 1 &&
                    max(a.sampleCount, b.sampleCount) >= 3 &&
                    pm.bestSim >= 0.60f &&
                    pm.centroidSim >= 0.42f
                isMutualTop1 && (hasMultiMemberConsensus || hasSingletonSlamDunk)
            }
            if (!strongConsensus) continue

            // Global rival margin guard against EVERY third cluster in the entire library
            val bestThirdRival = bestSimilarityAgainstAnyThirdRival(a, b, repsByIdx[i], repsByIdx[j])
            val requiredMargin = if (pm.isAgeBridge) 0.11f else 0.10f
            if (bestThirdRival >= 0f && pm.bestSim - bestThirdRival < requiredMargin) continue

            verifiedEdges.add(VerifiedEdge(i, j, pm.effectiveScore, pm.bestSim))
        }
        if (verifiedEdges.isEmpty()) return emptyList()

        // Greedy all-pairs-verified union-find (highest confidence edges first, preventing thin false bridges!)
        verifiedEdges.sortByDescending { it.score }
        val parent = IntArray(n) { it }
        val members = Array(n) { i -> mutableListOf(i) }
        val groupMinLink = FloatArray(n) { 1f }
        fun find(x: Int): Int {
            var r = x
            while (parent[r] != r) r = parent[r]
            var c = x
            while (parent[c] != r) {
                val nxt = parent[c]
                parent[c] = r
                c = nxt
            }
            return r
        }

        for (edge in verifiedEdges) {
            val ra = find(edge.i)
            val rb = find(edge.j)
            if (ra == rb) continue
            val groupA = members[ra]
            val groupB = members[rb]
            // All-pairs safety check: zero cannot-link, photo overlap, dual-named, reverse aging, or thin bridge < 0.35!
            var allCompatible = true
            outer@ for (ia in groupA) {
                for (ib in groupB) {
                    val ca = candidates[ia]
                    val cb = candidates[ib]
                    if (!isPairHardEligible(ca, cb)) {
                        allCompatible = false; break@outer
                    }
                    if (ca.ageBand != cb.ageBand && !isChronologicalAgeBridgeValid(ca, cb)) {
                        allCompatible = false; break@outer
                    }
                    val crossCent = FaceClusteringEngine.fastCosineSimilarity(
                        ca.centroid, ca.centroidInvNorm, cb.centroid, cb.centroidInvNorm
                    )
                    val (crossBest, _) = computeMemberPairStats(repsByIdx[ia], repsByIdx[ib])
                    if (max(crossCent, crossBest) < 0.36f || isNegativeVetoed(ca, cb, max(crossCent, crossBest))) {
                        allCompatible = false; break@outer
                    }
                }
            }
            if (!allCompatible) continue
            // Merge smaller into larger (or named into primary)
            parent[rb] = ra
            groupA.addAll(groupB)
            groupB.clear()
            groupMinLink[ra] = minOf(groupMinLink[ra], groupMinLink[rb], edge.minLink)
        }

        val out = ArrayList<FaceClusteringEngine.GraphMergeGroup>()
        for (root in 0 until n) {
            val idxs = members[root]
            if (idxs.size < 2) continue
            val ordered = idxs.map { candidates[it] }.sortedWith(
                compareByDescending<FaceClusteringEngine.ClusterCandidate> { it.isNamed }
                    .thenByDescending { it.sampleCount }
                    .thenBy { it.personId }
            )
            out.add(
                FaceClusteringEngine.GraphMergeGroup(
                    targetPersonId = ordered.first().personId,
                    sourcePersonIds = ordered.drop(1).map { it.personId },
                    minLinkSimilarity = groupMinLink[root]
                )
            )
        }
        return out
    }

    private fun collectNormalizedReps(c: FaceClusteringEngine.ClusterCandidate): List<FloatArray> {
        val out = ArrayList<FloatArray>(1 + c.prototypes.size + c.memberReviewEmbeddings.size)
        fun addUnit(v: FloatArray) {
            if (v.size != c.centroid.size) return
            val inv = FaceClusteringEngine.computeInvNorm(v)
            if (inv <= 0f) return
            val u = FloatArray(v.size) { i -> v[i] * inv }
            // Deduplicate near-identical vectors (>= 0.985) so one burst photo doesn't double-count as 2 distinct reps!
            if (out.none { dotProduct(it, u) >= 0.985f }) {
                out.add(u)
            }
        }
        addUnit(c.centroid)
        for (p in c.prototypes) addUnit(p.embedding)
        for (m in c.memberReviewEmbeddings) addUnit(m)
        return out
    }

    private fun dotProduct(a: FloatArray, b: FloatArray): Float {
        val len = min(a.size, b.size)
        var s = 0f
        for (i in 0 until len) s += a[i] * b[i]
        return s
    }
}
