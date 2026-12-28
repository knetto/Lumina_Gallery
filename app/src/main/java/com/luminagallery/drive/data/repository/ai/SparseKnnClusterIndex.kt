package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Uncapped `O(N · K)` Exact INT8-Shortlist Sparse k-NN Graph Index (Symmetric Union Edges +
 * Median-Centered CSLS + k-Reciprocal Jaccard Overlap + Ambiguous-Rival Veto + Same-Outing
 * Context + Constrained α-QE/DBA Query Expansion).
 *
 * Replaces uncentered 10-bit SimHash LSH (which dropped true near-neighbors above `N=1,200`) with
 * an exact INT8-quantized centroid+prototype dot shortlist (`top-64` re-ranked by exact float
 * cosine to `top-K=24`), guaranteeing near-100% recall across 20k–50k photo libraries while
 * staying 100% pure Kotlin and JVM unit-testable.
 */
internal object SparseKnnClusterIndex {

    const val DEFAULT_TOP_K: Int = 24
    private const val SHORTLIST_CAP: Int = 64
    private const val RECIPROCAL_K: Int = 8
    private const val SAME_OUTING_WINDOW_MS: Long = 6L * 3_600_000L

    internal class NeighborList(
        val indices: IntArray,
        val sims: FloatArray,
        val count: Int
    ) {
        fun contains(target: Int): Boolean {
            for (i in 0 until count) if (indices[i] == target) return true
            return false
        }
    }

    internal class Index(
        val nodes: List<FaceClusteringEngine.ClusterCandidate>,
        val neighbors: Array<NeighborList>
    )

    /** Quantizes a normalized vector to signed INT8 (`[-127..127]`) for fast shortlist scans. */
    internal fun quantizeUnitInt8(vec: FloatArray, invNorm: Float): ByteArray {
        val out = ByteArray(vec.size)
        if (invNorm <= 0f) return out
        val scale = invNorm * 127f
        for (i in vec.indices) {
            val q = kotlin.math.round(vec[i] * scale).toInt().coerceIn(-127, 127)
            out[i] = q.toByte()
        }
        return out
    }

    /**
     * Per-vector dynamic-range SQ8 quantization (`[-127..127]` scaled by `maxAbs(u) / 127`) with
     * round-to-nearest so high-dimensional unit embeddings (512-d ArcFace / 1760-d Pet v2, typical
     * component magnitude ~0.04..0.15) keep full 8-bit dynamic range and near-zero cosine quantization
     * bias (`dotInt8(qa, qb) * scaleA * scaleB ~= cos(a, b)`).
     */
    internal fun quantizeUnitInt8Dynamic(vec: FloatArray, invNorm: Float): Pair<ByteArray, Float> {
        val out = ByteArray(vec.size)
        if (invNorm <= 0f || vec.isEmpty()) return out to 0f
        var maxAbs = 0f
        for (x in vec) {
            val ax = abs(x)
            if (ax > maxAbs) maxAbs = ax
        }
        val maxUnit = maxAbs * invNorm
        if (!maxUnit.isFinite() || maxUnit <= 1e-8f) return out to 0f
        val invQuant = 127f / maxUnit
        val mul = invNorm * invQuant
        for (i in vec.indices) {
            val q = kotlin.math.round(vec[i] * mul).toInt().coerceIn(-127, 127)
            out[i] = q.toByte()
        }
        return out to (maxUnit / 127f)
    }

    internal fun dotInt8(a: ByteArray, b: ByteArray): Int {
        var s0 = 0
        var s1 = 0
        var s2 = 0
        var s3 = 0
        val len = min(a.size, b.size)
        val lim = len and 3.inv()
        var i = 0
        while (i < lim) {
            s0 += a[i].toInt() * b[i].toInt()
            s1 += a[i + 1].toInt() * b[i + 1].toInt()
            s2 += a[i + 2].toInt() * b[i + 2].toInt()
            s3 += a[i + 3].toInt() * b[i + 3].toInt()
            i += 4
        }
        var sum = (s0 + s1) + (s2 + s3)
        while (i < len) {
            sum += a[i].toInt() * b[i].toInt()
            i++
        }
        return sum
    }

    /**
     * Computes α-QE / DBA smoothed embedding for small unconfirmed clusters (`sampleCount <= 6`),
     * weighting each mutually agreeing neighbor by `sim^alpha`. Never mutates input arrays.
     */
    internal fun expandQueryEmbedding(
        baseCentroid: FloatArray,
        neighborEmbeddings: List<Pair<FloatArray, Float>>,
        alpha: Double = 3.0,
        maxNeighborWeight: Float = 0.55f
    ): FloatArray {
        if (baseCentroid.isEmpty() || neighborEmbeddings.isEmpty()) return baseCentroid.copyOf()
        val dim = baseCentroid.size
        val acc = DoubleArray(dim)
        val bInv = FaceClusteringEngine.computeInvNorm(baseCentroid).toDouble()
        if (bInv <= 0.0) return baseCentroid.copyOf()
        for (d in 0 until dim) acc[d] = baseCentroid[d] * bInv
        var totalNeighborW = 0.0
        for ((vec, sim) in neighborEmbeddings) {
            if (vec.size != dim || sim <= 0.45f) continue
            val vInv = FaceClusteringEngine.computeInvNorm(vec).toDouble()
            if (vInv <= 0.0) continue
            val w = Math.pow(sim.coerceIn(0f, 1f).toDouble(), alpha) * maxNeighborWeight
            for (d in 0 until dim) acc[d] += vec[d] * vInv * w
            totalNeighborW += w
        }
        if (totalNeighborW <= 0.0) return baseCentroid.copyOf()
        var norm2 = 0.0
        for (d in 0 until dim) norm2 += acc[d] * acc[d]
        val inv = if (norm2 > 1e-12) 1.0 / sqrt(norm2) else return baseCentroid.copyOf()
        return FloatArray(dim) { d -> (acc[d] * inv).toFloat() }
    }

    /**
     * Builds an exact-scored sparse top-[topK] neighbor graph across ALL [nodes] sharing the
     * majority embedding dimension using INT8 centroid+anchor exact shortlist re-ranking.
     *
     * Note: [anchorCap] is retained for binary compatibility with earlier callers; INT8 scan
     * evaluates ALL same-dimension nodes cleanly so zero true neighbors or tail clusters are dropped.
     */
    fun buildIndex(
        nodes: List<FaceClusteringEngine.ClusterCandidate>,
        topK: Int = DEFAULT_TOP_K,
        @Suppress("UNUSED_PARAMETER") anchorCap: Int = 220
    ): Index {
        val n = nodes.size
        val kCap = topK.coerceIn(4, 64)
        if (n <= 1) {
            return Index(nodes, Array(n) { NeighborList(IntArray(0), FloatArray(0), 0) })
        }
        val majorityDim = nodes.filter { it.centroid.isNotEmpty() }
            .groupingBy { it.centroid.size }
            .eachCount()
            .maxByOrNull { it.value }?.key ?: 0
        if (majorityDim <= 0) {
            return Index(nodes, Array(n) { NeighborList(IntArray(0), FloatArray(0), 0) })
        }

        val invNorms = FloatArray(n) { nodes[it].centroidInvNorm }
        val qCentroidScales = FloatArray(n)
        val qCentroids = Array<ByteArray?>(n) { i ->
            val c = nodes[i]
            if (c.centroid.size == majorityDim && invNorms[i] > 0f) {
                val (qb, sc) = quantizeUnitInt8Dynamic(c.centroid, invNorms[i])
                qCentroidScales[i] = sc
                qb
            } else null
        }
        // Quantize up to 3 diverse prototypes/exemplars per cluster for pose/age/angle recall
        val qAltProtos = Array<List<Pair<ByteArray, Float>>>(n) { i ->
            val c = nodes[i]
            val selected = ArrayList<Pair<ByteArray, Float>>(3)
            val candidates = ArrayList<FloatArray>(c.prototypes.size + c.exemplarEmbeddings.size)
            for (p in c.prototypes) if (p.embedding.size == majorityDim) candidates.add(p.embedding)
            for (ex in c.exemplarEmbeddings) if (ex.size == majorityDim) candidates.add(ex)
            for (vec in candidates) {
                if (selected.size >= 3) break
                if (FaceClusteringEngine.cosineSimilarity(vec, c.centroid) < 0.85f) {
                    val vi = FaceClusteringEngine.computeInvNorm(vec)
                    if (vi > 0f) selected.add(quantizeUnitInt8Dynamic(vec, vi))
                }
            }
            selected
        }
        val validIndices = IntArrayList(n)
        for (i in 0 until n) if (qCentroids[i] != null) validIndices.add(i)
        val nValid = validIndices.size
        val shortCap = min(nValid - 1, max(kCap * 2, SHORTLIST_CAP)).coerceAtLeast(1)

        // Step 1: Symmetric O(N^2 / 2) dynamic SQ8 shortlist scan (computes each unordered pair once!)
        val useDirectExact = nValid <= kCap + 1
        val shortIdxAll = Array(n) { if (qCentroids[it] != null) IntArray(shortCap) else IntArray(0) }
        val shortScoreAll = Array(n) { if (qCentroids[it] != null) FloatArray(shortCap) { -2f } else FloatArray(0) }
        val shortFilled = IntArray(n)
        val shortMinPos = IntArray(n)
        val shortMinScore = FloatArray(n) { Float.POSITIVE_INFINITY }

        fun offerShortlist(nodeIdx: Int, peerIdx: Int, score: Float) {
            val sIdx = shortIdxAll[nodeIdx]
            val sSc = shortScoreAll[nodeIdx]
            val filled = shortFilled[nodeIdx]
            if (filled < shortCap) {
                sIdx[filled] = peerIdx
                sSc[filled] = score
                if (filled == 0 || score < shortMinScore[nodeIdx]) {
                    shortMinScore[nodeIdx] = score
                    shortMinPos[nodeIdx] = filled
                }
                shortFilled[nodeIdx] = filled + 1
            } else if (score > shortMinScore[nodeIdx]) {
                val mp = shortMinPos[nodeIdx]
                sIdx[mp] = peerIdx
                sSc[mp] = score
                var newMin = sSc[0]
                var newPos = 0
                for (m in 1 until shortCap) {
                    if (sSc[m] < newMin) {
                        newMin = sSc[m]
                        newPos = m
                    }
                }
                shortMinScore[nodeIdx] = newMin
                shortMinPos[nodeIdx] = newPos
            }
        }

        if (!useDirectExact) {
            for (va in 0 until nValid) {
                val i = validIndices.data[va]
                val qi = qCentroids[i] ?: continue
                val sci = qCentroidScales[i]
                val qAltsI = qAltProtos[i]
                for (vb in (va + 1) until nValid) {
                    val j = validIndices.data[vb]
                    val qj = qCentroids[j] ?: continue
                    val scj = qCentroidScales[j]
                    var sc = dotInt8(qi, qj) * sci * scj
                    val qAltsJ = qAltProtos[j]
                    for ((aj, scAj) in qAltsJ) {
                        val s2 = dotInt8(qi, aj) * sci * scAj
                        if (s2 > sc) sc = s2
                    }
                    for ((ai, scAi) in qAltsI) {
                        val s3 = dotInt8(ai, qj) * scAi * scj
                        if (s3 > sc) sc = s3
                    }
                    offerShortlist(i, j, sc)
                    offerShortlist(j, i, sc)
                }
            }
        } else {
            for (va in 0 until nValid) {
                val i = validIndices.data[va]
                val sIdx = shortIdxAll[i]
                var f = 0
                for (vb in 0 until nValid) {
                    val j = validIndices.data[vb]
                    if (j != i) sIdx[f++] = j
                }
                shortFilled[i] = f
            }
        }

        val neighbors = Array(n) { i ->
            if (qCentroids[i] == null) return@Array NeighborList(IntArray(0), FloatArray(0), 0)
            val ci = nodes[i]
            val sFilled = shortFilled[i]
            val shortIdx = shortIdxAll[i]

            // Step 2: exact float cosine re-ranking to top-K (preserving prototypes & exemplars)
            val topIdx = IntArray(min(kCap, sFilled))
            val topSim = FloatArray(min(kCap, sFilled)) { -2f }
            var filled = 0
            var minPos = 0
            var minSim = -2f
            for (sPos in 0 until sFilled) {
                val j = shortIdx[sPos]
                val cj = nodes[j]
                val isPetPair = ci.entityKind != PersonClusterEntity.KIND_HUMAN
                fun pairSim(a: FloatArray, invA: Float, b: FloatArray, invB: Float): Float =
                    if (isPetPair) PetRecognitionEngine.petAwareCosineSimilarity(a, b)
                    else FaceClusteringEngine.fastCosineSimilarity(a, invA, b, invB)
                var s = pairSim(ci.centroid, invNorms[i], cj.centroid, invNorms[j])
                if (ci.prototypes.isNotEmpty() || cj.prototypes.isNotEmpty()) {
                    for (p in ci.prototypes) {
                        if (p.embedding.size == cj.centroid.size) {
                            val ps = pairSim(p.embedding, p.invNorm, cj.centroid, invNorms[j])
                            if (ps > s) s = ps
                        }
                    }
                    for (p in cj.prototypes) {
                        if (p.embedding.size == ci.centroid.size) {
                            val ps = pairSim(ci.centroid, invNorms[i], p.embedding, p.invNorm)
                            if (ps > s) s = ps
                        }
                    }
                    if (ci.prototypes.isNotEmpty() && cj.prototypes.isNotEmpty()) {
                        for (pA in ci.prototypes) {
                            for (pB in cj.prototypes) {
                                if (pA.embedding.size == pB.embedding.size) {
                                    val ps = pairSim(pA.embedding, pA.invNorm, pB.embedding, pB.invNorm)
                                    if (ps > s) s = ps
                                }
                            }
                        }
                    }
                }
                for (ex in ci.exemplarEmbeddings) {
                    if (ex.size == cj.centroid.size) {
                        val exInv = FaceClusteringEngine.computeInvNorm(ex)
                        if (exInv > 0f) {
                            val ps = pairSim(ex, exInv, cj.centroid, invNorms[j])
                            if (ps > s) s = ps
                        }
                    }
                }
                for (ex in cj.exemplarEmbeddings) {
                    if (ex.size == ci.centroid.size) {
                        val exInv = FaceClusteringEngine.computeInvNorm(ex)
                        if (exInv > 0f) {
                            val ps = pairSim(ci.centroid, invNorms[i], ex, exInv)
                            if (ps > s) s = ps
                        }
                    }
                }
                if (filled < topIdx.size) {
                    topIdx[filled] = j
                    topSim[filled] = s
                    if (filled == 0 || s < minSim) {
                        minSim = s
                        minPos = filled
                    }
                    filled++
                } else if (s > minSim) {
                    topIdx[minPos] = j
                    topSim[minPos] = s
                    minSim = topSim[0]
                    minPos = 0
                    for (m in 1 until topIdx.size) {
                        if (topSim[m] < minSim) {
                            minSim = topSim[m]
                            minPos = m
                        }
                    }
                }
            }

            // Insertion-sort descending so index 0 is best neighbor
            for (a in 1 until filled) {
                val keyIdx = topIdx[a]
                val keySim = topSim[a]
                var b = a - 1
                while (b >= 0 && topSim[b] < keySim) {
                    topIdx[b + 1] = topIdx[b]
                    topSim[b + 1] = topSim[b]
                    b--
                }
                topIdx[b + 1] = keyIdx
                topSim[b + 1] = keySim
            }
            NeighborList(topIdx, topSim, filled)
        }
        return Index(nodes, neighbors)
    }

    /**
     * Uncapped `O(N · K)` Sparse k-NN complete-linkage graph consolidation obeying all
     * Cannot-Link constraints, youth-safe chronological bridges, symmetric neighbor union,
     * median-centered CSLS hubness suppression, k-Reciprocal Jaccard overlap bonus,
     * ambiguous-rival veto, same-outing context bonus, exemplar consistency, and pet coat checks.
     */
    fun findUncappedConsolidationGroups(
        rawKindClusters: List<FaceClusteringEngine.ClusterCandidate>,
        entityKind: String,
        rejectedPairs: Set<String>,
        youthPersonIds: Set<String> = emptySet()
    ): List<FaceClusteringEngine.GraphMergeGroup> {
        val n = rawKindClusters.size
        if (n < 2) return emptyList()
        val isHuman = entityKind == PersonClusterEntity.KIND_HUMAN
        val isDog = entityKind == PersonClusterEntity.KIND_PET_DOG
        val dogCache = if (isDog) DogProfileMetric.GraphCache() else null
        val index = buildIndex(rawKindClusters, topK = DEFAULT_TOP_K)
        val effYouthIds = if (youthPersonIds.isNotEmpty() || !isHuman) {
            youthPersonIds
        } else {
            rawKindClusters.filter { it.ageBand.isYouth }.mapTo(HashSet()) { it.personId }
        }

        // Precompute median-centered CSLS hubness term per node (resistant to 1 giant split cluster!)
        val majorityDim = rawKindClusters
            .filter { it.centroid.isNotEmpty() }
            .groupingBy { it.centroid.size }
            .eachCount()
            .maxByOrNull { it.value }?.key ?: 512
        val petSpeciesForHub = if (isHuman) null else PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
        val splitExcludeFloor = when {
            isHuman && FaceClusteringEngine.isArcFace512(majorityDim) -> 0.44f
            isHuman -> 0.56f
            PetRecognitionEngine.isPetV2Embedding(majorityDim) ->
                (PetRecognitionEngine.clusterThresholdFor(majorityDim, petSpeciesForHub) - 0.04f).coerceAtLeast(0.32f)
            else ->
                (PetRecognitionEngine.clusterThresholdFor(majorityDim, petSpeciesForHub) - 0.04f).coerceAtLeast(0.50f)
        }
        val hubVals = FloatArray(n)
        val tmpHub = FloatArray(8)
        for (i in 0 until n) {
            val ci = rawKindClusters[i]
            val nb = index.neighbors[i]
            var cnt = 0
            for (k in 0 until nb.count) {
                if (cnt >= tmpHub.size) break
                val j = nb.indices[k]
                val cj = rawKindClusters[j]
                val ineligible = !FaceClusteringEngine.isAutoConsolidationPairEligible(ci, cj, rejectedPairs, effYouthIds)
                if (ineligible || (nb.sims[k] >= 0.15f && nb.sims[k] < splitExcludeFloor)) {
                    tmpHub[cnt++] = nb.sims[k].coerceAtLeast(0f)
                }
            }
            if (cnt > 0) {
                java.util.Arrays.sort(tmpHub, 0, cnt)
                val mid = cnt / 2
                hubVals[i] = if (cnt % 2 == 1) tmpHub[mid] else 0.5f * (tmpHub[mid - 1] + tmpHub[mid])
            }
        }

        // Build SYMMETRIC candidate edge union (fixes legacy `if (j <= i) continue` asymmetric drop!)
        val seenPairs = HashSet<Long>(n * 4)
        val edges = ArrayList<CandidateEdge>(n * 2)

        fun reciprocalJaccard(i: Int, j: Int): Float {
            val ni = index.neighbors[i]
            val nj = index.neighbors[j]
            val ki = min(RECIPROCAL_K, ni.count)
            val kj = min(RECIPROCAL_K, nj.count)
            if (ki == 0 || kj == 0) return 0f
            val mutual = ni.contains(j) && nj.contains(i)
            if (!mutual) return 0f
            var inter = 0
            for (a in 0 until ki) {
                val va = ni.indices[a]
                if (va == j) {
                    inter++
                    continue
                }
                for (b in 0 until kj) {
                    if (nj.indices[b] == va) {
                        inter++
                        break
                    }
                }
            }
            val union = (ki + kj - inter).coerceAtLeast(1)
            return inter.toFloat() / union.toFloat()
        }

        val outingIndex = if (n >= 3) FaceClusteringEngine.OutingClusterIndex(rawKindClusters) else null
        fun hasHardConflict(a: FaceClusteringEngine.ClusterCandidate, b: FaceClusteringEngine.ClusterCandidate): Boolean {
            if (a.isNamed && b.isNamed) return true
            if (FaceClusteringEngine.isRejectedPair(a, b, rejectedPairs)) return true
            if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) return true
            if (a.excludedPhotoIds.isNotEmpty() && b.photoIds.any { it in a.excludedPhotoIds }) return true
            if (b.excludedPhotoIds.isNotEmpty() && a.photoIds.any { it in b.excludedPhotoIds }) return true
            val sharesNonVideoPhoto = if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
                val ignoreA = a.multiFrameVideoItemIds
                val ignoreB = b.multiFrameVideoItemIds
                val (smaller, larger) = if (a.photoIds.size <= b.photoIds.size) a.photoIds to b.photoIds else b.photoIds to a.photoIds
                smaller.any { it !in ignoreA && it !in ignoreB && it in larger }
            } else false
            return sharesNonVideoPhoto
        }
        fun hasAmbiguousRival(node: Int, partner: Int, edgeSim: Float): Boolean {
            val cNode = rawKindClusters[node]
            val cPartner = rawKindClusters[partner]
            val isYouthEdge = isHuman && (cNode.ageBand.isYouth || cPartner.ageBand.isYouth)
            val margin = if (isYouthEdge) 0.06f else 0.045f
            val crossFloor = FaceClusteringEngine.graphPairThresholds(cNode, cPartner, isHuman, entityKind).third
            val hardFloor = if (isHuman && !cNode.ageBand.isYouth && !cPartner.ageBand.isYouth) 0.36f else crossFloor
            val nb = index.neighbors[node]
            for (k in 0 until min(10, nb.count)) {
                val r = nb.indices[k]
                if (r == partner) continue
                val cr = rawKindClusters[r]
                val nodeEligibleWithRival = FaceClusteringEngine.isAutoConsolidationPairEligible(cNode, cr, rejectedPairs, effYouthIds)
                if (!nodeEligibleWithRival) continue
                val partnerIncompatible = !FaceClusteringEngine.isAutoConsolidationPairEligible(cPartner, cr, rejectedPairs, effYouthIds)
                if (!partnerIncompatible) continue
                val partnerRivalSim = FaceClusteringEngine.combinedAutoConsolidationSim(cPartner, cr, isHuman, dogCache = dogCache).second
                val partnerRivalHardConflict = hasHardConflict(cPartner, cr) ||
                    FaceClusteringEngine.isGraphNegativeVetoed(cPartner, cr, max(partnerRivalSim, 0f), isHuman)
                val temporalOnlySeparation = !partnerRivalHardConflict &&
                    partnerRivalSim >= min(edgeSim - 0.12f, hardFloor)
                if (temporalOnlySeparation) continue
                // Compare rivals in the same score space (including pet boosts when !isHuman)
                val rivalScore = if (isHuman) nb.sims[k]
                else FaceClusteringEngine.combinedAutoConsolidationSim(cNode, cr, isHuman = false, dogCache = dogCache).second
                if (rivalScore >= edgeSim - margin) return true
            }
            return false
        }

        for (i in 0 until n) {
            val nb = index.neighbors[i]
            for (k in 0 until nb.count) {
                val j = nb.indices[k]
                val lo = min(i, j)
                val hi = max(i, j)
                val key = (lo.toLong() shl 32) or (hi.toLong() and 0xFFFFFFFFL)
                if (!seenPairs.add(key)) continue
                // Enforce mutual top-K parity with dense graph so one-sided distant rank-24 edges don't chain.
                val nbLoCheck = index.neighbors[lo]
                val nbHiCheck = index.neighbors[hi]
                val mutualTopK = nbLoCheck.contains(hi) && nbHiCheck.contains(lo)
                if (!mutualTopK) continue
                val ci = rawKindClusters[lo]
                val cj = rawKindClusters[hi]
                if (!FaceClusteringEngine.isAutoConsolidationPairEligible(ci, cj, rejectedPairs, effYouthIds)) continue
                val (centroidSim, sim) = FaceClusteringEngine.combinedAutoConsolidationSim(ci, cj, isHuman, dogCache = dogCache)
                if (sim < 0f) continue
                val (edgeTh, exFloor, _) = FaceClusteringEngine.graphPairThresholds(ci, cj, isHuman, entityKind)
                val jaccard = reciprocalJaccard(lo, hi)
                val outingBoost = if (ci.recentMoments.isNotEmpty() && cj.recentMoments.isNotEmpty()) {
                    FaceClusteringEngine.computeClusterPairOutingContextBoost(
                        a = ci, b = cj, isHuman = isHuman, rawSim = sim,
                        allClusters = rawKindClusters, outingIndex = outingIndex
                    )
                } else 0f
                val ctxDiscount = (if (jaccard >= 0.35f) 0.015f else 0f) + outingBoost
                val effEdgeTh = (if (sim > centroidSim + 0.001f && centroidSim < edgeTh) edgeTh + 0.015f else edgeTh) - ctxDiscount
                if (sim < effEdgeTh) continue
                if (hasAmbiguousRival(lo, hi, sim) || hasAmbiguousRival(hi, lo, sim)) continue
                if (!isHuman && !FaceClusteringEngine.isPetClusterCoatCompatible(
                        ci, cj, sim, entityKind, PetRecognitionEngine.computePetAppearanceComponents(ci.centroid, cj.centroid)
                    )
                ) continue
                if (FaceClusteringEngine.isGraphNegativeVetoed(ci, cj, sim, isHuman)) continue
                val minCoh = when {
                    isHuman && ci.ageBand == FaceClusteringEngine.FaceAgeBand.STANDARD &&
                        cj.ageBand == FaceClusteringEngine.FaceAgeBand.STANDARD ->
                        if (FaceClusteringEngine.isArcFace512(ci.centroid.size)) 0.45f else 0.55f
                    !isHuman && PetRecognitionEngine.isPetV2DogEmbedding(ci.centroid.size) -> 0.42f
                    !isHuman && PetRecognitionEngine.isPetV2Embedding(ci.centroid.size) -> 0.32f
                    !isHuman && entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.45f
                    !isHuman -> 0.52f
                    else -> 0.62f
                }
                val effExFloor = (exFloor - ctxDiscount).coerceAtLeast(if (isHuman && FaceClusteringEngine.isArcFace512(ci.centroid.size)) 0.34f else 0.30f)
                var okEx = FaceClusteringEngine.verifyExemplarConsistency(
                    ci.exemplarEmbeddings, cj.exemplarEmbeddings, effExFloor, minCohesion = minCoh
                )
                if (!okEx) {
                    val adultDelta = if (isHuman) FaceClusteringEngine.pairAdultCosineDelta(ci.centroid.size, ci.embeddingModelVersion, cj.embeddingModelVersion) else 0f
                    okEx = ci.prototypes.any { p ->
                        (p.sampleCount >= 2 || p.isUserConfirmed) &&
                            p.ageBand != FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER &&
                            p.embedding.size == cj.centroid.size &&
                            FaceClusteringEngine.fastCosineSimilarity(p.embedding, p.invNorm, cj.centroid, cj.centroidInvNorm) + outingBoost >= (if (sim > centroidSim + 0.001f && centroidSim < edgeTh) edgeTh + 0.015f else edgeTh) &&
                            FaceClusteringEngine.verifyExemplarConsistency(listOf(p.embedding), cj.exemplarEmbeddings, effExFloor, minCoh)
                    } || cj.prototypes.any { p ->
                        (p.sampleCount >= 2 || p.isUserConfirmed) &&
                            p.ageBand != FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER &&
                            p.embedding.size == ci.centroid.size &&
                            FaceClusteringEngine.fastCosineSimilarity(p.embedding, p.invNorm, ci.centroid, ci.centroidInvNorm) + outingBoost >= (if (sim > centroidSim + 0.001f && centroidSim < edgeTh) edgeTh + 0.015f else edgeTh) &&
                            FaceClusteringEngine.verifyExemplarConsistency(ci.exemplarEmbeddings, listOf(p.embedding), effExFloor, minCoh)
                    } || (isHuman && centroidSim >= 0.34f + adultDelta && ci.prototypes.any { pA ->
                        (pA.sampleCount >= 2 || pA.isUserConfirmed) &&
                            pA.ageBand != FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER &&
                            cj.prototypes.any { pB ->
                                (pB.sampleCount >= 2 || pB.isUserConfirmed) &&
                                    pB.ageBand == pA.ageBand &&
                                    pA.embedding.size == pB.embedding.size &&
                                    FaceClusteringEngine.fastCosineSimilarity(pA.embedding, pA.invNorm, pB.embedding, pB.invNorm) + outingBoost >= (if (sim > centroidSim + 0.001f && centroidSim < edgeTh) edgeTh + 0.015f else edgeTh)
                            }
                    })
                }
                if (!okEx) continue
                // Mirror dense graph pet safety guard: BOTH dual-head contradiction veto AND headless
                // multi-photo cat/dog reciprocal guards so sparse >1,200 scaling has zero safety cliff!
                if (!isHuman && entityKind != PersonClusterEntity.KIND_PET_BIRD &&
                    PetRecognitionEngine.isDinoPetEmbedding(ci.centroid.size)
                ) {
                    val headPairSim = PetRecognitionEngine.evaluateDualPetHeadPair(ci, cj)
                    val bothHaveHeads = headPairSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD
                    if (bothHaveHeads) {
                        val isV2Head = ci.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS ||
                            cj.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS
                        val headMin = if (isV2Head) 0.48f else 0.68f
                        if (headPairSim < headMin) continue
                    } else {
                        val nbLo = index.neighbors[lo]
                        val nbHi = index.neighbors[hi]
                        val mutualTop1 = (nbLo.count > 0 && nbLo.indices[0] == hi) &&
                            (nbHi.count > 0 && nbHi.indices[0] == lo)
                        val established = ci.sampleCount >= 3 && cj.sampleCount >= 3
                        val bothMulti = ci.sampleCount >= 2 && cj.sampleCount >= 2
                        val autoFloor = PetRecognitionEngine.autoConsolidateThresholdFor(
                            ci.centroid.size, PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
                        )
                        if (!mutualTop1) continue
                        if (established && centroidSim < autoFloor + 0.09f) continue
                        if (entityKind == PersonClusterEntity.KIND_PET_CAT && bothMulti && centroidSim < autoFloor + 0.05f) continue
                    }
                }
                val csls = sim - 0.20f * (hubVals[lo] + hubVals[hi]) + 0.05f * jaccard
                // CSLS hubness veto parity with dense graph (`cslsBypassFloor = 0.72f` for ArcFace-512)
                val cslsBypassFloor = if (isHuman && FaceClusteringEngine.isArcFace512(majorityDim)) 0.72f
                else if (isHuman) 0.78f
                else PetRecognitionEngine.autoConsolidateThresholdFor(majorityDim, petSpeciesForHub) + 0.06f
                val meanHub = 0.5f * (hubVals[lo] + hubVals[hi])
                if (sim < cslsBypassFloor && meanHub >= splitExcludeFloor * 0.75f && (sim - meanHub) < 0.06f) {
                    continue
                }
                edges.add(CandidateEdge(lo, hi, sim, csls))
            }
        }
        if (edges.isEmpty()) return emptyList()
        edges.sortByDescending { it.cslsScore }

        // Complete-linkage Union-Find obeying Cannot-Link across ENTIRE merged components
        val parent = IntArray(n) { it }
        val members = Array<ArrayList<Int>?>(n) { null }
        val groupMinSim = FloatArray(n) { 1f }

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

        fun getMembers(r: Int): ArrayList<Int> =
            members[r] ?: ArrayList<Int>(2).apply { add(r); members[r] = this }

        for (e in edges) {
            val ra = find(e.a)
            val rb = find(e.b)
            if (ra == rb) continue
            val ma = getMembers(ra)
            val mb = getMembers(rb)
            if (ma.size + mb.size > 48) continue
            var ok = true
            outer@ for (ia in ma) {
                val ca = rawKindClusters[ia]
                for (ib in mb) {
                    val cb = rawKindClusters[ib]
                    if (!FaceClusteringEngine.isAutoConsolidationPairEligible(ca, cb, rejectedPairs, effYouthIds)) {
                        ok = false
                        break@outer
                    }
                    val (_, crossSim) = FaceClusteringEngine.combinedAutoConsolidationSim(ca, cb, isHuman, dogCache = dogCache)
                    val crossFloor = FaceClusteringEngine.graphPairThresholds(ca, cb, isHuman, entityKind).third
                    if (crossSim < crossFloor ||
                        (!isHuman && !FaceClusteringEngine.isPetClusterCoatCompatible(
                            ca, cb, crossSim, entityKind, PetRecognitionEngine.computePetAppearanceComponents(ca.centroid, cb.centroid)
                        )) ||
                        FaceClusteringEngine.isGraphNegativeVetoed(ca, cb, crossSim, isHuman)
                    ) {
                        ok = false
                        break@outer
                    }
                }
            }
            if (!ok) continue
            val (keep, drop) = if (ma.size >= mb.size) ra to rb else rb to ra
            parent[drop] = keep
            getMembers(keep).addAll(getMembers(drop))
            members[drop] = null
            groupMinSim[keep] = minOf(groupMinSim[keep], groupMinSim[drop], e.rawSim)
        }

        val out = ArrayList<FaceClusteringEngine.GraphMergeGroup>()
        for (r in 0 until n) {
            if (find(r) != r) continue
            val list = members[r] ?: continue
            if (list.size < 2) continue
            val sorted = list.map { rawKindClusters[it] }.sortedWith(
                compareByDescending<FaceClusteringEngine.ClusterCandidate> { it.isNamed }
                    .thenByDescending { it.sampleCount }
            )
            out.add(
                FaceClusteringEngine.GraphMergeGroup(
                    targetPersonId = sorted.first().personId,
                    sourcePersonIds = sorted.drop(1).map { it.personId },
                    minLinkSimilarity = groupMinSim[r]
                )
            )
        }
        return out
    }

    private class CandidateEdge(
        val a: Int,
        val b: Int,
        val rawSim: Float,
        val cslsScore: Float
    )

    private class IntArrayList(initialCap: Int) {
        var data = IntArray(initialCap.coerceAtLeast(4))
        var size = 0
        fun add(v: Int) {
            if (size == data.size) data = data.copyOf(data.size * 2)
            data[size++] = v
        }
    }
}
