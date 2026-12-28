package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import java.util.concurrent.atomic.AtomicReferenceArray
import kotlin.math.sqrt

/**
 * Fast, deterministic, zero-Android-dependency on-device Personal Library Calibrator.
 *
 * Fits a regularized Multi-Class Dual Ridge discriminative head directly over a user's
 * established people or pet clusters (`K >= 3`, `N <= 192` basis vectors, `< 3 ms` via Cholesky
 * factorization of the `N × N` Gram matrix). Unlike pairwise Fisher which only contrasts two
 * clusters at a time, this simultaneously decorrelates all correlated family lookalikes (e.g.
 * three siblings or parent/child) and same-breed household pets, while incorporating explicit
 * user "Not this person" negative prototypes and Cannot-Link rejections as negative targets.
 *
 * Strictly bounded & safety-first:
 *  - Never lowers thresholds or grants positive rescue to youth (`INFANT_OR_TODDLER` / `YOUNG_CHILD`).
 *  - Ignores unmerged split fragments when measuring rival margin so temporary splits never fight.
 *  - Returns `null` when fewer than [MIN_ESTABLISHED_CLASSES] established clusters exist.
 */
internal object PersonalLibraryCalibrator {

    private const val MIN_ESTABLISHED_CLASSES = 3
    private const val MAX_CLASSES = 128
    private const val MAX_BASIS_VECTORS = 192
    private const val MAX_NEGATIVES_PER_CLASS = 2
    private const val RIDGE_LAMBDA = 0.40
    private const val CONFIRMED_RIVAL_TARGET = -0.25
    private const val NEGATIVE_PROTO_TARGET = -0.30
    private const val MIN_SELF_SCORE = 0.15

    /** Ridge margin by which a rival must beat the cosine winner to trigger a lookalike veto. */
    internal const val RIVAL_VETO_MARGIN = 0.30f

    /** Minimum winner ridge score + margin over every non-split rival for disambiguation rescue. */
    internal const val RESCUE_MIN_WINNER_SCORE = 0.62f
    internal const val RESCUE_MIN_MARGIN = 0.34f

    /** Maximum bounded personal-calibration score boost for established non-youth clusters. */
    internal const val MAX_PERSONAL_RESCUE_GAP = 0.018f
    internal const val PERSONAL_RESCUE_MIN_SCORE = 0.72f
    internal const val PERSONAL_RESCUE_MIN_MARGIN = 0.38f
    private val INVALID_WEIGHT_SENTINEL = FloatArray(0)

    class CalibratedModel internal constructor(
        val entityKind: String,
        val embeddingDim: Int,
        val fingerprint: Long,
        private val established: List<FaceClusteringEngine.ClusterCandidate>,
        private val rejectedPairs: Set<String>,
        private val basis: List<BasisRow>,
        private val unitCentroids: Array<FloatArray>,
        private val chol: DoubleArray,
        private val indexByPersonId: Map<String, Int>
    ) {
        private val kCount: Int = established.size
        private val nBasis: Int = basis.size
        private val weightLock = Any()
        // Thread-safe ARM64 lazy publication: `null` = not yet computed, empty FloatArray = invalid/skipped.
        private val classWeights = AtomicReferenceArray<FloatArray?>(kCount)
        @Volatile private var allComputed = false

        private fun computeClassWeight(k: Int): FloatArray? {
            classWeights.get(k)?.let { return if (it.isEmpty()) null else it }
            synchronized(weightLock) {
                classWeights.get(k)?.let { return if (it.isEmpty()) null else it }
                val ckCand = established[k]
                val target = DoubleArray(nBasis)
                val alpha = DoubleArray(nBasis)
                // Compute confirmed-rival / split-fragment flags ONLY for row k vs other classes!
                val isConfirmedRival = BooleanArray(kCount)
                val isSplitFrag = BooleanArray(kCount)
                for (j in 0 until kCount) {
                    if (j == k) continue
                    val cj = established[j]
                    val distinct = (ckCand.isNamed && cj.isNamed) ||
                        (ckCand.photoIds.isNotEmpty() && cj.photoIds.any {
                            it !in ckCand.multiFrameVideoItemIds && it !in cj.multiFrameVideoItemIds && it in ckCand.photoIds
                        }) ||
                        cj.personId in ckCand.cannotLinkPersonIds ||
                        ckCand.personId in cj.cannotLinkPersonIds ||
                        FaceClusteringEngine.isRejectedPair(ckCand, cj, rejectedPairs)
                    if (distinct) {
                        isConfirmedRival[j] = true
                    } else if (FaceClusteringEngine.areLikelySameIdentitySplitFragments(ckCand, cj, rejectedPairs)) {
                        isSplitFrag[j] = true
                    }
                }
                for (i in 0 until nBasis) {
                    val row = basis[i]
                    target[i] = when {
                        row.ownerClassIndex == k -> 1.0
                        row.negativeForClassIndex == k -> NEGATIVE_PROTO_TARGET
                        row.ownerClassIndex >= 0 && isConfirmedRival[row.ownerClassIndex] -> CONFIRMED_RIVAL_TARGET
                        row.ownerClassIndex >= 0 && isSplitFrag[row.ownerClassIndex] -> 0.85
                        else -> 0.0
                    }
                }
                solveCholesky(chol, nBasis, target, alpha)

                val w = DoubleArray(embeddingDim)
                val dimLim = embeddingDim and 3.inv()
                for (i in 0 until nBasis) {
                    val a = alpha[i]
                    if (a == 0.0) continue
                    val vi = basis[i].vec
                    var d = 0
                    while (d < dimLim) {
                        w[d] += a * vi[d].toDouble()
                        w[d + 1] += a * vi[d + 1].toDouble()
                        w[d + 2] += a * vi[d + 2].toDouble()
                        w[d + 3] += a * vi[d + 3].toDouble()
                        d += 4
                    }
                    while (d < embeddingDim) {
                        w[d] += a * vi[d].toDouble()
                        d++
                    }
                }
                val ck = unitCentroids[k]
                var selfDot = 0.0
                var wNormSq = 0.0
                for (d in 0 until embeddingDim) {
                    val wd = w[d]
                    selfDot += ck[d].toDouble() * wd
                    wNormSq += wd * wd
                }
                // Guard against close-rival ill-conditioning where `selfDot` shrinks to ~0.16 while
                // `||w||` stays ~1, which would blow up `||wf|| = ||w|| / selfDot` to 4x-6x and fire
                // spurious rival vetoes on noisy probes. Cap `||wf|| <= 2.75`!
                val wf = if (selfDot.isFinite() && selfDot >= MIN_SELF_SCORE && wNormSq.isFinite() && wNormSq > 1e-12) {
                    val rawScale = 1.0 / selfDot
                    val wNorm = sqrt(wNormSq)
                    val maxWeightNorm = 2.75
                    val effScale = if (wNorm * rawScale > maxWeightNorm) maxWeightNorm / wNorm else rawScale
                    FloatArray(embeddingDim) { d -> (w[d] * effScale).toFloat() }
                } else null
                classWeights.set(k, wf ?: INVALID_WEIGHT_SENTINEL)
                return wf
            }
        }

        private fun ensureAllWeightsComputed() {
            if (allComputed) return
            synchronized(weightLock) {
                if (allComputed) return
                for (k in 0 until kCount) {
                    if (classWeights.get(k) == null) computeClassWeight(k)
                }
                allComputed = true
            }
        }

        val weightsByPersonId: Map<String, FloatArray>
            get() {
                ensureAllWeightsComputed()
                val out = LinkedHashMap<String, FloatArray>(kCount)
                for (k in 0 until kCount) {
                    classWeights.get(k)?.takeIf { it.isNotEmpty() }?.let { out[established[k].personId] = it }
                }
                return out
            }

        fun contains(personId: String): Boolean {
            val idx = indexByPersonId[personId] ?: return false
            return computeClassWeight(idx) != null
        }

        fun score(query: FloatArray, personId: String): Float? {
            if (query.size != embeddingDim) return null
            val idx = indexByPersonId[personId] ?: return null
            val w = computeClassWeight(idx) ?: return null
            val qInv = FaceClusteringEngine.computeInvNorm(query)
            if (qInv <= 0f) return null
            val scaled = FaceClusteringEngine.dotFloat(query, w) * qInv
            return if (scaled.isFinite()) scaled else null
        }

        /**
         * Evaluates [query] against every calibrated class EXCEPT [excludePersonId] and any class
         * in [ignoredPersonIds] (e.g. likely unmerged split fragments of the winner).
         */
        fun bestOtherScore(
            query: FloatArray,
            excludePersonId: String,
            ignoredPersonIds: Set<String> = emptySet()
        ): Float {
            if (query.size != embeddingDim) return Float.NEGATIVE_INFINITY
            val qInv = FaceClusteringEngine.computeInvNorm(query)
            if (qInv <= 0f) return Float.NEGATIVE_INFINITY
            ensureAllWeightsComputed()
            var best = Float.NEGATIVE_INFINITY
            for (k in 0 until kCount) {
                val pid = established[k].personId
                if (pid == excludePersonId || pid in ignoredPersonIds) continue
                val w = classWeights[k]?.takeIf { it.isNotEmpty() } ?: continue
                val s = FaceClusteringEngine.dotFloat(query, w) * qInv
                if (s.isFinite() && s > best) best = s
            }
            return best
        }
    }

    private data class CacheEntry(
        val fingerprint: Long,
        val model: CalibratedModel?
    )

    private val cacheLock = Any()
    private val modelCache = LinkedHashMap<Long, CacheEntry>(8, 0.75f, true)
    private const val MAX_CACHE_ENTRIES = 6

    internal fun clearCache() {
        synchronized(cacheLock) { modelCache.clear() }
    }

    /**
     * Returns a cached or freshly fitted [CalibratedModel] for the dominant `(entityKind, dim)`
     * cohort present in [candidates], or `null` if fewer than [MIN_ESTABLISHED_CLASSES] established
     * clusters exist.
     */
    fun getOrFit(
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String>,
        targetEntityKind: String,
        targetDim: Int
    ): CalibratedModel? {
        if (targetDim <= 0 || candidates.size < MIN_ESTABLISHED_CLASSES) return null
        val established = selectEstablishedClusters(candidates, targetEntityKind, targetDim)
        if (established.size < MIN_ESTABLISHED_CLASSES) return null
        val fp = computeFingerprint(established, rejectedPairs, targetEntityKind, targetDim)
        synchronized(cacheLock) {
            modelCache[fp]?.let { return it.model }
        }
        val fitted = fitDirect(established, rejectedPairs, targetEntityKind, targetDim, fp)
        synchronized(cacheLock) {
            if (modelCache.size >= MAX_CACHE_ENTRIES) {
                val eldest = modelCache.keys.firstOrNull()
                if (eldest != null) modelCache.remove(eldest)
            }
            modelCache[fp] = CacheEntry(fp, fitted)
        }
        return fitted
    }

    private fun selectEstablishedClusters(
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        targetEntityKind: String,
        targetDim: Int
    ): List<FaceClusteringEngine.ClusterCandidate> {
        val eligible = ArrayList<FaceClusteringEngine.ClusterCandidate>(candidates.size.coerceAtMost(MAX_CLASSES))
        for (c in candidates) {
            if (c.entityKind != targetEntityKind) continue
            if (c.centroid.size != targetDim || c.centroidInvNorm <= 0f) continue
            if (c.sampleCount < 3 && !c.isNamed && !c.isFavorite) continue
            eligible.add(c)
        }
        // Always sort canonically so order-sensitive fingerprinting never thrashes cache across callers.
        return eligible.sortedWith(
            compareByDescending<FaceClusteringEngine.ClusterCandidate> { it.isNamed || it.isFavorite }
                .thenByDescending { it.sampleCount }
                .thenBy { it.personId }
        ).take(MAX_CLASSES)
    }

    private fun computeFingerprint(
        established: List<FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String>,
        targetEntityKind: String,
        targetDim: Int
    ): Long {
        var h = -0x340d631b7bdddcdbL
        h = (h xor targetEntityKind.hashCode().toLong()) * 0x100000001b3L
        h = (h xor targetDim.toLong()) * 0x100000001b3L
        h = (h xor established.size.toLong()) * 0x100000001b3L
        h = (h xor rejectedPairs.size.toLong()) * 0x100000001b3L
        val mid = targetDim / 2
        val last = targetDim - 1
        for (c in established) {
            h = (h xor c.personId.hashCode().toLong()) * 0x100000001b3L
            h = (h xor (c.memoryId?.hashCode()?.toLong() ?: 0L)) * 0x100000001b3L
            h = (h xor c.sampleCount.toLong()) * 0x100000001b3L
            val flags = (if (c.isNamed) 1L else 0L) or
                (if (c.isFavorite) 2L else 0L) or
                (c.ageBand.ordinal.toLong() shl 2) or
                (c.negativePrototypes.size.toLong() shl 5) or
                (c.cannotLinkPersonIds.size.toLong() shl 13) or
                (c.prototypes.size.toLong() shl 21) or
                (c.photoIds.size.toLong() shl 29)
            h = (h xor flags) * 0x100000001b3L
            var clMix = 0L
            for (cl in c.cannotLinkPersonIds) {
                clMix = clMix xor (cl.hashCode().toLong() * -0x61c8864680b583ebL)
            }
            h = (h xor clMix) * 0x100000001b3L
            var photoMix = 0L
            for (pid in c.photoIds) {
                photoMix = photoMix xor (pid.hashCode().toLong() * 0x9e3779b97f4a7c15uL.toLong())
            }
            h = (h xor photoMix) * 0x100000001b3L
            h = (h xor c.centroid[0].toBits().toLong()) * 0x100000001b3L
            h = (h xor c.centroid[mid].toBits().toLong()) * 0x100000001b3L
            h = (h xor c.centroid[last].toBits().toLong()) * 0x100000001b3L
            // Hash sample coordinates of negatives & prototypes so in-place compaction/updates invalidate cache
            for (neg in c.negativePrototypes) {
                if (neg.size == targetDim) {
                    h = (h xor neg[0].toBits().toLong()) * 0x100000001b3L
                    h = (h xor neg[mid].toBits().toLong()) * 0x100000001b3L
                }
            }
            for (p in c.prototypes) {
                val pv = p.embedding
                if (pv.size == targetDim) {
                    h = (h xor pv[0].toBits().toLong()) * 0x100000001b3L
                    h = (h xor pv[last].toBits().toLong()) * 0x100000001b3L
                }
            }
        }
        // Order-independent XOR mix of rejected pairs so rejections always invalidate cache
        var rejMix = 0L
        for (rp in rejectedPairs) {
            rejMix = rejMix xor (rp.hashCode().toLong() * -0x61c8864680b583ebL)
        }
        h = (h xor rejMix) * 0x100000001b3L
        return h
    }

    internal class BasisRow(
        val vec: FloatArray,
        val ownerClassIndex: Int, // >= 0 for cluster prototype/centroid; -1 for negative prototype
        val negativeForClassIndex: Int // >= 0 when this row is an explicit negative prototype of that class
    )

    private fun fitDirect(
        established: List<FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String>,
        targetEntityKind: String,
        targetDim: Int,
        fingerprint: Long
    ): CalibratedModel? {
        val kCount = established.size
        if (kCount < MIN_ESTABLISHED_CLASSES) return null
        val isHuman = targetEntityKind == PersonClusterEntity.KIND_HUMAN

        val basis = ArrayList<BasisRow>(minOf(MAX_BASIS_VECTORS, kCount * 2))
        val unitCentroids = Array(kCount) { idx ->
            unitCopy(established[idx].centroid, established[idx].centroidInvNorm)
        }
        for (k in 0 until kCount) {
            basis.add(BasisRow(unitCentroids[k], ownerClassIndex = k, negativeForClassIndex = -1))
        }

        // Add explicit user hard-negative prototypes ("Not this person") BEFORE secondary prototypes
        // so user-taught negatives are never starved out by MAX_BASIS_VECTORS at >= 96 clusters!
        if (basis.size < MAX_BASIS_VECTORS) {
            for (k in 0 until kCount) {
                if (basis.size >= MAX_BASIS_VECTORS) break
                val c = established[k]
                var added = 0
                for (neg in c.negativePrototypes) {
                    if (basis.size >= MAX_BASIS_VECTORS || added >= MAX_NEGATIVES_PER_CLASS) break
                    if (neg.size != targetDim) continue
                    val inv = FaceClusteringEngine.computeInvNorm(neg)
                    if (inv <= 0f) continue
                    basis.add(BasisRow(unitCopy(neg, inv), ownerClassIndex = -1, negativeForClassIndex = k))
                    added++
                }
            }
        }

        // Add up to 1 diverse secondary prototype per cluster while staying within MAX_BASIS_VECTORS
        if (basis.size < MAX_BASIS_VECTORS) {
            for (k in 0 until kCount) {
                if (basis.size >= MAX_BASIS_VECTORS) break
                val c = established[k]
                var bestProto: FloatArray? = null
                var lowestCos = 0.92f
                for (p in c.prototypes) {
                    if (p.embedding.size != targetDim || p.invNorm <= 0f) continue
                    if (isHuman && p.ageBand != c.ageBand) continue
                    val cos = FaceClusteringEngine.fastCosineSimilarity(
                        p.embedding, p.invNorm, c.centroid, c.centroidInvNorm
                    )
                    if (cos in 0.45f..lowestCos) {
                        lowestCos = cos
                        bestProto = unitCopy(p.embedding, p.invNorm)
                    }
                }
                if (bestProto != null) {
                    basis.add(BasisRow(bestProto, ownerClassIndex = k, negativeForClassIndex = -1))
                }
            }
        }

        val n = basis.size
        if (n < MIN_ESTABLISHED_CLASSES) return null

        // Precompute symmetric N×N Gram matrix G = X X^T + λ I and Cholesky factor L (G = L L^T)
        val gram = DoubleArray(n * n)
        val dimLim = targetDim and 3.inv()
        for (i in 0 until n) {
            val vi = basis[i].vec
            val rowOff = i * n
            gram[rowOff + i] = 1.0 + RIDGE_LAMBDA
            for (j in (i + 1) until n) {
                val vj = basis[j].vec
                var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0
                var d = 0
                while (d < dimLim) {
                    s0 += vi[d].toDouble() * vj[d].toDouble()
                    s1 += vi[d + 1].toDouble() * vj[d + 1].toDouble()
                    s2 += vi[d + 2].toDouble() * vj[d + 2].toDouble()
                    s3 += vi[d + 3].toDouble() * vj[d + 3].toDouble()
                    d += 4
                }
                var dot = (s0 + s1) + (s2 + s3)
                while (d < targetDim) {
                    dot += vi[d].toDouble() * vj[d].toDouble()
                    d++
                }
                gram[rowOff + j] = dot
                gram[j * n + i] = dot
            }
        }

        val chol = choleskyDecompose(gram, n) ?: return null
        val indexByPersonId = HashMap<String, Int>(kCount * 2)
        for (k in 0 until kCount) {
            indexByPersonId[established[k].personId] = k
        }
        return CalibratedModel(
            entityKind = targetEntityKind,
            embeddingDim = targetDim,
            fingerprint = fingerprint,
            established = established,
            rejectedPairs = rejectedPairs,
            basis = basis,
            unitCentroids = unitCentroids,
            chol = chol,
            indexByPersonId = indexByPersonId
        )
    }

    /** Maximum bounded personal role Platt logit shift learned from user rescue/demote corrections. */
    internal const val MAX_ROLE_LOGIT_OFFSET = 0.55f

    /**
     * Computes a bounded `±0.55` logit personal role offset from explicit user role corrections
     * (`rescuedCount` = user manually added/kept bystanders, `demotedCount` = user removed/hid
     * detected faces). Requires `>= 5` total corrections to activate so 1-off tweaks never skew.
     */
    internal fun computePersonalRoleLogitOffset(rescuedCount: Int, demotedCount: Int): Float {
        val total = rescuedCount + demotedCount
        if (total < 5) return 0f
        val smoothedRate = (rescuedCount + 2.0f) / (total + 4.0f)
        val rawLogit = kotlin.math.ln(smoothedRate / (1f - smoothedRate)).toFloat() * 0.45f
        return rawLogit.coerceIn(-MAX_ROLE_LOGIT_OFFSET, MAX_ROLE_LOGIT_OFFSET)
    }

    private fun unitCopy(vec: FloatArray, invNorm: Float): FloatArray =
        FloatArray(vec.size) { i -> vec[i] * invNorm }

    private fun choleskyDecompose(a: DoubleArray, n: Int): DoubleArray? {
        val l = DoubleArray(n * n)
        for (i in 0 until n) {
            val iOff = i * n
            for (j in 0..i) {
                val jOff = j * n
                var sum = a[iOff + j]
                for (k in 0 until j) {
                    sum -= l[iOff + k] * l[jOff + k]
                }
                if (i == j) {
                    if (!sum.isFinite() || sum <= 1e-9) return null
                    l[iOff + j] = sqrt(sum)
                } else {
                    l[iOff + j] = sum / l[jOff + j]
                }
            }
        }
        return l
    }

    private fun solveCholesky(l: DoubleArray, n: Int, b: DoubleArray, out: DoubleArray) {
        // Forward substitution: L y = b (stored in out)
        for (i in 0 until n) {
            val iOff = i * n
            var sum = b[i]
            for (k in 0 until i) {
                sum -= l[iOff + k] * out[k]
            }
            out[i] = sum / l[iOff + i]
        }
        // Backward substitution: L^T x = y
        for (i in (n - 1) downTo 0) {
            var sum = out[i]
            for (k in (i + 1) until n) {
                sum -= l[k * n + i] * out[k]
            }
            out[i] = sum / l[i * n + i]
        }
    }
}
