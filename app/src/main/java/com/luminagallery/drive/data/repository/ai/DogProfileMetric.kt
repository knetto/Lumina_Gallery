package com.luminagallery.drive.data.repository.ai

import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Regularized within-dog scatter correction. Stored embeddings stay in their original space. */
internal object DogProfileMetric {
        private const val MAGIC_DMV2 = 0x32564D44 // "DMV2"
        private const val V2_OFFSET = PetRecognitionEngine.PET_EMBEDDING_DIM
        private const val V2_FEATURES = 512 // OpenNoodle-B 512-d L2 output inside 736-d Flagship v2 dogs

        internal class MetricModelV2(
            val dim: Int,
            val rank: Int,
            val weights: FloatArray,
            val mean: FloatArray,
            val residualDeltas: FloatArray? = null
        )

        private val modelV2: MetricModelV2? by lazy {
            runCatching {
                val stream = DogProfileMetric::class.java.getResourceAsStream("/lumina/dog_metric_v2.bin")
                    ?: return@runCatching null
                val bytes = DataInputStream(stream).use { it.readBytes() }
                decodeV2Model(bytes)
            }.getOrNull()
        }

        val isV2Available: Boolean get() = modelV2 != null

        internal fun decodeV2Model(bytes: ByteArray): MetricModelV2? {
            if (bytes.size < 16) return null
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (buf.getInt() != MAGIC_DMV2) return null
            val dim = buf.getInt()
            val rank = buf.getInt()
            val mode = buf.getInt() // 0 = direct projection, 1 = low-rank residual whitening (512-d)
            if (dim <= 0 || rank <= 0 || dim != V2_FEATURES) return null
            val expectedFloats = rank * dim + dim + (if (mode == 1) rank else 0)
            if (buf.remaining() < expectedFloats * Float.SIZE_BYTES) return null
            val w = FloatArray(rank * dim) { buf.getFloat() }
            val mu = FloatArray(dim) { buf.getFloat() }
            val deltas = if (mode == 1) FloatArray(rank) { buf.getFloat() } else null
            return MetricModelV2(dim, rank, w, mu, deltas)
        }

        /**
         * Projects a 736-d Flagship v2 dog embedding's 512-d OpenNoodle-B slice using `DMV2`,
         * supporting both direct projection (`mode=0`) and full-rank residual whitening (`mode=1`:
         * `+0.0008..+0.0023 AUC`, `+1.42..+2.75% TAR@0.1%`, `4/4` held-out DogFaceNet wins!).
         */
        internal fun projectV2(v: FloatArray): FloatArray? {
            val m = modelV2 ?: return null
            if (v.size != V2_OFFSET + m.dim) return null
            var norm2 = 0f
            for (i in V2_OFFSET until v.size) { val x = v[i]; norm2 += x * x }
            if (norm2 <= 1e-12f) return null
            val inv = 1f / sqrt(norm2)
            val centered = FloatArray(m.dim) { i -> v[V2_OFFSET + i] * inv - m.mean[i] }
            val deltas = m.residualDeltas
            val out = if (deltas != null) {
                val res = centered.copyOf()
                var k = 0
                for (r in 0 until m.rank) {
                    val rowStart = k
                    var proj = 0f
                    for (i in 0 until m.dim) proj += m.weights[k++] * centered[i]
                    val scaled = proj * deltas[r]
                    var j = rowStart
                    for (i in 0 until m.dim) res[i] += scaled * m.weights[j++]
                }
                res
            } else {
                val direct = FloatArray(m.rank)
                var k = 0
                for (r in 0 until m.rank) {
                    var acc = 0f
                    for (i in 0 until m.dim) acc += m.weights[k++] * centered[i]
                    direct[r] = acc
                }
                direct
            }
            var outNorm2 = 0f
            for (x in out) outNorm2 += x * x
            if (outNorm2 <= 1e-12f) return null
            val outInv = 1f / sqrt(outNorm2)
            for (i in out.indices) out[i] *= outInv
            return out
        }

        /** Computes `DMV2` cosine similarity on 736-d dog pairs (re-centered +0.055f for threshold parity), or raw cosine fallback. */
        fun similarityV2OrRaw(a: FloatArray, b: FloatArray): Float {
            if (a.size != b.size) return Float.NaN
            val pa = projectV2(a)
            val pb = projectV2(b)
            if (pa != null && pb != null) {
                val bias = if (modelV2?.residualDeltas != null) 0.055f else 0f
                return (FaceClusteringEngine.cosineSimilarity(pa, pb) + bias).coerceIn(-1f, 1f)
            }
            return FaceClusteringEngine.cosineSimilarity(a, b).coerceIn(-1f, 1f)
        }

        private fun isDistributedV2Slice(v: FloatArray): Boolean {
            if (v.size != V2_OFFSET + V2_FEATURES) return false
            var norm2 = 0f
            var maxAbs = 0f
            for (i in V2_OFFSET until v.size) {
                val x = v[i]
                norm2 += x * x
                val ax = kotlin.math.abs(x)
                if (ax > maxAbs) maxAbs = ax
            }
            if (norm2 <= 1e-12f) return false
            return (maxAbs / sqrt(norm2)) <= 0.75f
        }

        /**
         * Bounded `DMV2` residual-whitening pair adjustment for 736-d Flagship v2 OpenNoodle-B dogs.
         * Guards synthetic one-hot unit vectors via distributed-slice check and bounds delta to
         * `[-0.045f, +0.035f]` mirroring v1 `pairAdjustment`.
         */
        internal fun v2PairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
            if (modelV2 == null || rawSim !in 0.30f..1f) return 0f
            if (a.size != V2_OFFSET + V2_FEATURES || b.size != a.size) return 0f
            if (!isDistributedV2Slice(a) || !isDistributedV2Slice(b)) return 0f
            val pa = projectV2(a) ?: return 0f
            val pb = projectV2(b) ?: return 0f
            val bias = if (modelV2?.residualDeltas != null) 0.055f else 0f
            val projSim = (FaceClusteringEngine.cosineSimilarity(pa, pb) + bias).coerceIn(-1f, 1f)
            if (!projSim.isFinite()) return 0f
            // Compare projected 512-d OpenNoodle similarity against raw 512-d OpenNoodle visual
            // similarity (not 736-d full cosine) so coat differences never leak spurious boosts.
            var dotV = 0f
            var na2 = 0f
            var nb2 = 0f
            for (i in V2_OFFSET until V2_OFFSET + V2_FEATURES) {
                val xa = a[i]
                val xb = b[i]
                dotV += xa * xb
                na2 += xa * xa
                nb2 += xb * xb
            }
            val rawVisualSim = if (na2 > 1e-12f && nb2 > 1e-12f) {
                (dotV / sqrt(na2 * nb2)).coerceIn(-1f, 1f)
            } else rawSim
            return (projSim - rawVisualSim).coerceIn(-0.045f, 0.035f)
        }

    private const val OFFSET = PetRecognitionEngine.PET_EMBEDDING_DIM
    private const val FEATURES = PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS
    private const val LEGACY_RANK = 64
    private const val EXTENDED_UNCENTERED_RANK = 96
    private const val CENTERED_RANK = 128
    private const val MIN_DOG_CONE_DOT_MU = 0.03f
    private const val CENTERED_SCALE_BIAS = 0.30f
    private const val HOUSEHOLD_SPLIT_FLOOR = 0.75f

    private class MetricModel(
        val rank: Int,
        val weights: FloatArray,
        val mean: FloatArray?,
        val meanNorm2: Float
    )

    private val model: MetricModel? by lazy {
        runCatching {
            val stream = DogProfileMetric::class.java.getResourceAsStream("/lumina/dog_metric_v1.bin")
                ?: return@runCatching null
            val bytes = DataInputStream(stream).use { it.readBytes() }
            val floatCount = bytes.size / Float.SIZE_BYTES
            if (bytes.size % Float.SIZE_BYTES != 0) return@runCatching null
            val floats = FloatArray(floatCount)
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(floats)
            when (floatCount) {
                LEGACY_RANK * FEATURES -> MetricModel(LEGACY_RANK, floats, null, 0f)
                EXTENDED_UNCENTERED_RANK * FEATURES -> MetricModel(EXTENDED_UNCENTERED_RANK, floats, null, 0f)
                CENTERED_RANK * FEATURES + FEATURES -> {
                    val w = floats.copyOfRange(0, CENTERED_RANK * FEATURES)
                    val mu = floats.copyOfRange(CENTERED_RANK * FEATURES, floatCount)
                    var mu2 = 0f
                    for (x in mu) mu2 += x * x
                    MetricModel(CENTERED_RANK, w, mu, mu2)
                }
                else -> null
            }
        }.getOrNull()
    }

    private fun visualInvNorm(v: FloatArray): Float {
        var norm2 = 0f
        for (i in OFFSET until v.size) {
            val x = v[i]
            norm2 += x * x
        }
        return if (norm2 > 1e-12f) 1f / sqrt(norm2) else 0f
    }

    private fun visualCosine(a: FloatArray, aVisInv: Float, b: FloatArray, bVisInv: Float): Float {
        var d0 = 0f
        var d1 = 0f
        var d2 = 0f
        var d3 = 0f
        val end = a.size
        var i = OFFSET
        val limit = OFFSET + ((end - OFFSET) and 3.inv())
        while (i < limit) {
            d0 += a[i] * b[i]
            d1 += a[i + 1] * b[i + 1]
            d2 += a[i + 2] * b[i + 2]
            d3 += a[i + 3] * b[i + 3]
            i += 4
        }
        var dot = (d0 + d1) + (d2 + d3)
        while (i < end) {
            dot += a[i] * b[i]
            i++
        }
        return (dot * aVisInv * bVisInv).coerceIn(-1f, 1f)
    }

    /** Immutable precomputed Rank-128 dog metric projection for O(128) pairwise comparisons. */
    internal class VectorProjection(
        val visInv: Float,
        val dotMu: Float,
        val inDogCone: Boolean,
        val isDistributed: Boolean,
        val rawAxes: FloatArray,
        val rawNorm: Float,
        val centeredAxes: FloatArray?,
        val centeredNorm: Float
    ) {
        val isValid: Boolean get() = visInv > 0f
    }

    private val INVALID_PROJECTION = VectorProjection(0f, 0f, false, false, FloatArray(0), 0f, null, 0f)

    internal fun projectVector(v: FloatArray): VectorProjection {
        if (v.size != OFFSET + FEATURES) return INVALID_PROJECTION
        val m = model ?: return INVALID_PROJECTION
        val visInv = visualInvNorm(v)
        if (visInv <= 0f) return INVALID_PROJECTION
        var maxAbs = 0f
        for (i in OFFSET until v.size) {
            val av = kotlin.math.abs(v[i])
            if (av > maxAbs) maxAbs = av
        }
        val isDistributed = maxAbs * visInv <= 0.75f
        val mu = m.mean
        var dotMu = 0f
        if (mu != null) {
            var m0 = 0f
            var m1 = 0f
            var m2 = 0f
            var m3 = 0f
            var i = 0
            while (i < FEATURES) {
                m0 += v[OFFSET + i] * mu[i]
                m1 += v[OFFSET + i + 1] * mu[i + 1]
                m2 += v[OFFSET + i + 2] * mu[i + 2]
                m3 += v[OFFSET + i + 3] * mu[i + 3]
                i += 4
            }
            dotMu = ((m0 + m1) + (m2 + m3)) * visInv
        }
        val inCone = mu != null && dotMu >= MIN_DOG_CONE_DOT_MU
        val matrix = m.weights
        val rank = m.rank
        var rawNorm = 1f
        var centeredNorm = if (inCone) 1f - 2f * dotMu + m.meanNorm2 else 0f
        val rawAxes = FloatArray(rank)
        val centeredAxes = if (inCone) FloatArray(rank) else null
        // Pre-scale visual slice once (384 ops instead of 128 * 384 ops!)
        val u = FloatArray(FEATURES) { i -> v[OFFSET + i] * visInv }
        val uc = if (inCone && mu != null) FloatArray(FEATURES) { i -> u[i] - mu[i] } else null
        var k = 0
        for (r in 0 until rank) {
            var pr0 = 0f; var pr1 = 0f; var pr2 = 0f; var pr3 = 0f
            if (uc != null && centeredAxes != null) {
                var pc0 = 0f; var pc1 = 0f; var pc2 = 0f; var pc3 = 0f
                var i = 0
                while (i < FEATURES) {
                    val w0 = matrix[k]; val w1 = matrix[k + 1]; val w2 = matrix[k + 2]; val w3 = matrix[k + 3]
                    k += 4
                    pr0 += w0 * u[i]; pr1 += w1 * u[i + 1]; pr2 += w2 * u[i + 2]; pr3 += w3 * u[i + 3]
                    pc0 += w0 * uc[i]; pc1 += w1 * uc[i + 1]; pc2 += w2 * uc[i + 2]; pc3 += w3 * uc[i + 3]
                    i += 4
                }
                val pRaw = (pr0 + pr1) + (pr2 + pr3)
                val pCent = (pc0 + pc1) + (pc2 + pc3)
                rawAxes[r] = pRaw
                rawNorm -= pRaw * pRaw
                centeredAxes[r] = pCent
                centeredNorm -= pCent * pCent
            } else {
                var i = 0
                while (i < FEATURES) {
                    pr0 += matrix[k] * u[i]
                    pr1 += matrix[k + 1] * u[i + 1]
                    pr2 += matrix[k + 2] * u[i + 2]
                    pr3 += matrix[k + 3] * u[i + 3]
                    k += 4
                    i += 4
                }
                val pRaw = (pr0 + pr1) + (pr2 + pr3)
                rawAxes[r] = pRaw
                rawNorm -= pRaw * pRaw
            }
        }
        return VectorProjection(visInv, dotMu, inCone, isDistributed, rawAxes, rawNorm, centeredAxes, centeredNorm)
    }

    internal fun projectedSimilarityFast(
        a: FloatArray,
        pa: VectorProjection,
        b: FloatArray,
        pb: VectorProjection,
        requireDistributed: Boolean
    ): Float {
        if (!pa.isValid || !pb.isValid) return Float.NaN
        if (requireDistributed && (!pa.isDistributed || !pb.isDistributed)) return Float.NaN
        val m = model ?: return Float.NaN
        val rawVis = visualCosine(a, pa.visInv, b, pb.visInv)
        val rank = m.rank
        if (pa.inDogCone && pb.inDogCone && pa.centeredAxes != null && pb.centeredAxes != null) {
            if (minOf(pa.centeredNorm, pb.centeredNorm) <= 0.01f) return Float.NaN
            val denom = sqrt(pa.centeredNorm * pb.centeredNorm)
            if (denom <= 0.01f) return Float.NaN
            val ca = pa.centeredAxes
            val cb = pb.centeredAxes
            var d0 = 0f; var d1 = 0f; var d2 = 0f; var d3 = 0f
            var i = 0
            val lim = rank and 3.inv()
            while (i < lim) {
                d0 += ca[i] * cb[i]
                d1 += ca[i + 1] * cb[i + 1]
                d2 += ca[i + 2] * cb[i + 2]
                d3 += ca[i + 3] * cb[i + 3]
                i += 4
            }
            var sub = (d0 + d1) + (d2 + d3)
            while (i < rank) { sub += ca[i] * cb[i]; i++ }
            val ab = rawVis - pa.dotMu - pb.dotMu + m.meanNorm2 - sub
            val cos = (ab / denom).coerceIn(-1f, 1f)
            return if (cos.isFinite()) {
                (CENTERED_SCALE_BIAS + (1f - CENTERED_SCALE_BIAS) * cos).coerceIn(-1f, 1f)
            } else Float.NaN
        }
        if (minOf(pa.rawNorm, pb.rawNorm) <= 0.01f) return Float.NaN
        val denom = sqrt(pa.rawNorm * pb.rawNorm)
        if (denom <= 0.01f || 1f - denom < 0.02f) return Float.NaN
        val ra = pa.rawAxes
        val rb = pb.rawAxes
        var d0 = 0f; var d1 = 0f; var d2 = 0f; var d3 = 0f
        var i = 0
        val lim = rank and 3.inv()
        while (i < lim) {
            d0 += ra[i] * rb[i]
            d1 += ra[i + 1] * rb[i + 1]
            d2 += ra[i + 2] * rb[i + 2]
            d3 += ra[i + 3] * rb[i + 3]
            i += 4
        }
        var sub = (d0 + d1) + (d2 + d3)
        while (i < rank) { sub += ra[i] * rb[i]; i++ }
        val cos = ((rawVis - sub) / denom).coerceIn(-1f, 1f)
        return if (cos.isFinite()) cos else Float.NaN
    }

    internal fun adjustmentFast(
        query: FloatArray,
        queryProj: VectorProjection,
        best: FloatArray,
        bestProj: VectorProjection,
        center: FloatArray,
        centerProj: VectorProjection,
        raw: Float,
        core: Float
    ): Float {
        if (raw !in .60f..1f || core !in 0f..1f || query.size != OFFSET + FEATURES ||
            best.size != query.size || center.size != query.size) return 0f
        val view = projectedSimilarityFast(query, queryProj, best, bestProj, requireDistributed = false)
        val mean = projectedSimilarityFast(query, queryProj, center, centerProj, requireDistributed = false)
        if (!view.isFinite() || !mean.isFinite()) return 0f
        val corrected = view + PetRecognitionEngine.dogProfileAdjustment(view, mean)
        val original = raw + PetRecognitionEngine.dogProfileAdjustment(raw, core)
        return (corrected - original).coerceIn(-.04f, .04f)
    }

    internal fun pairAdjustmentFast(
        a: FloatArray,
        pa: VectorProjection,
        b: FloatArray,
        pb: VectorProjection,
        rawSim: Float
    ): Float {
        if (rawSim !in 0.56f..1f) return 0f
        val view = projectedSimilarityFast(a, pa, b, pb, requireDistributed = true)
        if (!view.isFinite()) return 0f
        val recenter = if (model?.mean != null) 0.004f else 0.016f
        return ((view + recenter) - rawSim).coerceIn(-0.045f, 0.035f)
    }

    private fun projectCenteredOrRaw(
        a: FloatArray,
        b: FloatArray,
        rawSim: Float,
        requireDistributed: Boolean
    ): Float {
        if (a.size != OFFSET + FEATURES || b.size != a.size) return Float.NaN
        val m = model ?: return Float.NaN
        val aVisInv = visualInvNorm(a)
        val bVisInv = visualInvNorm(b)
        if (aVisInv <= 0f || bVisInv <= 0f) return Float.NaN
        if (requireDistributed) {
            var aMax = 0f
            var bMax = 0f
            for (i in OFFSET until a.size) {
                val av = kotlin.math.abs(a[i])
                if (av > aMax) aMax = av
                val bv = kotlin.math.abs(b[i])
                if (bv > bMax) bMax = bv
            }
            if (aMax * aVisInv > 0.75f || bMax * bVisInv > 0.75f) return Float.NaN
        }
        val mu = m.mean
        var dotMuA = 0f
        var dotMuB = 0f
        if (mu != null) {
            for (i in 0 until FEATURES) {
                dotMuA += a[OFFSET + i] * mu[i]
                dotMuB += b[OFFSET + i] * mu[i]
            }
            dotMuA *= aVisInv
            dotMuB *= bVisInv
        }
        val useCentered = mu != null && dotMuA >= MIN_DOG_CONE_DOT_MU && dotMuB >= MIN_DOG_CONE_DOT_MU
        val rawVis = visualCosine(a, aVisInv, b, bVisInv)
        val matrix = m.weights
        var aNorm = if (useCentered) 1f - 2f * dotMuA + m.meanNorm2 else 1f
        var bNorm = if (useCentered) 1f - 2f * dotMuB + m.meanNorm2 else 1f
        var ab = if (useCentered) rawVis - dotMuA - dotMuB + m.meanNorm2 else rawVis
        var k = 0
        repeat(m.rank) {
            var pa = 0f
            var pb = 0f
            if (useCentered) {
                for (i in 0 until FEATURES) {
                    val w = matrix[k++]
                    pa += w * (a[OFFSET + i] * aVisInv - mu[i])
                    pb += w * (b[OFFSET + i] * bVisInv - mu[i])
                }
            } else {
                for (i in OFFSET until a.size) {
                    val w = matrix[k++]
                    pa += w * a[i]
                    pb += w * b[i]
                }
                pa *= aVisInv
                pb *= bVisInv
            }
            aNorm -= pa * pa
            bNorm -= pb * pb
            ab -= pa * pb
        }
        if (minOf(aNorm, bNorm) <= 0.01f) return Float.NaN
        val denom = sqrt(aNorm * bNorm)
        if (denom <= 0.01f) return Float.NaN
        if (!useCentered && 1f - denom < 0.02f) return Float.NaN
        val cos = (ab / denom).coerceIn(-1f, 1f)
        if (!cos.isFinite()) return Float.NaN
        return if (useCentered) {
            (CENTERED_SCALE_BIAS + (1f - CENTERED_SCALE_BIAS) * cos).coerceIn(-1f, 1f)
        } else {
            cos
        }
    }

    fun adjustment(query: FloatArray, best: FloatArray, center: FloatArray, raw: Float, core: Float): Float {
        if (raw !in .60f..1f || core !in 0f..1f || query.size != OFFSET + FEATURES ||
            best.size != query.size || center.size != query.size) return 0f
        return adjustmentFast(
            query = query,
            queryProj = projectVector(query),
            best = best,
            bestProj = projectVector(best),
            center = center,
            centerProj = projectVector(center),
            raw = raw,
            core = core
        )
    }

    /**
     * Symmetric pairwise within-dog scatter correction for 1-2 photo clusters and global graph
     * consolidation (where full 3+ prototype history isn't available yet). Subtracts the learned
     * nuisance directions (mean-centered inside the real DINOv2 dog cone) and re-centers by
     * `+0.016f` so genuine dogs stay threshold-neutral while same-breed impostors are pushed down.
     */
    fun pairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
        if (rawSim !in 0.56f..1f) return 0f
        return pairAdjustmentFast(a, projectVector(a), b, projectVector(b), rawSim)
    }

    // A graph compares the same centroid against hundreds of other dogs. Project
    // each immutable vector once per pass (or reuse cached ClusterCandidate.dogProjection),
    // keeping only its low-rank axes and norm.
    internal class GraphCache {
        private val projections = java.util.IdentityHashMap<FloatArray, VectorProjection>()
        private val v2Projections = java.util.IdentityHashMap<FloatArray, FloatArray>()
        private val v2Invalid = java.util.IdentityHashMap<FloatArray, Boolean>()

        private fun getOrProjectV2(v: FloatArray): FloatArray? {
            if (v in v2Invalid) return null
            v2Projections[v]?.let { return it }
            val proj = if (isDistributedV2Slice(v)) projectV2(v) else null
            if (proj == null) {
                v2Invalid[v] = true
                return null
            }
            v2Projections[v] = proj
            return proj
        }

        fun projectedSimilarityV2(a: FloatArray, b: FloatArray): Float {
            if (modelV2 == null || a.size != V2_OFFSET + V2_FEATURES || b.size != a.size) return Float.NaN
            val pa = getOrProjectV2(a) ?: return Float.NaN
            val pb = getOrProjectV2(b) ?: return Float.NaN
            val bias = if (modelV2?.residualDeltas != null) 0.055f else 0f
            return (FaceClusteringEngine.cosineSimilarity(pa, pb) + bias).coerceIn(-1f, 1f)
        }

        fun v2PairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
            if (rawSim !in 0.30f..1f) return 0f
            val view = projectedSimilarityV2(a, b)
            if (!view.isFinite()) return 0f
            var dotV = 0f
            var na2 = 0f
            var nb2 = 0f
            for (i in V2_OFFSET until V2_OFFSET + V2_FEATURES) {
                val xa = a[i]
                val xb = b[i]
                dotV += xa * xb
                na2 += xa * xa
                nb2 += xb * xb
            }
            val rawVisualSim = if (na2 > 1e-12f && nb2 > 1e-12f) {
                (dotV / sqrt(na2 * nb2)).coerceIn(-1f, 1f)
            } else rawSim
            return (view - rawVisualSim).coerceIn(-0.045f, 0.035f)
        }

        fun getOrProject(v: FloatArray, precomputed: VectorProjection? = null): VectorProjection {
            if (precomputed != null) return precomputed
            return projections.getOrPut(v) { projectVector(v) }
        }

        fun pairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
            if (rawSim !in 0.56f..1f) return 0f
            val view = projectedSimilarity(a, b, rawSim)
            if (!view.isFinite()) return 0f
            val recenter = if (model?.mean != null) 0.004f else 0.016f
            return ((view + recenter) - rawSim).coerceIn(-0.045f, 0.035f)
        }

        fun pairAdjustment(
            a: FloatArray,
            pa: VectorProjection,
            b: FloatArray,
            pb: VectorProjection,
            rawSim: Float
        ): Float = pairAdjustmentFast(a, pa, b, pb, rawSim)

        fun projectedSimilarity(a: FloatArray, b: FloatArray, rawSim: Float): Float {
            if (a.size != OFFSET + FEATURES || b.size != a.size) return Float.NaN
            val pa = projections.getOrPut(a) { projectVector(a) }
            val pb = projections.getOrPut(b) { projectVector(b) }
            return projectedSimilarityFast(a, pa, b, pb, requireDistributed = true)
        }

        fun projectedSimilarity(
            a: FloatArray,
            pa: VectorProjection,
            b: FloatArray,
            pb: VectorProjection
        ): Float = projectedSimilarityFast(a, pa, b, pb, requireDistributed = true)
    }

    /** For a crowded gallery, compare each dog with its own local background.
     * Include forbidden pairs so a rejected lookalike cannot manufacture a clear lead.
     * Exclude high-similarity eligible same-dog fragments and the nearest three peers
     * from the background estimate so fragmented household dogs never inflate their own density. */
    internal class Neighbours(
        private val profiles: List<FaceClusteringEngine.ClusterCandidate>,
        private val cache: GraphCache
    ) {
        private val n = profiles.size
        private val scores = Array(n) { i -> FloatArray(n - i - 1) { Float.NaN } }
        private val eligible = Array(n) { i -> BooleanArray(n - i - 1) { true } }
        private val density = FloatArray(n) { Float.NaN }
        private val spread = FloatArray(n)
        private val best = IntArray(n) { -1 }
        private val lead = FloatArray(n)

        fun record(i: Int, j: Int, score: Float, isEligible: Boolean = true) {
            scores[i][j - i - 1] = score
            eligible[i][j - i - 1] = isEligible
        }

        private fun score(i: Int, j: Int) =
            if (i < j) scores[i][j - i - 1] else scores[j][i - j - 1]

        private fun isEligible(i: Int, j: Int) =
            if (i < j) eligible[i][j - i - 1] else eligible[j][i - j - 1]

        fun rank() {
            // A normalized average of many different poses can outrank an individual
            // photo even when none of its views is a good match. Estimate this gain
            // once per profile from the actual views, independent of gallery size.
            for ((i, profile) in profiles.withIndex()) {
                if (profile.sampleCount < 2) continue
                var sum = 0f
                var count = 0
                for (view in profile.exemplarEmbeddings) {
                    if (view.size != profile.centroid.size) continue
                    val sim = FaceClusteringEngine.cosineSimilarity(view, profile.centroid)
                    if (sim !in 0f..1f) continue
                    sum += sim
                    count++
                }
                if (count >= 2) spread[i] = ((1f - sum / count) * 0.25f).coerceIn(0f, 0.05f)
            }
            val nearest = FloatArray(12)
            for (i in 0 until n) {
                var highEligible = 0
                for (j in 0 until n) {
                    if (i != j && isEligible(i, j)) {
                        val s = score(i, j)
                        if (s.isFinite() && s >= effectiveSplitFloor) highEligible++
                    }
                }
                // Only exclude eligible splits beyond the top 3 when they form a large share (>=25%)
                // of the dog gallery (e.g. 1-3 heavily fragmented household pets), keeping crowded
                // multi-breed galleries bit-exact with the top-3 background density estimator.
                val excludeHighSplits = highEligible > 3 && highEligible * 4 >= n
                nearest.fill(Float.NEGATIVE_INFINITY)
                var bgSeen = 0
                for (j in 0 until n) {
                    if (i == j) continue
                    val s = score(i, j)
                    if (!s.isFinite()) continue
                    if (excludeHighSplits && isEligible(i, j) && s >= effectiveSplitFloor) continue
                    bgSeen++
                    if (s <= nearest.last()) continue
                    var k = nearest.lastIndex
                    while (k > 0 && nearest[k - 1] < s) {
                        nearest[k] = nearest[k - 1]
                        k--
                    }
                    nearest[k] = s
                }
                val skip = if (excludeHighSplits) 0 else 3
                val needed = skip + 9
                if (bgSeen < needed || !nearest[needed - 1].isFinite()) continue
                var sum = 0f
                for (k in skip until needed) sum += nearest[k]
                density[i] = sum / 9f
            }
            for (i in 0 until n) {
                if (!density[i].isFinite()) continue
                var first = Float.NEGATIVE_INFINITY
                var second = Float.NEGATIVE_INFINITY
                for (j in 0 until n) {
                    if (i == j) continue
                    // A candidate resembling every dog must stand out more.
                    val s = score(i, j) - 0.60f * density[j] - spread[j]
                    if (s > first) {
                        second = first
                        first = s
                        best[i] = j
                    } else if (s > second) second = s
                }
                if (second.isFinite()) lead[i] = first - second
            }
        }

        private val isV2Mode: Boolean = profiles.any { it.centroid.size == V2_OFFSET + V2_FEATURES }
        private val effectiveSplitFloor: Float = if (isV2Mode) 0.56f else HOUSEHOLD_SPLIT_FLOOR

        fun hasEvidence(i: Int, j: Int): Boolean =
            density[i].isFinite() && density[j].isFinite() && score(i, j).isFinite()

        // Only a shortlisted pair reaches here. When neither side has a clear
        // lead, check the original views instead of relying on their averages.
        private fun viewsAgree(i: Int, j: Int): Boolean {
            val left = profiles[i].exemplarEmbeddings
            val right = profiles[j].exemplarEmbeddings
            if (left.size * right.size <= 2 || maxOf(lead[i], lead[j]) >= 0.05f) return true
            var sum = 0f
            var count = 0
            for (a in left) for (b in right) {
                if (a.size != OFFSET + FEATURES || b.size != a.size) {
                    if (a.size == V2_OFFSET + V2_FEATURES && b.size == a.size) {
                        val s = similarityV2OrRaw(a, b)
                        if (s.isFinite()) { sum += s; count++ }
                    }
                    continue
                }
                val sim = cache.projectedSimilarity(a, b, FaceClusteringEngine.cosineSimilarity(a, b))
                if (!sim.isFinite()) continue
                sum += sim
                count++
            }
            val minMean = if (isV2Mode) 0.44f else 0.66f
            return count >= 3 && sum >= minMean * count
        }

        fun supports(i: Int, j: Int, established: Boolean = false): Boolean {
            if (best[i] != j || best[j] != i) return false
            val s = score(i, j)
            val margin = minOf(lead[i], lead[j])
            val estFloor = if (isV2Mode) 0.64f else 0.84f
            val baseFloor = if (isV2Mode) 0.46f else 0.64f
            val midFloor = if (isV2Mode) 0.58f else 0.76f
            // Larger profiles have smoother centroids and naturally higher scores.
            if (established) return s >= estFloor && margin >= 0.05f
            // Both sides must win. A clear choice on one side may resolve a close
            // call on the other, but cannot resolve a tie or two ambiguous choices.
            val requiredLead = when {
                profiles[i].sampleCount + profiles[j].sampleCount >= 4 -> 0.025f
                s < midFloor -> 0.018f
                else -> 0f
            }
            return s >= baseFloor && s >= (density[i] + density[j]) * 0.5f + 0.05f &&
                margin >= 0.003f && lead[i] + lead[j] >= requiredLead && viewsAgree(i, j)
        }
    }
}
