package com.luminagallery.drive.data.repository.ai

import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Regularized within-dog scatter correction. Stored embeddings stay in their original space. */
internal object DogProfileMetric {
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
        var dot = 0f
        for (i in OFFSET until a.size) dot += a[i] * b[i]
        return (dot * aVisInv * bVisInv).coerceIn(-1f, 1f)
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
        val view = projectCenteredOrRaw(query, best, raw, requireDistributed = false)
        val mean = projectCenteredOrRaw(query, center, core, requireDistributed = false)
        if (!view.isFinite() || !mean.isFinite()) return 0f
        val corrected = view + PetRecognitionEngine.dogProfileAdjustment(view, mean)
        val original = raw + PetRecognitionEngine.dogProfileAdjustment(raw, core)
        return (corrected - original).coerceIn(-.04f, .04f)
    }

    /**
     * Symmetric pairwise within-dog scatter correction for 1-2 photo clusters and global graph
     * consolidation (where full 3+ prototype history isn't available yet). Subtracts the learned
     * nuisance directions (mean-centered inside the real DINOv2 dog cone) and re-centers by
     * `+0.016f` so genuine dogs stay threshold-neutral while same-breed impostors are pushed down.
     */
    fun pairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
        if (rawSim !in 0.56f..1f) return 0f
        val view = projectCenteredOrRaw(a, b, rawSim, requireDistributed = true)
        if (!view.isFinite()) return 0f
        val recenter = if (model?.mean != null) 0.004f else 0.016f
        return ((view + recenter) - rawSim).coerceIn(-0.045f, 0.035f)
    }

    // A graph compares the same centroid against hundreds of other dogs. Project
    // each immutable vector once per pass, keeping only its low-rank axes and norm.
    internal class GraphCache {
        private class Projection(
            val visInv: Float,
            val dotMu: Float,
            val inDogCone: Boolean,
            val rawAxes: FloatArray,
            val rawNorm: Float,
            val centeredAxes: FloatArray?,
            val centeredNorm: Float
        )
        private val projections = java.util.IdentityHashMap<FloatArray, Projection>()
        private val invalid = Projection(0f, 0f, false, FloatArray(0), 0f, null, 0f)

        private fun project(v: FloatArray, m: MetricModel): Projection {
            val visInv = visualInvNorm(v)
            if (visInv <= 0f) return invalid
            for (i in OFFSET until v.size) if (kotlin.math.abs(v[i]) * visInv > 0.75f) return invalid
            val mu = m.mean
            var dotMu = 0f
            if (mu != null) {
                for (i in 0 until FEATURES) dotMu += v[OFFSET + i] * mu[i]
                dotMu *= visInv
            }
            val inCone = mu != null && dotMu >= MIN_DOG_CONE_DOT_MU
            val matrix = m.weights
            var rawNorm = 1f
            var centeredNorm = if (inCone) 1f - 2f * dotMu + m.meanNorm2 else 0f
            var k = 0
            val rawAxes = FloatArray(m.rank)
            val centeredAxes = if (inCone) FloatArray(m.rank) else null
            for (r in 0 until m.rank) {
                var pRaw = 0f
                var pCent = 0f
                if (inCone) {
                    for (i in 0 until FEATURES) {
                        val w = matrix[k++]
                        val u = v[OFFSET + i] * visInv
                        pRaw += w * u
                        pCent += w * (u - mu[i])
                    }
                } else {
                    for (i in OFFSET until v.size) pRaw += matrix[k++] * v[i]
                    pRaw *= visInv
                }
                rawAxes[r] = pRaw
                rawNorm -= pRaw * pRaw
                if (centeredAxes != null) {
                    centeredAxes[r] = pCent
                    centeredNorm -= pCent * pCent
                }
            }
            return Projection(visInv, dotMu, inCone, rawAxes, rawNorm, centeredAxes, centeredNorm)
        }

        fun pairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
            if (rawSim !in 0.56f..1f) return 0f
            val view = projectedSimilarity(a, b, rawSim)
            if (!view.isFinite()) return 0f
            val recenter = if (model?.mean != null) 0.004f else 0.016f
            return ((view + recenter) - rawSim).coerceIn(-0.045f, 0.035f)
        }

        fun projectedSimilarity(a: FloatArray, b: FloatArray, rawSim: Float): Float {
            if (a.size != OFFSET + FEATURES || b.size != a.size) return Float.NaN
            val m = model ?: return Float.NaN
            val pa = projections.getOrPut(a) { project(a, m) }
            val pb = projections.getOrPut(b) { project(b, m) }
            if (pa === invalid || pb === invalid) return Float.NaN
            val rawVis = visualCosine(a, pa.visInv, b, pb.visInv)
            if (pa.inDogCone && pb.inDogCone && pa.centeredAxes != null && pb.centeredAxes != null) {
                if (minOf(pa.centeredNorm, pb.centeredNorm) <= 0.01f) return Float.NaN
                val denom = sqrt(pa.centeredNorm * pb.centeredNorm)
                if (denom <= 0.01f) return Float.NaN
                var ab = rawVis - pa.dotMu - pb.dotMu + m.meanNorm2
                val ca = pa.centeredAxes
                val cb = pb.centeredAxes
                for (i in 0 until m.rank) ab -= ca[i] * cb[i]
                val cos = (ab / denom).coerceIn(-1f, 1f)
                return if (cos.isFinite()) {
                    (CENTERED_SCALE_BIAS + (1f - CENTERED_SCALE_BIAS) * cos).coerceIn(-1f, 1f)
                } else Float.NaN
            }
            if (minOf(pa.rawNorm, pb.rawNorm) <= 0.01f) return Float.NaN
            val denom = sqrt(pa.rawNorm * pb.rawNorm)
            if (denom <= 0.01f || 1f - denom < 0.02f) return Float.NaN
            var ab = rawVis
            for (i in 0 until m.rank) ab -= pa.rawAxes[i] * pb.rawAxes[i]
            return (ab / denom).coerceIn(-1f, 1f)
        }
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
                        if (s.isFinite() && s >= HOUSEHOLD_SPLIT_FLOOR) highEligible++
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
                    if (excludeHighSplits && isEligible(i, j) && s >= HOUSEHOLD_SPLIT_FLOOR) continue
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
                if (a.size != OFFSET + FEATURES || b.size != a.size) continue
                val sim = cache.projectedSimilarity(a, b, FaceClusteringEngine.cosineSimilarity(a, b))
                if (!sim.isFinite()) continue
                sum += sim
                count++
            }
            return count >= 3 && sum >= 0.66f * count
        }

        fun supports(i: Int, j: Int, established: Boolean = false): Boolean {
            if (best[i] != j || best[j] != i) return false
            val s = score(i, j)
            val margin = minOf(lead[i], lead[j])
            // Larger profiles have smoother centroids and naturally higher scores.
            if (established) return s >= 0.84f && margin >= 0.05f
            // Both sides must win. A clear choice on one side may resolve a close
            // call on the other, but cannot resolve a tie or two ambiguous choices.
            val requiredLead = when {
                profiles[i].sampleCount + profiles[j].sampleCount >= 4 -> 0.025f
                s < 0.76f -> 0.018f
                else -> 0f
            }
            return s >= 0.64f && s >= (density[i] + density[j]) * 0.5f + 0.05f &&
                margin >= 0.003f && lead[i] + lead[j] >= requiredLead && viewsAgree(i, j)
        }
    }
}
