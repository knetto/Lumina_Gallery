package com.luminagallery.drive.data.repository.ai

import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Regularized within-dog scatter correction. Stored embeddings stay in their original space. */
internal object DogProfileMetric {
    private const val OFFSET = PetRecognitionEngine.PET_EMBEDDING_DIM
    private const val FEATURES = PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS
    private const val RANK = 64

    private val weights: FloatArray? by lazy {
        runCatching {
            val bytes = ByteArray(RANK * FEATURES * Float.SIZE_BYTES)
            val stream = DogProfileMetric::class.java.getResourceAsStream("/lumina/dog_metric_v1.bin")
                ?: return@runCatching null
            DataInputStream(stream).use { it.readFully(bytes) }
            val floats = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            FloatArray(RANK * FEATURES).also { floats.get(it) }
        }.getOrNull()
    }

    fun adjustment(query: FloatArray, best: FloatArray, center: FloatArray, raw: Float, core: Float): Float {
        if (raw !in .60f..1f || core !in 0f..1f || query.size != OFFSET + FEATURES ||
            best.size != query.size || center.size != query.size) return 0f
        val matrix = weights ?: return 0f
        val qInv = FaceClusteringEngine.computeInvNorm(query)
        val bInv = FaceClusteringEngine.computeInvNorm(best)
        val cInv = FaceClusteringEngine.computeInvNorm(center)
        var qNorm = 1f
        var bNorm = 1f
        var cNorm = 1f
        var qb = raw
        var qc = core
        var k = 0
        repeat(RANK) {
            var q = 0f
            var b = 0f
            var c = 0f
            for (i in OFFSET until query.size) {
                val w = matrix[k++]
                q += w * query[i]
                b += w * best[i]
                c += w * center[i]
            }
            q *= qInv
            b *= bInv
            c *= cInv
            qNorm -= q * q
            bNorm -= b * b
            cNorm -= c * c
            qb -= q * b
            qc -= q * c
        }
        if (minOf(qNorm, bNorm, cNorm) <= .01f) return 0f
        val view = (qb / sqrt(qNorm * bNorm)).coerceIn(-1f, 1f)
        val mean = (qc / sqrt(qNorm * cNorm)).coerceIn(-1f, 1f)
        if (!view.isFinite() || !mean.isFinite()) return 0f
        val corrected = view + PetRecognitionEngine.dogProfileAdjustment(view, mean)
        val original = raw + PetRecognitionEngine.dogProfileAdjustment(raw, core)
        return (corrected - original).coerceIn(-.04f, .04f)
    }

    /**
     * Symmetric pairwise within-dog scatter correction for 1-2 photo clusters and global graph
     * consolidation (where full 3+ prototype history isn't available yet). Subtracts the learned
     * 64 nuisance directions and re-centers by `+0.016f` so genuine dogs stay threshold-neutral
     * while same-breed impostors are pushed down.
     */
    fun pairAdjustment(a: FloatArray, b: FloatArray, rawSim: Float): Float {
        if (rawSim !in 0.56f..1f || a.size != OFFSET + FEATURES || b.size != a.size) return 0f
        val matrix = weights ?: return 0f
        val aInv = FaceClusteringEngine.computeInvNorm(a)
        val bInv = FaceClusteringEngine.computeInvNorm(b)
        if (aInv <= 0f || bInv <= 0f) return 0f
        // Distributed DINOv2 features never place >75% of unit energy in a single slot.
        var aMaxAbs = 0f
        var bMaxAbs = 0f
        for (i in OFFSET until a.size) {
            val av = kotlin.math.abs(a[i])
            if (av > aMaxAbs) aMaxAbs = av
            val bv = kotlin.math.abs(b[i])
            if (bv > bMaxAbs) bMaxAbs = bv
        }
        if (aMaxAbs * aInv > 0.75f || bMaxAbs * bInv > 0.75f) return 0f
        var aNorm = 1f
        var bNorm = 1f
        var ab = rawSim
        var k = 0
        repeat(RANK) {
            var pa = 0f
            var pb = 0f
            for (i in OFFSET until a.size) {
                val w = matrix[k++]
                pa += w * a[i]
                pb += w * b[i]
            }
            pa *= aInv
            pb *= bInv
            aNorm -= pa * pa
            bNorm -= pb * pb
            ab -= pa * pb
        }
        if (minOf(aNorm, bNorm) <= 0.01f) return 0f
        val denom = sqrt(aNorm * bNorm)
        if (denom <= 0.01f || (1f - denom) < 0.02f) return 0f
        val view = (ab / denom).coerceIn(-1f, 1f)
        if (!view.isFinite()) return 0f
        return ((view + 0.016f) - rawSim).coerceIn(-0.045f, 0.035f)
    }
}
