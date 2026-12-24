package com.luminagallery.drive.data.repository.ai

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-Android-dependency Permutation-Equivariant 2-Head Set-Transformer (`< 20 KB`)
 * that jointly attends across ALL faces in a photo in `< 1 ms` to estimate `P(Subject)` per face.
 *
 * Loads `/lumina/scene_role_set_transformer_v1.bin` (`"SRS1"` magic header) if present and
 * holdout-approved; gracefully returns `null` when absent so Pass-1/Qwen continues unaffected.
 */
internal object SceneRoleSetTransformer {

    private const val MAGIC = 0x53525331 // "SRS1"
    private const val MAX_FACES = 64
    private const val INV_SQRT_2 = 0.70710678f
    private const val LN_EPS = 1e-5f

    internal class Weights(
        val dIn: Int,
        val dModel: Int,
        val nHeads: Int,
        val dFf: Int,
        val tauHigh: Float,
        val tauLow: Float,
        val inProjW: FloatArray,
        val inProjB: FloatArray,
        val norm1W: FloatArray,
        val norm1B: FloatArray,
        val wqW: FloatArray,
        val wqB: FloatArray,
        val wkW: FloatArray,
        val wkB: FloatArray,
        val wvW: FloatArray,
        val wvB: FloatArray,
        val woW: FloatArray,
        val woB: FloatArray,
        val norm2W: FloatArray,
        val norm2B: FloatArray,
        val ff1W: FloatArray,
        val ff1B: FloatArray,
        val ff2W: FloatArray,
        val ff2B: FloatArray,
        val headW: FloatArray,
        val headB: Float
    )

    private val loadedWeights: Weights? by lazy {
        runCatching {
            val stream = SceneRoleSetTransformer::class.java
                .getResourceAsStream("/lumina/scene_role_set_transformer_v1.bin")
                ?: return@runCatching null
            val bytes = stream.use { it.readBytes() }
            decodeWeights(bytes)
        }.getOrNull()
    }

    val isAvailable: Boolean get() = loadedWeights != null
    val tauHigh: Float get() = loadedWeights?.tauHigh ?: 0.90f
    val tauLow: Float get() = loadedWeights?.tauLow ?: 0.12f

    internal fun decodeWeights(bytes: ByteArray): Weights? {
        if (bytes.size < 28) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.getInt() != MAGIC) return null
        val dIn = buf.getInt()
        val dModel = buf.getInt()
        val nHeads = buf.getInt()
        val dFf = buf.getInt()
        val tauHigh = buf.getFloat()
        val tauLow = buf.getFloat()
        if (dIn <= 0 || dModel <= 0 || nHeads <= 0 || dModel % nHeads != 0 || dFf <= 0) return null
        val expectedFloats = dModel * dIn + dModel +
            dModel * 2 +
            4 * (dModel * dModel + dModel) +
            dModel * 2 +
            dFf * dModel + dFf +
            dModel * dFf + dModel +
            dModel + 1
        if (buf.remaining() < expectedFloats * 4) return null
        fun read(n: Int): FloatArray = FloatArray(n) { buf.getFloat() }
        return Weights(
            dIn = dIn,
            dModel = dModel,
            nHeads = nHeads,
            dFf = dFf,
            tauHigh = tauHigh,
            tauLow = tauLow,
            inProjW = read(dModel * dIn),
            inProjB = read(dModel),
            norm1W = read(dModel),
            norm1B = read(dModel),
            wqW = read(dModel * dModel),
            wqB = read(dModel),
            wkW = read(dModel * dModel),
            wkB = read(dModel),
            wvW = read(dModel * dModel),
            wvB = read(dModel),
            woW = read(dModel * dModel),
            woB = read(dModel),
            norm2W = read(dModel),
            norm2B = read(dModel),
            ff1W = read(dFf * dModel),
            ff1B = read(dFf),
            ff2W = read(dModel * dFf),
            ff2B = read(dModel),
            headW = read(dModel),
            headB = buf.getFloat()
        )
    }

    /**
     * Scores all faces in a photo jointly with permutation-equivariant self-attention.
     * Returns probabilities `[0..1]` aligned with [inputs] order, or `null` if weights absent.
     */
    fun scoreSceneFaces(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        initialDecisions: Map<Int, FaceClusteringEngine.FaceSalienceDecision>
    ): FloatArray? {
        val w = loadedWeights ?: return null
        if (inputs.isEmpty()) return FloatArray(0)
        val n = min(inputs.size, MAX_FACES)
        val features = buildFeatureMatrix(inputs.subList(0, n), initialDecisions, w.dIn)
        val probs = forward(w, features, n)
        if (inputs.size == n) return probs
        return FloatArray(inputs.size) { i -> if (i < n) probs[i] else -1f }
    }

    internal fun buildFeatureMatrix(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        initialDecisions: Map<Int, FaceClusteringEngine.FaceSalienceDecision>,
        dIn: Int
    ): FloatArray {
        val n = inputs.size
        val out = FloatArray(n * dIn)
        var maxRelW = 1e-4f
        var minDepth = Float.POSITIVE_INFINITY
        var maxDepth = Float.NEGATIVE_INFINITY
        var depthCount = 0
        for (inp in inputs) {
            val rw = inp.box.width
            if (rw > maxRelW) maxRelW = rw
            val d = inp.aiDepthScore
            if (d >= 0f && d.isFinite()) {
                if (d < minDepth) minDepth = d
                if (d > maxDepth) maxDepth = d
                depthCount++
            }
        }
        val dSpan = if (depthCount >= 2) max(maxDepth - minDepth, 1e-3f) else 1f
        val logN = ln(1f + n.toFloat()) / 3.5f
        for (i in 0 until n) {
            val inp = inputs[i]
            val off = i * dIn
            val rw = inp.box.width
            val sal = inp.aiSubjectSaliency.let { if (it in 0f..1f) it else 0.5f }
            val dep = inp.aiDepthScore.let { if (it >= 0f && it.isFinite()) it else 0.5f }
            val relDep = if (depthCount >= 2 && inp.aiDepthScore >= 0f && inp.aiDepthScore.isFinite()) {
                ((inp.aiDepthScore - minDepth) / dSpan).coerceIn(0f, 1f)
            } else 0.5f
            val normRaw = if (inp.rawFeatureNorm > 0f) (inp.rawFeatureNorm / 25f).coerceIn(0f, 1.5f) else 0.8f
            val p1 = if (initialDecisions[inp.index]?.tier == FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT) 1f else 0f
            val logPc = ln(1f + max(inp.scenePersonCount, n).toFloat()) / 3.5f
            out[off + 0] = rw
            out[off + 1] = rw / maxRelW
            out[off + 2] = inp.box.centerX
            out[off + 3] = inp.box.centerY
            out[off + 4] = sal
            out[off + 5] = sal // faceOnlySaliency defaults to aiSaliency when unavailable
            out[off + 6] = dep
            out[off + 7] = relDep
            out[off + 8] = inp.matchedPersonHeight.coerceIn(0f, 1.5f)
            out[off + 9] = (inp.sharpnessScore / 30f).coerceIn(0f, 3f)
            out[off + 10] = (inp.absEulerY / 90f).coerceIn(0f, 1.5f)
            out[off + 11] = inp.yoloPersonScore.coerceIn(0f, 1f)
            out[off + 12] = normRaw
            out[off + 13] = logN
            out[off + 14] = logPc
            out[off + 15] = if (inp.hasNoForegroundSubject) 1f else 0f
            out[off + 16] = if (inp.hasLargerNonFaceForegroundPerson) 1f else 0f
            out[off + 17] = p1
        }
        return out
    }

    internal fun forward(w: Weights, x: FloatArray, n: Int): FloatArray {
        val dm = w.dModel
        val dh = dm / w.nHeads
        val scale = 1f / sqrt(dh.toFloat())
        val h = FloatArray(n * dm)
        for (i in 0 until n) {
            linear(w.inProjW, w.inProjB, x, i * w.dIn, h, i * dm, dm, w.dIn)
            val off = i * dm
            for (d in 0 until dm) h[off + d] = gelu(h[off + d])
        }
        val h1 = FloatArray(n * dm)
        val q = FloatArray(n * dm)
        val k = FloatArray(n * dm)
        val v = FloatArray(n * dm)
        for (i in 0 until n) {
            val off = i * dm
            layerNorm(h, off, w.norm1W, w.norm1B, h1, off, dm)
            linear(w.wqW, w.wqB, h1, off, q, off, dm, dm)
            linear(w.wkW, w.wkB, h1, off, k, off, dm, dm)
            linear(w.wvW, w.wvB, h1, off, v, off, dm, dm)
        }
        val ctx = FloatArray(n * dm)
        val scores = FloatArray(n)
        for (head in 0 until w.nHeads) {
            val hOff = head * dh
            for (i in 0 until n) {
                val qi = i * dm + hOff
                var maxS = Float.NEGATIVE_INFINITY
                for (j in 0 until n) {
                    val kj = j * dm + hOff
                    var dot = 0f
                    for (d in 0 until dh) dot += q[qi + d] * k[kj + d]
                    val s = dot * scale
                    scores[j] = s
                    if (s > maxS) maxS = s
                }
                var sum = 0f
                for (j in 0 until n) {
                    val e = exp((scores[j] - maxS).toDouble()).toFloat()
                    scores[j] = e
                    sum += e
                }
                val inv = if (sum > 1e-12f) 1f / sum else 0f
                val ci = i * dm + hOff
                for (j in 0 until n) {
                    val wt = scores[j] * inv
                    val vj = j * dm + hOff
                    for (d in 0 until dh) ctx[ci + d] += wt * v[vj + d]
                }
            }
        }
        val proj = FloatArray(dm)
        val h2 = FloatArray(dm)
        val ff = FloatArray(w.dFf)
        val ffOut = FloatArray(dm)
        val probs = FloatArray(n)
        for (i in 0 until n) {
            val off = i * dm
            linear(w.woW, w.woB, ctx, off, proj, 0, dm, dm)
            for (d in 0 until dm) h[off + d] += proj[d]
            layerNorm(h, off, w.norm2W, w.norm2B, h2, 0, dm)
            linear(w.ff1W, w.ff1B, h2, 0, ff, 0, w.dFf, dm)
            for (d in 0 until w.dFf) ff[d] = gelu(ff[d])
            linear(w.ff2W, w.ff2B, ff, 0, ffOut, 0, dm, w.dFf)
            var logit = w.headB
            for (d in 0 until dm) {
                val hv = h[off + d] + ffOut[d]
                logit += hv * w.headW[d]
            }
            probs[i] = (1.0 / (1.0 + exp((-logit.coerceIn(-20f, 20f)).toDouble()))).toFloat()
        }
        return probs
    }

    private fun linear(
        wt: FloatArray,
        b: FloatArray,
        x: FloatArray,
        xOff: Int,
        y: FloatArray,
        yOff: Int,
        outDim: Int,
        inDim: Int
    ) {
        for (o in 0 until outDim) {
            var acc = b[o]
            val row = o * inDim
            for (i in 0 until inDim) acc += wt[row + i] * x[xOff + i]
            y[yOff + o] = acc
        }
    }

    private fun layerNorm(
        x: FloatArray,
        xOff: Int,
        gamma: FloatArray,
        beta: FloatArray,
        y: FloatArray,
        yOff: Int,
        dim: Int
    ) {
        var mean = 0f
        for (d in 0 until dim) mean += x[xOff + d]
        mean /= dim.toFloat()
        var v = 0f
        for (d in 0 until dim) {
            val diff = x[xOff + d] - mean
            v += diff * diff
        }
        val invStd = 1f / sqrt(v / dim.toFloat() + LN_EPS)
        for (d in 0 until dim) y[yOff + d] = (x[xOff + d] - mean) * invStd * gamma[d] + beta[d]
    }

    private fun gelu(x: Float): Float {
        // Exact PyTorch tanh approximation
        val x3 = x * x * x
        val inner = 0.79788456f * (x + 0.044715f * x3)
        val e = exp((2f * inner.coerceIn(-10f, 10f)).toDouble()).toFloat()
        val tanhVal = (e - 1f) / (e + 1f)
        return 0.5f * x * (1f + tanhVal)
    }
}
