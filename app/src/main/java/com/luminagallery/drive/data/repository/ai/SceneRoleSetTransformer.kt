package com.luminagallery.drive.data.repository.ai

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-Android-dependency Permutation-Equivariant 2-Layer 4-Head Set-Transformer
 * (`"SRS2"`, ~120 KB) that jointly attends across ALL faces in a photo PLUS an explicit
 * Non-Face Foreground Object / Scene Anchor Token in `< 2 ms` on CPU.
 *
 * Loads `/lumina/scene_role_set_transformer_v2.bin` (`0x53525332` `"SRS2"` magic header).
 * ZERO circular Pass-1 `p1` input and ZERO `rmbg_*` inputs!
 */
internal object SceneRoleSetTransformer {

    internal const val MAGIC_SRS2 = 0x53525332 // "SRS2"
    private const val MAX_FACES = 64
    private const val LN_EPS = 1e-5f
    internal const val D_IN_SRS2 = 32

    internal class LayerWeights(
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
        val ff2B: FloatArray
    )

    internal class Weights(
        val nLayers: Int,
        val dIn: Int,
        val dModel: Int,
        val nHeads: Int,
        val dFf: Int,
        val temperature: Float,
        val tauHigh: Float,
        val tauLow: Float,
        val pass1Thresh: Float,
        val featMean: FloatArray,
        val featStd: FloatArray,
        val tokenTypeEmb: FloatArray, // [2 * dModel]: row 0 = face, row 1 = scene/object anchor
        val inProjW: FloatArray,
        val inProjB: FloatArray,
        val layers: List<LayerWeights>,
        val finalNormW: FloatArray,
        val finalNormB: FloatArray,
        val headW: FloatArray,
        val headB: Float
    )

    private val loadedWeights: Weights? by lazy {
        runCatching {
            val stream = SceneRoleSetTransformer::class.java
                .getResourceAsStream("/lumina/scene_role_set_transformer_v2.bin")
                ?: return@runCatching null
            val bytes = stream.use { it.readBytes() }
            decodeWeights(bytes)
        }.getOrNull()
    }

    val isAvailable: Boolean get() = loadedWeights != null
    val tauHigh: Float get() = loadedWeights?.tauHigh ?: 0.92f
    val tauLow: Float get() = loadedWeights?.tauLow ?: 0.10f
    val pass1Thresh: Float get() = loadedWeights?.pass1Thresh ?: 0.50f

    internal fun decodeWeights(bytes: ByteArray): Weights? {
        if (bytes.size < 44) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.getInt() != MAGIC_SRS2) return null
        val nLayers = buf.getInt()
        val dIn = buf.getInt()
        val dModel = buf.getInt()
        val nHeads = buf.getInt()
        val dFf = buf.getInt()
        val temperature = buf.getFloat().coerceAtLeast(0.1f)
        val tauHigh = buf.getFloat()
        val tauLow = buf.getFloat()
        val pass1Thresh = buf.getFloat()
        buf.getInt() // reserved
        if (nLayers <= 0 || dIn <= 0 || dModel <= 0 || nHeads <= 0 || dModel % nHeads != 0 || dFf <= 0) {
            return null
        }
        val layerFloats = 2 * dModel + 4 * (dModel * dModel + dModel) + 2 * dModel +
            (dFf * dModel + dFf) + (dModel * dFf + dModel)
        val totalFloats = 2 * dIn + 2 * dModel + (dModel * dIn + dModel) +
            nLayers * layerFloats + 2 * dModel + (dModel + 1)
        if (buf.remaining() < totalFloats * 4) return null
        fun read(n: Int): FloatArray = FloatArray(n) { buf.getFloat() }
        val featMean = read(dIn)
        val featStd = read(dIn)
        val tokenTypeEmb = read(2 * dModel)
        val inProjW = read(dModel * dIn)
        val inProjB = read(dModel)
        val layers = List(nLayers) {
            LayerWeights(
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
                ff2B = read(dModel)
            )
        }
        val finalNormW = read(dModel)
        val finalNormB = read(dModel)
        val headW = read(dModel)
        val headB = buf.getFloat()
        return Weights(
            nLayers = nLayers,
            dIn = dIn,
            dModel = dModel,
            nHeads = nHeads,
            dFf = dFf,
            temperature = temperature,
            tauHigh = tauHigh,
            tauLow = tauLow,
            pass1Thresh = pass1Thresh,
            featMean = featMean,
            featStd = featStd,
            tokenTypeEmb = tokenTypeEmb,
            inProjW = inProjW,
            inProjB = inProjB,
            layers = layers,
            finalNormW = finalNormW,
            finalNormB = finalNormB,
            headW = headW,
            headB = headB
        )
    }

    /**
     * Scores all faces in a photo jointly with permutation-equivariant self-attention attending
     * to every other face AND the explicit Non-Face Foreground Object / Scene Anchor Token.
     * Returns calibrated probabilities `[0..1]` aligned with [inputs] order, or `null` if absent.
     */
    fun scoreSceneFaces(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        @Suppress("UNUSED_PARAMETER") initialDecisions: Map<Int, FaceClusteringEngine.FaceSalienceDecision> = emptyMap()
    ): FloatArray? {
        val w = loadedWeights ?: return null
        if (inputs.isEmpty()) return FloatArray(0)
        val n = min(inputs.size, MAX_FACES)
        val features = buildFeatureMatrix(inputs.subList(0, n), w.dIn)
        val logits = forwardLogits(w, features, n)
        val invT = 1f / w.temperature
        val probs = FloatArray(inputs.size) { i ->
            if (i < n) sigmoid(logits[i] * invT) else -1f
        }
        return probs
    }

    /**
     * Applies bounded Bayesian log-odds shift from personal-gallery companion prior (`[0..1]`)
     * and stationary burst motion state (`-1 / 0 / +1`) onto a calibrated SRS2 probability.
     */
    fun applyContextPriorShift(
        baseProb: Float,
        knownCompanionPrior: Float,
        burstMotionState: Int
    ): Float {
        if (baseProb !in 0f..1f) return baseProb
        val p = baseProb.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
        var logit = ln(p / (1.0 - p))
        if (knownCompanionPrior > 0f) {
            logit += (knownCompanionPrior.coerceIn(0f, 1f) * 1.10f).toDouble()
        }
        if (burstMotionState > 0) {
            logit += 0.25
        } else if (burstMotionState < 0 && knownCompanionPrior < 0.5f) {
            logit -= 0.45
        }
        return sigmoid(logit.toFloat())
    }

    /**
     * Builds the exact `[nFaces + 1, dIn]` float32 matrix matching
     * `tools/train_scene_role_set_transformer_v2.py` bit-for-bit.
     * Row `nFaces` is the explicit Non-Face Foreground Object / Scene Anchor Token.
     */
    internal fun buildFeatureMatrix(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        dIn: Int = D_IN_SRS2
    ): FloatArray {
        val n = inputs.size
        val out = FloatArray((n + 1) * dIn)
        var maxRelW = 1e-4f
        var maxRelH = 1e-4f
        var minDepth = Float.POSITIVE_INFINITY
        var maxDepth = Float.NEGATIVE_INFINITY
        var depthCount = 0
        var maxScenePc = n
        var domArea = 0f
        var domDepth = -1f
        var maskCov = 0.5f
        var hasNoFg = false
        var hasLargerNf = false
        var focusConf = 0f
        var sPosed = 0f
        var sCandid = 0f
        var sPortrait = 0f
        var sIncidental = 0f
        var sCrowd = 0f
        var sPrinted = 0f
        var zFocusEst = -1f

        for (inp in inputs) {
            if (inp.box.width > maxRelW) maxRelW = inp.box.width
            if (inp.box.height > maxRelH) maxRelH = inp.box.height
            val d = inp.aiDepthScore
            if (d >= 0f && d.isFinite()) {
                if (d < minDepth) minDepth = d
                if (d > maxDepth) maxDepth = d
                depthCount++
                if (inp.depthOffsetFromFocus.isFinite()) {
                    zFocusEst = (d - inp.depthOffsetFromFocus).coerceIn(0f, 1f)
                }
            }
            if (inp.scenePersonCount > maxScenePc) maxScenePc = inp.scenePersonCount
            if (inp.dominantForegroundObjectArea > domArea) {
                domArea = inp.dominantForegroundObjectArea.coerceIn(0f, 1f)
                domDepth = inp.dominantForegroundObjectDepth
            }
            if (inp.maskForegroundFraction in 0f..1f) maskCov = inp.maskForegroundFraction
            if (inp.hasNoForegroundSubject) hasNoFg = true
            if (inp.hasLargerNonFaceForegroundPerson) hasLargerNf = true
            if (inp.focusPlaneConfidence > focusConf) focusConf = inp.focusPlaneConfidence.coerceIn(0f, 1f)
            if (inp.scenePosedGroupProb > sPosed) sPosed = inp.scenePosedGroupProb
            if (inp.sceneCandidGroupProb > sCandid) sCandid = inp.sceneCandidGroupProb
            if (inp.scenePortraitFgProb > sPortrait) sPortrait = inp.scenePortraitFgProb
            if (inp.sceneIncidentalScenicProb > sIncidental) sIncidental = inp.sceneIncidentalScenicProb
            if (inp.sceneDenseCrowdProb > sCrowd) sCrowd = inp.sceneDenseCrowdProb
            if (inp.scenePrintedDepictionProb > sPrinted) sPrinted = inp.scenePrintedDepictionProb
        }
        val dMaxUse = if (depthCount >= 1) maxDepth else 0.5f
        val effSpan = if (depthCount >= 2) max(0.24f, maxDepth - minDepth) else 0.24f
        val logN = ln(1f + n.toFloat()) / 3.5f
        val logPc = ln(1f + maxScenePc.toFloat()) / 3.5f

        for (i in 0 until n) {
            val inp = inputs[i]
            val off = i * dIn
            val rw = inp.box.width.coerceAtLeast(0f)
            val rh = inp.box.height.coerceAtLeast(0f)
            val edgeX = min(inp.box.left, 1f - inp.box.right).coerceAtLeast(0f)
            val aiSal = if (inp.aiSubjectSaliency in 0f..1f) inp.aiSubjectSaliency else 0.5f
            val faceSal = if (inp.faceOnlySaliency in 0f..1f) inp.faceOnlySaliency else aiSal
            val salLc = inp.saliencyLocalContrast.coerceIn(-1f, 1f)
            val aiDepRaw = inp.aiDepthScore
            val aiDep = if (aiDepRaw >= 0f && aiDepRaw.isFinite()) aiDepRaw.coerceIn(0f, 1f) else 0.5f
            val relDep = if (depthCount >= 2 && aiDepRaw >= 0f && aiDepRaw.isFinite()) {
                (1f - (dMaxUse - aiDep) / effSpan).coerceIn(0f, 1f)
            } else 0.5f
            val behindFocus = if (zFocusEst >= 0f && inp.depthOffsetFromFocus.isFinite()) {
                (-inp.depthOffsetFromFocus).coerceIn(0f, 1f)
            } else 0f
            val pmCov = if (inp.personMaskCoverage in 0f..1f) inp.personMaskCoverage else 0.5f
            val rawNorm = if (inp.rawFeatureNorm > 0f) (inp.rawFeatureNorm / 25f).coerceIn(0f, 1.5f) else 0.8f
            val gazeEc = if (inp.cameraEyeContactScore in 0f..1f) inp.cameraEyeContactScore else 0.5f
            val gazeConf = if (inp.gazeConfidence in 0f..1f) inp.gazeConfidence else 0f
            val torsoE = if (inp.torsoEngagementScore in 0f..1f) inp.torsoEngagementScore else 0.5f
            val armsE = if (inp.armsEngagedScore in 0f..1f) inp.armsEngagedScore else 0f
            val patchRm = if (inp.patchFaceRoleMargin.isFinite()) (inp.patchFaceRoleMargin * 10f).coerceIn(-2f, 2f) else 0f
            val patchSc = if (inp.patchSceneContrast.isFinite()) inp.patchSceneContrast.coerceIn(0f, 2f) else 0.5f
            val behindObj = if (domArea >= 0.08f && domDepth >= 0f && aiDepRaw >= 0f && aiDepRaw.isFinite()) {
                (domDepth - aiDep).coerceIn(0f, 1f)
            } else 0f

            out[off + 0] = rw
            out[off + 1] = rw / maxRelW
            out[off + 2] = rh
            out[off + 3] = rh / maxRelH
            out[off + 4] = inp.box.centerX
            out[off + 5] = inp.box.centerY
            out[off + 6] = edgeX
            out[off + 7] = aiSal
            out[off + 8] = faceSal
            out[off + 9] = salLc
            out[off + 10] = aiDep
            out[off + 11] = relDep
            out[off + 12] = behindFocus
            out[off + 13] = focusConf
            out[off + 14] = inp.matchedPersonHeight.coerceIn(0f, 1.5f)
            out[off + 15] = inp.yoloPersonScore.coerceIn(0f, 1f)
            out[off + 16] = pmCov
            out[off + 17] = (inp.sharpnessScore / 30f).coerceIn(0f, 3f)
            out[off + 18] = (inp.edgeAcuityScore / 30f).coerceIn(0f, 3f)
            out[off + 19] = (inp.absEulerY / 90f).coerceIn(0f, 1.5f)
            out[off + 20] = rawNorm
            out[off + 21] = gazeEc
            out[off + 22] = gazeConf
            out[off + 23] = inp.mutualOrFocalGazeScore.coerceIn(0f, 1f)
            out[off + 24] = torsoE
            out[off + 25] = armsE
            out[off + 26] = patchRm
            out[off + 27] = patchSc
            out[off + 28] = logN
            out[off + 29] = logPc
            out[off + 30] = domArea
            out[off + 31] = behindObj
        }

        // Row n: Explicit Non-Face Foreground Object / Scene Anchor Token (type = 1)
        val aOff = n * dIn
        out[aOff + 0] = domArea
        out[aOff + 1] = if (domDepth >= 0f) domDepth.coerceIn(0f, 1f) else 0f
        out[aOff + 2] = maskCov
        out[aOff + 3] = if (hasNoFg) 1f else 0f
        out[aOff + 4] = if (hasLargerNf) 1f else 0f
        out[aOff + 5] = if (zFocusEst >= 0f) zFocusEst else 0.5f
        out[aOff + 6] = focusConf
        out[aOff + 7] = logN
        out[aOff + 8] = logPc
        out[aOff + 9] = sPosed
        out[aOff + 10] = sCandid
        out[aOff + 11] = sPortrait
        out[aOff + 12] = sIncidental
        out[aOff + 13] = sCrowd
        out[aOff + 14] = sPrinted
        return out
    }

    /** Runs full forward pass over `[nFaces + 1, dIn]` raw matrix and returns raw face logits `[nFaces]`. */
    internal fun forwardLogits(w: Weights, rawX: FloatArray, nFaces: Int): FloatArray {
        val total = nFaces + 1
        val dm = w.dModel
        val dh = dm / w.nHeads
        val scale = 1f / sqrt(dh.toFloat())
        val xStd = FloatArray(total * w.dIn)
        for (i in 0 until total) {
            val off = i * w.dIn
            for (d in 0 until w.dIn) {
                xStd[off + d] = ((rawX[off + d] - w.featMean[d]) / w.featStd[d]).coerceIn(-6f, 6f)
            }
        }
        val h = FloatArray(total * dm)
        for (i in 0 until total) {
            val hOff = i * dm
            linear(w.inProjW, w.inProjB, xStd, i * w.dIn, h, hOff, dm, w.dIn)
            val typeRow = if (i == nFaces) dm else 0
            for (d in 0 until dm) {
                h[hOff + d] = gelu(h[hOff + d]) + w.tokenTypeEmb[typeRow + d]
            }
        }

        val h1 = FloatArray(total * dm)
        val q = FloatArray(total * dm)
        val k = FloatArray(total * dm)
        val v = FloatArray(total * dm)
        val ctx = FloatArray(total * dm)
        val scores = FloatArray(total)
        val proj = FloatArray(dm)
        val h2 = FloatArray(dm)
        val ff = FloatArray(w.dFf)
        val ffOut = FloatArray(dm)

        for (layer in w.layers) {
            ctx.fill(0f)
            for (i in 0 until total) {
                val off = i * dm
                layerNorm(h, off, layer.norm1W, layer.norm1B, h1, off, dm)
                linear(layer.wqW, layer.wqB, h1, off, q, off, dm, dm)
                linear(layer.wkW, layer.wkB, h1, off, k, off, dm, dm)
                linear(layer.wvW, layer.wvB, h1, off, v, off, dm, dm)
            }
            for (head in 0 until w.nHeads) {
                val hOff = head * dh
                for (i in 0 until total) {
                    val qi = i * dm + hOff
                    var maxS = Float.NEGATIVE_INFINITY
                    for (j in 0 until total) {
                        val kj = j * dm + hOff
                        var dot = 0f
                        for (d in 0 until dh) dot += q[qi + d] * k[kj + d]
                        val s = dot * scale
                        scores[j] = s
                        if (s > maxS) maxS = s
                    }
                    var sum = 0f
                    for (j in 0 until total) {
                        val e = exp((scores[j] - maxS).toDouble()).toFloat()
                        scores[j] = e
                        sum += e
                    }
                    val inv = if (sum > 1e-12f) 1f / sum else 0f
                    val ci = i * dm + hOff
                    for (j in 0 until total) {
                        val wt = scores[j] * inv
                        val vj = j * dm + hOff
                        for (d in 0 until dh) ctx[ci + d] += wt * v[vj + d]
                    }
                }
            }
            for (i in 0 until total) {
                val off = i * dm
                linear(layer.woW, layer.woB, ctx, off, proj, 0, dm, dm)
                for (d in 0 until dm) h[off + d] += proj[d]
                layerNorm(h, off, layer.norm2W, layer.norm2B, h2, 0, dm)
                linear(layer.ff1W, layer.ff1B, h2, 0, ff, 0, w.dFf, dm)
                for (d in 0 until w.dFf) ff[d] = gelu(ff[d])
                linear(layer.ff2W, layer.ff2B, ff, 0, ffOut, 0, dm, w.dFf)
                for (d in 0 until dm) h[off + d] += ffOut[d]
            }
        }

        val logits = FloatArray(nFaces)
        for (i in 0 until nFaces) {
            val off = i * dm
            layerNorm(h, off, w.finalNormW, w.finalNormB, h2, 0, dm)
            var logit = w.headB
            for (d in 0 until dm) logit += h2[d] * w.headW[d]
            logits[i] = logit
        }
        return logits
    }

    private fun sigmoid(x: Float): Float =
        (1.0 / (1.0 + exp((-x.coerceIn(-20f, 20f)).toDouble()))).toFloat()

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
        // Exact PyTorch tanh approximation matching F.gelu(..., approximate='none') within ~1e-3;
        // use exact erf-based formula for < 1e-5 parity with PyTorch F.gelu!
        val v = x.toDouble() * 0.7071067811865476
        val a = kotlin.math.abs(v)
        val t = 1.0 / (1.0 + 0.3275911 * a)
        val y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a)
        val erf = if (v >= 0.0) y else -y
        return (0.5 * x.toDouble() * (1.0 + erf)).toFloat()
    }
}
