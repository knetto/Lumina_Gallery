package com.luminagallery.drive.data.repository.ai

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-Android-dependency 3-Seed Permutation-Equivariant 2-Layer 4-Head
 * Set-Transformer (`"SRS3"`, ~150 KB) that jointly attends across ALL faces in a photo PLUS
 * a dedicated Non-Face Foreground Object / Scene Anchor Token with broadcast scene globals
 * (eliminating `1/(N+1)` anchor dilution on large groups like `group55`).
 *
 * Loads `/lumina/scene_role_set_transformer_v3.bin` (`0x53525333` `"SRS3"` magic header).
 * ZERO circular Pass-1 `p1` input, ZERO `rmbg_*`, and ZERO broken pre-MAPHead patch noise!
 * Mirror-invariant horizontally (`|cx - 0.5|`) and robust to missing gaze/pose via explicit masks.
 */
internal object SceneRoleSetTransformer {

    internal const val MAGIC_SRS3 = 0x53525333 // "SRS3"
    private const val MAX_FACES = 64
    private const val LN_EPS = 1e-5f
    internal const val D_FACE_SRS3 = 36
    internal const val D_SCENE_SRS3 = 16

    internal class LayerWeights(
        val norm1W: FloatArray,
        val norm1B: FloatArray,
        val inProjW: FloatArray, // PyTorch MultiheadAttention combined [3*dModel, dModel]
        val inProjB: FloatArray, // [3*dModel]
        val outProjW: FloatArray,
        val outProjB: FloatArray,
        val norm2W: FloatArray,
        val norm2B: FloatArray,
        val ff1W: FloatArray,
        val ff1B: FloatArray,
        val ff2W: FloatArray,
        val ff2B: FloatArray
    )

    internal class ModelWeights(
        val faceProjW: FloatArray,
        val faceProjB: FloatArray,
        val sceneProjW: FloatArray,
        val sceneProjB: FloatArray,
        val sceneBcastW: FloatArray,
        val sceneBcastB: FloatArray,
        val typeEmb: FloatArray, // [2 * dModel]: row 0 = face, row 1 = scene/object anchor
        val layers: List<LayerWeights>,
        val lnOutW: FloatArray,
        val lnOutB: FloatArray,
        val headW: FloatArray,
        val headB: Float
    )

    internal class EnsembleWeights(
        val dFace: Int,
        val dScene: Int,
        val dModel: Int,
        val nHeads: Int,
        val nLayers: Int,
        val dFf: Int,
        val temperature: Float,
        val pass1Thresh: Float,
        val tauHigh: Float,
        val tauLow: Float,
        val faceMean: FloatArray,
        val faceStd: FloatArray,
        val sceneMean: FloatArray,
        val sceneStd: FloatArray,
        val models: List<ModelWeights>
    )

    private val loadedWeights: EnsembleWeights? by lazy {
        runCatching {
            val stream = SceneRoleSetTransformer::class.java
                .getResourceAsStream("/lumina/scene_role_set_transformer_v3.bin")
                ?: return@runCatching null
            val bytes = stream.use { it.readBytes() }
            decodeWeights(bytes)
        }.getOrNull()
    }

    val isAvailable: Boolean get() = loadedWeights != null
    val tauHigh: Float get() = loadedWeights?.tauHigh ?: 0.90f
    val tauLow: Float get() = loadedWeights?.tauLow ?: 0.12f
    val pass1Thresh: Float get() = loadedWeights?.pass1Thresh ?: 0.50f

    internal fun decodeWeights(bytes: ByteArray): EnsembleWeights? {
        if (bytes.size < 48) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.getInt() != MAGIC_SRS3) return null
        val dFace = buf.getInt()
        val dScene = buf.getInt()
        val dModel = buf.getInt()
        val nHeads = buf.getInt()
        val nLayers = buf.getInt()
        val dFf = buf.getInt()
        val nModels = buf.getInt()
        val temperature = buf.getFloat().coerceAtLeast(0.1f)
        val pass1Thresh = buf.getFloat()
        val tauHigh = buf.getFloat()
        val tauLow = buf.getFloat()
        if (dFace <= 0 || dScene <= 0 || dModel <= 0 || nHeads <= 0 || dModel % nHeads != 0 || nLayers <= 0 || dFf <= 0 || nModels <= 0) {
            return null
        }
        val layerFloats = 2 * dModel + (3 * dModel * dModel + 3 * dModel) + (dModel * dModel + dModel) +
            2 * dModel + (dFf * dModel + dFf) + (dModel * dFf + dModel)
        val modelFloats = (dModel * dFace + dModel) + (dModel * dScene + dModel) + (dModel * dScene + dModel) +
            2 * dModel + nLayers * layerFloats + 2 * dModel + (dModel + 1)
        val totalFloats = 2 * dFace + 2 * dScene + nModels * modelFloats
        if (buf.remaining() < totalFloats * 4) return null

        fun read(n: Int): FloatArray = FloatArray(n) { buf.getFloat() }
        val faceMean = read(dFace)
        val faceStd = read(dFace)
        val sceneMean = read(dScene)
        val sceneStd = read(dScene)
        val models = List(nModels) {
            val faceProjW = read(dModel * dFace)
            val faceProjB = read(dModel)
            val sceneProjW = read(dModel * dScene)
            val sceneProjB = read(dModel)
            val sceneBcastW = read(dModel * dScene)
            val sceneBcastB = read(dModel)
            val typeEmb = read(2 * dModel)
            val layers = List(nLayers) {
                LayerWeights(
                    norm1W = read(dModel),
                    norm1B = read(dModel),
                    inProjW = read(3 * dModel * dModel),
                    inProjB = read(3 * dModel),
                    outProjW = read(dModel * dModel),
                    outProjB = read(dModel),
                    norm2W = read(dModel),
                    norm2B = read(dModel),
                    ff1W = read(dFf * dModel),
                    ff1B = read(dFf),
                    ff2W = read(dModel * dFf),
                    ff2B = read(dModel)
                )
            }
            val lnOutW = read(dModel)
            val lnOutB = read(dModel)
            val headW = read(dModel)
            val headB = buf.getFloat()
            ModelWeights(
                faceProjW = faceProjW,
                faceProjB = faceProjB,
                sceneProjW = sceneProjW,
                sceneProjB = sceneProjB,
                sceneBcastW = sceneBcastW,
                sceneBcastB = sceneBcastB,
                typeEmb = typeEmb,
                layers = layers,
                lnOutW = lnOutW,
                lnOutB = lnOutB,
                headW = headW,
                headB = headB
            )
        }
        return EnsembleWeights(
            dFace = dFace,
            dScene = dScene,
            dModel = dModel,
            nHeads = nHeads,
            nLayers = nLayers,
            dFf = dFf,
            temperature = temperature,
            pass1Thresh = pass1Thresh,
            tauHigh = tauHigh,
            tauLow = tauLow,
            faceMean = faceMean,
            faceStd = faceStd,
            sceneMean = sceneMean,
            sceneStd = sceneStd,
            models = models
        )
    }

    /**
     * Scores all faces in a photo jointly with the 3-seed SRS3 ensemble.
     * Prioritizes the largest `MAX_FACES` faces if a crowd ever exceeds 64 detections.
     */
    fun scoreSceneFaces(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        @Suppress("UNUSED_PARAMETER") initialDecisions: Map<Int, FaceClusteringEngine.FaceSalienceDecision> = emptyMap()
    ): FloatArray? {
        val w = loadedWeights ?: return null
        if (inputs.isEmpty()) return FloatArray(0)
        val out = FloatArray(inputs.size) { -1f }
        val activeIndices = if (inputs.size <= MAX_FACES) {
            inputs.indices.toList()
        } else {
            inputs.indices.sortedByDescending { inputs[it].box.width }.take(MAX_FACES)
        }
        val sub = activeIndices.map { inputs[it] }
        val (xFace, xScene) = buildV3Features(sub, w.dFace, w.dScene)
        val logits = forwardEnsembleLogits(w, xFace, xScene, sub.size)
        val invT = 1f / w.temperature
        for (k in activeIndices.indices) {
            out[activeIndices[k]] = sigmoid(logits[k] * invT)
        }
        return out
    }

    /**
     * Applies bounded Bayesian log-odds shift from personal-gallery companion prior (`[0..1]`)
     * and stationary burst motion state (`-1 / 0 / +1`) onto a calibrated SRS3 probability.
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
     * Exact 1:1 parity with `tools/train_scene_role_set_transformer_v3.py::build_photo_tensors_v3`.
     */
    internal fun buildV3Features(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        dFace: Int = D_FACE_SRS3,
        dScene: Int = D_SCENE_SRS3
    ): Pair<FloatArray, FloatArray> {
        val n = inputs.size
        val xFace = FloatArray(n * dFace)
        val xScene = FloatArray(dScene)
        if (n == 0) return xFace to xScene

        val rws = FloatArray(n) { max(1e-4f, inputs[it].box.width) }
        val rhs = FloatArray(n) { max(1e-4f, inputs[it].box.height) }
        val ars = FloatArray(n) { rws[it] / rhs[it] }
        val sortedRws = rws.sortedArray()
        val sortedArs = ars.sortedArray()
        val maxRw = max(1e-4f, sortedRws[n - 1])
        val maxRh = max(1e-4f, rhs.max())
        val medRw = max(1e-4f, medianSorted(sortedRws))
        val medAr = max(0.1f, medianSorted(sortedArs))
        val meanRw = rws.sum() / n.toFloat()
        val stdRw = if (n >= 2) {
            var acc = 0f
            for (v in rws) {
                val df = v - meanRw
                acc += df * df
            }
            max(0.01f, sqrt(acc / n.toFloat()))
        } else 0.05f

        val sals = FloatArray(n) { inputs[it].aiSubjectSaliency }
        var maxSal = 0.05f
        var hasValidSal = false
        for (s in sals) {
            if (s >= 0f && s.isFinite()) {
                hasValidSal = true
                if (s > maxSal) maxSal = s
            }
        }
        if (!hasValidSal) maxSal = 1f

        val deps = FloatArray(n) { inputs[it].aiDepthScore }
        var maxDep = 0f
        for (d in deps) {
            if (d >= 0f && d.isFinite() && d > maxDep) maxDep = d
        }
        val depForRank = FloatArray(n) { if (deps[it] >= 0f && deps[it].isFinite()) deps[it] else -1f }

        val yaws = FloatArray(n) { abs(inputs[it].absEulerY) }
        val mphs = FloatArray(n) { max(0f, inputs[it].matchedPersonHeight) }
        val maxMph = max(0.01f, mphs.max())

        val rwRank = rankPct(rws)
        val depRank = rankPct(depForRank)

        var domArea = 0f
        var domDepth = -1f
        var focusConf = 0f
        var scenePersons = 0
        var maskCov = 0f
        var hasNoFg = false
        var sPosed = 0f
        var sPortrait = 0f
        var sCandid = 0f
        var sCrowd = 0f
        var sIncid = 0f
        var sPrint = 0f
        var frontalCount = 0
        for (i in 0 until n) {
            val inp = inputs[i]
            if (yaws[i] <= 30f) frontalCount++
            if (inp.scenePersonCount > scenePersons) scenePersons = inp.scenePersonCount
            if (inp.dominantForegroundObjectArea > domArea) {
                domArea = inp.dominantForegroundObjectArea.coerceIn(0f, 1f)
                domDepth = inp.dominantForegroundObjectDepth
            }
            if (inp.focusPlaneConfidence > focusConf) focusConf = inp.focusPlaneConfidence.coerceIn(0f, 1f)
            if (inp.maskForegroundFraction in 0f..1f) maskCov = inp.maskForegroundFraction
            if (inp.hasNoForegroundSubject) hasNoFg = true
            if (inp.scenePosedGroupProb > sPosed) sPosed = inp.scenePosedGroupProb
            if (inp.scenePortraitFgProb > sPortrait) sPortrait = inp.scenePortraitFgProb
            if (inp.sceneCandidGroupProb > sCandid) sCandid = inp.sceneCandidGroupProb
            if (inp.sceneDenseCrowdProb > sCrowd) sCrowd = inp.sceneDenseCrowdProb
            if (inp.sceneIncidentalScenicProb > sIncid) sIncid = inp.sceneIncidentalScenicProb
            if (inp.scenePrintedDepictionProb > sPrint) sPrint = inp.scenePrintedDepictionProb
        }

        xScene[0] = ln(1f + min(n, 24).toFloat())
        xScene[1] = if (n >= 16) 1f else 0f
        xScene[2] = ln(1f + min(max(scenePersons, 0), 30).toFloat())
        xScene[3] = min(5f, n.toFloat() / max(1f, scenePersons.toFloat()))
        xScene[4] = min(1f, medRw / maxRw)
        xScene[5] = frontalCount.toFloat() / n.toFloat()
        xScene[6] = maskCov.coerceIn(0f, 1f)
        xScene[7] = if (hasNoFg) 1f else 0f
        xScene[8] = domArea.coerceIn(0f, 1f)
        xScene[9] = if (domDepth >= 0f) domDepth else 0.5f
        xScene[10] = sPosed
        xScene[11] = sPortrait
        xScene[12] = sCandid
        xScene[13] = sCrowd
        xScene[14] = sIncid
        xScene[15] = sPrint

        for (i in 0 until n) {
            val inp = inputs[i]
            val off = i * dFace
            val rw = rws[i]
            val rh = rhs[i]
            val sal = sals[i]
            val dep = deps[i]
            val hasG = if (inp.gazeConfidence >= 0f || (inp.cameraGazeYawDeg.isFinite() && inp.cameraEyeContactScore >= 0f)) 1f else 0f
            val gSc = if (hasG > 0.5f && inp.cameraEyeContactScore >= 0f) inp.cameraEyeContactScore else 0.5f
            val gCf = if (hasG > 0.5f && inp.gazeConfidence >= 0f) inp.gazeConfidence else 0.5f
            val mutG = if (hasG > 0.5f) inp.mutualOrFocalGazeScore.coerceIn(0f, 1f) else 0f
            val hasP = if (inp.armsEngagedScore >= 0f || (inp.torsoEngagementScore >= 0f && inp.torsoEngagementScore != 0.5f)) 1f else 0f
            val torsoE = if (hasP > 0.5f && inp.torsoEngagementScore >= 0f) inp.torsoEngagementScore else 0.5f
            val armsE = if (hasP > 0.5f && inp.armsEngagedScore >= 0f) inp.armsEngagedScore else 0f
            val behindDom = if (domArea >= 0.12f && domDepth >= 0.55f && dep >= 0f && domDepth >= dep + 0.16f && rw < 0.065f) 1f else 0f
            val borderClip = if (inp.box.left <= 0.015f || inp.box.right >= 0.985f) 1f else 0f
            val sharp = inp.sharpnessScore.coerceIn(0f, 80f) / 30f
            val edgeA = inp.edgeAcuityScore.coerceIn(0f, 120f) / 40f
            val rn = (if (inp.rawFeatureNorm > 0f) inp.rawFeatureNorm else 20f).coerceIn(0f, 35f) / 25f
            val faceOnly = if (inp.faceOnlySaliency >= 0f) inp.faceOnlySaliency else (if (sal >= 0f) sal else 0.5f)

            xFace[off + 0] = abs(inp.box.centerX - 0.5f)
            xFace[off + 1] = inp.box.centerY
            xFace[off + 2] = rw
            xFace[off + 3] = rh
            xFace[off + 4] = rw / maxRw
            xFace[off + 5] = rh / maxRh
            xFace[off + 6] = ((rw - meanRw) / stdRw).coerceIn(-3f, 3f)
            xFace[off + 7] = min(3f, rw / medRw)
            xFace[off + 8] = rwRank[i]
            xFace[off + 9] = min(2.5f, ars[i] / medAr)
            xFace[off + 10] = borderClip
            xFace[off + 11] = if (sal >= 0f) sal else 0.5f
            xFace[off + 12] = if (sal >= 0f) (sal / maxSal) else 0.5f
            xFace[off + 13] = faceOnly
            xFace[off + 14] = inp.saliencyLocalContrast.coerceIn(-1f, 1f)
            xFace[off + 15] = if (dep >= 0f) dep else 0.5f
            xFace[off + 16] = if (dep >= 0f && maxDep > 0f) (dep - maxDep) else 0f
            xFace[off + 17] = depRank[i]
            xFace[off + 18] = if (inp.inForegroundDepthPlane) 1f else 0f
            xFace[off + 19] = if (inp.depthOffsetFromFocus.isFinite()) inp.depthOffsetFromFocus else 0f
            xFace[off + 20] = focusConf
            xFace[off + 21] = max(0f, inp.yoloPersonScore)
            xFace[off + 22] = mphs[i]
            xFace[off + 23] = if (maxMph > 0.02f) mphs[i] / maxMph else 0f
            xFace[off + 24] = min(90f, yaws[i]) / 60f
            xFace[off + 25] = sharp
            xFace[off + 26] = edgeA
            xFace[off + 27] = rn
            xFace[off + 28] = gSc
            xFace[off + 29] = gCf
            xFace[off + 30] = mutG
            xFace[off + 31] = hasG
            xFace[off + 32] = torsoE
            xFace[off + 33] = armsE
            xFace[off + 34] = hasP
            xFace[off + 35] = behindDom
        }
        return xFace to xScene
    }

    internal fun forwardEnsembleLogits(
        w: EnsembleWeights,
        rawFace: FloatArray,
        rawScene: FloatArray,
        nFaces: Int
    ): FloatArray {
        val xfStd = FloatArray(nFaces * w.dFace)
        for (i in 0 until nFaces) {
            val off = i * w.dFace
            for (d in 0 until w.dFace) {
                xfStd[off + d] = ((rawFace[off + d] - w.faceMean[d]) / w.faceStd[d]).coerceIn(-6f, 6f)
            }
        }
        val xsStd = FloatArray(w.dScene) { d ->
            ((rawScene[d] - w.sceneMean[d]) / w.sceneStd[d]).coerceIn(-6f, 6f)
        }
        val acc = FloatArray(nFaces)
        for (m in w.models) {
            val lg = forwardModelLogits(w, m, xfStd, xsStd, nFaces)
            for (i in 0 until nFaces) acc[i] += lg[i]
        }
        val invM = 1f / w.models.size.toFloat()
        for (i in 0 until nFaces) acc[i] *= invM
        return acc
    }

    private fun forwardModelLogits(
        ew: EnsembleWeights,
        m: ModelWeights,
        xfStd: FloatArray,
        xsStd: FloatArray,
        nFaces: Int
    ): FloatArray {
        val total = nFaces + 1
        val dm = ew.dModel
        val dh = dm / ew.nHeads
        val scale = 1f / sqrt(dh.toFloat())
        val sb = FloatArray(dm)
        linear(m.sceneBcastW, m.sceneBcastB, xsStd, 0, sb, 0, dm, ew.dScene)
        val h = FloatArray(total * dm)
        for (i in 0 until nFaces) {
            val hOff = i * dm
            linear(m.faceProjW, m.faceProjB, xfStd, i * ew.dFace, h, hOff, dm, ew.dFace)
            for (d in 0 until dm) h[hOff + d] += sb[d] + m.typeEmb[d]
        }
        // Dedicated anchor token (row nFaces)
        val aOff = nFaces * dm
        linear(m.sceneProjW, m.sceneProjB, xsStd, 0, h, aOff, dm, ew.dScene)
        for (d in 0 until dm) h[aOff + d] += m.typeEmb[dm + d]

        val h1 = FloatArray(total * dm)
        val qkv = FloatArray(total * 3 * dm)
        val ctx = FloatArray(total * dm)
        val scores = FloatArray(total)
        val proj = FloatArray(dm)
        val h2 = FloatArray(dm)
        val ff = FloatArray(ew.dFf)
        val ffOut = FloatArray(dm)

        for (layer in m.layers) {
            ctx.fill(0f)
            for (i in 0 until total) {
                val off = i * dm
                layerNorm(h, off, layer.norm1W, layer.norm1B, h1, off, dm)
                linear(layer.inProjW, layer.inProjB, h1, off, qkv, i * 3 * dm, 3 * dm, dm)
            }
            for (head in 0 until ew.nHeads) {
                val hOff = head * dh
                for (i in 0 until total) {
                    val qi = i * 3 * dm + hOff
                    var maxS = Float.NEGATIVE_INFINITY
                    for (j in 0 until total) {
                        val kj = j * 3 * dm + dm + hOff
                        var dot = 0f
                        for (d in 0 until dh) dot += qkv[qi + d] * qkv[kj + d]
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
                        val vj = j * 3 * dm + 2 * dm + hOff
                        for (d in 0 until dh) ctx[ci + d] += wt * qkv[vj + d]
                    }
                }
            }
            for (i in 0 until total) {
                val off = i * dm
                linear(layer.outProjW, layer.outProjB, ctx, off, proj, 0, dm, dm)
                for (d in 0 until dm) h[off + d] += proj[d]
                layerNorm(h, off, layer.norm2W, layer.norm2B, h2, 0, dm)
                linear(layer.ff1W, layer.ff1B, h2, 0, ff, 0, ew.dFf, dm)
                for (d in 0 until ew.dFf) ff[d] = gelu(ff[d])
                linear(layer.ff2W, layer.ff2B, ff, 0, ffOut, 0, dm, ew.dFf)
                for (d in 0 until dm) h[off + d] += ffOut[d]
            }
        }

        val logits = FloatArray(nFaces)
        for (i in 0 until nFaces) {
            val off = i * dm
            layerNorm(h, off, m.lnOutW, m.lnOutB, h2, 0, dm)
            var logit = m.headB
            for (d in 0 until dm) logit += h2[d] * m.headW[d]
            logits[i] = logit
        }
        return logits
    }

    private fun medianSorted(sorted: FloatArray): Float {
        val m = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[m] else 0.5f * (sorted[m - 1] + sorted[m])
    }

    private fun rankPct(vals: FloatArray): FloatArray {
        val n = vals.size
        if (n <= 1) return FloatArray(n) { 1f }
        val out = FloatArray(n)
        for (i in 0 until n) {
            var lt = 0f
            var eq = -1f
            val v = vals[i]
            for (u in vals) {
                if (u < v) lt += 1f else if (u == v) eq += 1f
            }
            out[i] = (lt + 0.5f * eq) / (n - 1).toFloat()
        }
        return out
    }

    private fun sigmoid(x: Float): Float =
        (1.0 / (1.0 + exp((-x.coerceIn(-20f, 20f)).toDouble()))).toFloat()

    private fun linear(
        wt: FloatArray, b: FloatArray, x: FloatArray, xOff: Int,
        y: FloatArray, yOff: Int, outDim: Int, inDim: Int
    ) {
        for (o in 0 until outDim) {
            var acc = b[o]
            val row = o * inDim
            for (i in 0 until inDim) acc += wt[row + i] * x[xOff + i]
            y[yOff + o] = acc
        }
    }

    private fun layerNorm(
        x: FloatArray, xOff: Int, gamma: FloatArray, beta: FloatArray,
        y: FloatArray, yOff: Int, dim: Int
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
        val v = x.toDouble() * 0.7071067811865476
        val a = abs(v)
        val t = 1.0 / (1.0 + 0.3275911 * a)
        val y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a)
        val erf = if (v >= 0.0) y else -y
        return (0.5 * x.toDouble() * (1.0 + erf)).toFloat()
    }
}
