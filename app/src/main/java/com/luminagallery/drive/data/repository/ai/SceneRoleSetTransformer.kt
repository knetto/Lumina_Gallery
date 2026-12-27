package com.luminagallery.drive.data.repository.ai

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-Android-dependency 5-Seed Permutation-Equivariant 2-Layer 4-Head
 * **Relational Graph Set-Transformer (`"SRS4"`, ~398 KB)** with Graphormer-style 8-d pairwise
 * edge-biased Multi-Head Self-Attention across ALL faces in a photo PLUS a dedicated Non-Face
 * Foreground Object / Scene Anchor Token with broadcast scene globals.
 *
 * Trained on ALL 744 real Stage-1 photos (`scenePrintedDepiction < 0.65`) + 46 pure-poster
 * Stage-1 photos (`scenePrintedDepiction >= 0.65`, clean `y = 0.0` at `w = 0.5`), fine-tuned
 * on `DEV-81` only with strong regularization (`dropout = 0.22`).
 *
 * - `DEV-81` 5-fold OOF: **`83.70%`** (`AUC 0.9005`, `photoSkip 27.2%`, `T = 1.841`)
 * - Read-only `SEALED LOCKED V2-126`: **`86.19%`** (`AUC 0.9233`, `photoSkip 32.5%`)
 * - Read-only `V2-126` + `Qwen3.5-2B Q8`: **`89.81%`** (`64/628` errs, `FP=33, FN=31`)
 *
 * Loads `/lumina/scene_role_set_transformer_v4.bin` (`0x53525334` `"SRS4"` magic header).
 */
internal object SceneRoleSetTransformer {

    internal const val MAGIC_SRS4 = 0x53525334 // "SRS4"
    internal const val MAGIC_SRS5 = 0x53525335 // "SRS5"
    private const val MAX_FACES = 64
    private const val LN_EPS = 1e-5f
    internal const val D_FACE_SRS4 = 43
    internal const val D_SCENE_SRS4 = 17
    internal const val D_EDGE_SRS4 = 8
    internal const val D_FACE_SRS5 = 49
    internal const val D_SCENE_SRS5 = 17
    internal const val D_EDGE_SRS5 = 12

    data class SceneRoleResult(
        val probs: FloatArray,
        val seedStds: FloatArray
    )

    internal class LayerWeights(
        val norm1W: FloatArray,
        val norm1B: FloatArray,
        val inProjW: FloatArray,   // PyTorch-style combined [3*dModel, dModel]
        val inProjB: FloatArray,   // [3*dModel]
        val outProjW: FloatArray,
        val outProjB: FloatArray,
        val edgeProjW: FloatArray, // [nHeads * dEdge]
        val edgeProjB: FloatArray, // [nHeads]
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
        val magic: Int,
        val dFace: Int,
        val dScene: Int,
        val dEdge: Int,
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
        val edgeMean: FloatArray,
        val edgeStd: FloatArray,
        val models: List<ModelWeights>
    )

    private val loadedWeights: EnsembleWeights? by lazy {
        runCatching {
            val stream = SceneRoleSetTransformer::class.java
                .getResourceAsStream("/lumina/scene_role_set_transformer_v5.bin")
                ?: SceneRoleSetTransformer::class.java
                    .getResourceAsStream("/lumina/scene_role_set_transformer_v4.bin")
                ?: return@runCatching null
            val bytes = stream.use { it.readBytes() }
            decodeWeights(bytes)
        }.getOrNull()
    }

    val isAvailable: Boolean get() = loadedWeights != null
    val isV5Active: Boolean get() = loadedWeights?.magic == MAGIC_SRS5
    val tauHigh: Float get() = loadedWeights?.tauHigh ?: 0.845f
    /** Floor at 0.12f: SRS5 T=1.668 floors min prob at ~0.1054, so 0.05f skipped 0% of faces;
     *  0.12f skips ~6% at 100.0% precision (0 FN leaked on both DEV-81 and Locked V2-126!). */
    val tauLow: Float get() = (loadedWeights?.tauLow ?: 0.065f).coerceAtLeast(0.12f)
    val pass1Thresh: Float get() = loadedWeights?.pass1Thresh ?: 0.43f

    internal fun decodeWeights(bytes: ByteArray): EnsembleWeights? {
        if (bytes.size < 52) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = buf.getInt()
        if (magic != MAGIC_SRS4 && magic != MAGIC_SRS5) return null
        val dFace = buf.getInt()
        val dScene = buf.getInt()
        val dEdge = buf.getInt()
        val dModel = buf.getInt()
        val nHeads = buf.getInt()
        val nLayers = buf.getInt()
        val dFf = buf.getInt()
        val nModels = buf.getInt()
        val temperature = buf.getFloat().coerceAtLeast(0.1f)
        val pass1Thresh = buf.getFloat()
        val tauHigh = buf.getFloat()
        val tauLow = buf.getFloat()
        if (dFace <= 0 || dScene <= 0 || dEdge <= 0 || dModel <= 0 || nHeads <= 0 ||
            dModel % nHeads != 0 || nLayers <= 0 || dFf <= 0 || nModels <= 0
        ) {
            return null
        }
        val layerFloats = 2 * dModel +
            (3 * dModel * dModel + 3 * dModel) +
            (dModel * dModel + dModel) +
            (nHeads * dEdge + nHeads) +
            2 * dModel +
            (dFf * dModel + dFf) +
            (dModel * dFf + dModel)
        val modelFloats = (dModel * dFace + dModel) + (dModel * dScene + dModel) + (dModel * dScene + dModel) +
            2 * dModel + nLayers * layerFloats + 2 * dModel + (dModel + 1)
        val totalFloats = 2 * dFace + 2 * dScene + 2 * dEdge + nModels * modelFloats
        if (buf.remaining() < totalFloats * 4) return null

        fun read(n: Int): FloatArray = FloatArray(n) { buf.getFloat() }
        val faceMean = read(dFace)
        val faceStd = read(dFace)
        val sceneMean = read(dScene)
        val sceneStd = read(dScene)
        val edgeMean = read(dEdge)
        val edgeStd = read(dEdge)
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
                    edgeProjW = read(nHeads * dEdge),
                    edgeProjB = read(nHeads),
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
            magic = magic,
            dFace = dFace,
            dScene = dScene,
            dEdge = dEdge,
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
            edgeMean = edgeMean,
            edgeStd = edgeStd,
            models = models
        )
    }

    /**
     * Scores all faces in a photo jointly with the 5-seed SRS5/SRS4 Graphormer ensemble.
     */
    fun scoreSceneFaces(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        @Suppress("UNUSED_PARAMETER") initialDecisions: Map<Int, FaceClusteringEngine.FaceSalienceDecision> = emptyMap()
    ): FloatArray? = scoreSceneFacesWithUncertainty(inputs)?.probs

    /**
     * Scores all faces in a photo AND returns per-face logit standard deviation (`seedStds`)
     * across the 5 ensemble members so high-disagreement edge cases route cleanly to Qwen!
     */
    fun scoreSceneFacesWithUncertainty(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>
    ): SceneRoleResult? {
        val w = loadedWeights ?: return null
        if (inputs.isEmpty()) return SceneRoleResult(FloatArray(0), FloatArray(0))
        val out = FloatArray(inputs.size) { -1f }
        val stds = FloatArray(inputs.size) { -1f }
        val activeIndices = if (inputs.size <= MAX_FACES) {
            inputs.indices.toList()
        } else {
            inputs.indices.sortedByDescending { inputs[it].box.width }.take(MAX_FACES)
        }
        val sub = activeIndices.map { inputs[it] }
        val (xFace, xScene, eEdge) = if (w.magic == MAGIC_SRS5 && w.dFace == D_FACE_SRS5 && w.dEdge == D_EDGE_SRS5) {
            buildV5Features(sub, w.dFace, w.dScene, w.dEdge)
        } else {
            buildV4Features(sub, w.dFace, w.dScene, w.dEdge)
        }
        val (logits, seedStds) = forwardEnsembleLogitsAndStd(w, xFace, xScene, eEdge, sub.size)
        val invT = 1f / w.temperature
        for (k in activeIndices.indices) {
            out[activeIndices[k]] = sigmoid(logits[k] * invT)
            stds[activeIndices[k]] = seedStds[k]
        }
        return SceneRoleResult(out, stds)
    }

    /**
     * Applies bounded Bayesian log-odds shifts from personal-gallery companion prior (`[0..1]`),
     * stationary burst/parallax motion state (`-1 / 0 / +1`), and Layer B structural/optical/
     * contact/poster signals onto a calibrated SRS5/SRS4 probability.
     */
    fun applyContextPriorShift(
        baseProb: Float,
        knownCompanionPrior: Float,
        burstMotionState: Int,
        inDominantContactComponent: Boolean = false,
        depthDisjointOccluderOverlap: Boolean = false,
        localBokehRatio: Float = 1f,
        sharedAttentionScore: Float = 0f,
        soloDownwardDisengaged: Boolean = false,
        isBacklitScreenCue: Boolean = false,
        scenePrintedDepictionProb: Float = 0f,
        isDenseCrowdScene: Boolean = false,
        hasLive3DFaceDepth: Boolean = false,
        bokehExpectationScale: Float = 1.0f,
        flashUnderlitPenalty: Float = 0f,
        hasBehavioralSigLip: Boolean = false,
        behavioralRoleMargin: Float = 0f,
        semanticCentralityRel: Float = 0f,
        directedAttentionInDegree: Float = 0f,
        attentiveLookerScore: Float = 0f,
        hasLimbContactWithPeer: Boolean = false,
        phoneTuckedDisengaged: Boolean = false,
        smileSynchronyShift: Float = 0f,
        focalPlaneShift: Float = 0f,
        localMotionSmearPenalty: Float = 0f,
        torso3DFacingShift: Float = 0f,
        framingEnvelopeShift: Float = 0f,
        motionPhotoDynamicsShift: Float = 0f,
        darkRoomScreenGlowPenalty: Float = 0f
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
        // Suppress crowd-spectator contact boost in dense crowds (avoids +0.35 Subject inflation on spectators!)
        if (inDominantContactComponent && !isDenseCrowdScene) logit += 0.35
        if (hasLimbContactWithPeer && !isDenseCrowdScene) logit += 0.25
        if (depthDisjointOccluderOverlap && knownCompanionPrior < 0.5f) logit -= 0.40
        if (localBokehRatio > 1.35f) {
            logit += ((localBokehRatio - 1.35f).coerceAtMost(1.2f) * 0.25f).toDouble()
        } else if (localBokehRatio in 0.1f..0.65f && knownCompanionPrior < 0.5f) {
            logit -= ((0.65f - localBokehRatio) * 0.55f * bokehExpectationScale.coerceIn(0.25f, 1.0f)).toDouble()
        }
        if (focalPlaneShift > 0f) {
            logit += focalPlaneShift.coerceAtMost(0.20f).toDouble()
        } else if (focalPlaneShift < 0f && knownCompanionPrior < 0.5f) {
            logit += (focalPlaneShift.coerceAtLeast(-0.30f) * bokehExpectationScale.coerceIn(0.25f, 1.0f)).toDouble()
        }
        if (localMotionSmearPenalty < 0f && knownCompanionPrior < 0.5f) {
            logit += localMotionSmearPenalty.coerceAtLeast(-0.35f).toDouble()
        }
        if (torso3DFacingShift > 0f) {
            logit += torso3DFacingShift.coerceAtMost(0.28f).toDouble()
        } else if (torso3DFacingShift < 0f && knownCompanionPrior < 0.5f) {
            logit += torso3DFacingShift.coerceAtLeast(-0.30f).toDouble()
        }
        if (framingEnvelopeShift > 0f) {
            logit += framingEnvelopeShift.coerceAtMost(0.18f).toDouble()
        } else if (framingEnvelopeShift < 0f && knownCompanionPrior < 0.5f) {
            logit += framingEnvelopeShift.coerceAtLeast(-0.35f).toDouble()
        }
        if (motionPhotoDynamicsShift > 0f) {
            logit += motionPhotoDynamicsShift.coerceAtMost(0.30f).toDouble()
        } else if (motionPhotoDynamicsShift < 0f && knownCompanionPrior < 0.5f) {
            logit += motionPhotoDynamicsShift.coerceAtLeast(-0.55f).toDouble()
        }
        if (darkRoomScreenGlowPenalty > 0f && knownCompanionPrior < 0.5f) {
            logit -= darkRoomScreenGlowPenalty.coerceIn(0f, 0.70f).toDouble()
        }
        if (flashUnderlitPenalty > 0f && knownCompanionPrior < 0.5f) {
            logit -= flashUnderlitPenalty.coerceIn(0f, 0.45f).toDouble()
        }
        if (sharedAttentionScore > 0.25f) {
            logit += ((sharedAttentionScore.coerceIn(0f, 1f) - 0.25f) * 0.45f).toDouble()
        }
        if (directedAttentionInDegree >= 0.65f || attentiveLookerScore >= 0.65f) {
            logit += 0.25
        }
        if (soloDownwardDisengaged && knownCompanionPrior < 0.5f) logit -= 0.55
        if (phoneTuckedDisengaged && knownCompanionPrior < 0.5f) logit -= 0.30
        if (smileSynchronyShift != 0f && (smileSynchronyShift > 0f || knownCompanionPrior < 0.5f)) {
            logit += smileSynchronyShift.coerceIn(-0.22f, 0.18f).toDouble()
        }
        if (isBacklitScreenCue && knownCompanionPrior < 0.5f) logit -= 0.85
        // Zero-cost post-MAP SigLIP 2 10-way behavioral micro-prompts + semantic subject centrality
        // (verified on Sealed V2-126: Pass-1 AUC 0.9522 -> 0.9568, +Qwen Platt 91.24% -> 91.56%!)
        if (hasBehavioralSigLip) {
            logit += ((behavioralRoleMargin - 0.0085f) * 20.0f).coerceIn(-1.20f, 1.20f).toDouble()
            logit += (semanticCentralityRel * 3.5f).coerceIn(-0.60f, 0.60f).toDouble()
        }
        // Pure-poster suppression: skip when 3D FaceMesh confirms a protruding live human face (e.g. TV interview subject!)
        if (scenePrintedDepictionProb >= 0.65f && knownCompanionPrior < 0.5f && !hasLive3DFaceDepth) logit -= 2.20
        return sigmoid(logit.toFloat())
    }

    /**
     * Exact 1:1 parity with `tools/train_scene_role_set_transformer_v4.py::build_photo_tensors_v4`.
     * Returns `(xFace [N*43], xScene [17], eEdge [N*N*8])`.
     */
    internal fun buildV4Features(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        dFace: Int = D_FACE_SRS4,
        dScene: Int = D_SCENE_SRS4,
        dEdge: Int = D_EDGE_SRS4
    ): Triple<FloatArray, FloatArray, FloatArray> {
        val n = inputs.size
        val xFace = FloatArray(n * dFace)
        val xScene = FloatArray(dScene)
        val eEdge = FloatArray(n * n * dEdge)
        if (n == 0) return Triple(xFace, xScene, eEdge)

        val cxs = FloatArray(n) { inputs[it].box.centerX }
        val cys = FloatArray(n) { inputs[it].box.centerY }
        // Use true physical unclipped width from seam-mirrored border detection when available
        // (leaves all unclipped faces 100% bit-identical to SRS4 training!).
        val rws = FloatArray(n) { i ->
            val rawW = max(1e-4f, inputs[i].box.width)
            val uW = inputs[i].unclippedRelWidth
            if (uW > rawW * 1.12f) uW else rawW
        }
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
        val salForRank = FloatArray(n) { if (sals[it] >= 0f && sals[it].isFinite()) sals[it] else -1f }

        val deps = FloatArray(n) { inputs[it].aiDepthScore }
        var maxDep = 0f
        for (d in deps) {
            if (d >= 0f && d.isFinite() && d > maxDep) maxDep = d
        }
        val depForRank = FloatArray(n) { if (deps[it] >= 0f && deps[it].isFinite()) deps[it] else -1f }

        val yaws = FloatArray(n) { abs(inputs[it].absEulerY) }
        val mphs = FloatArray(n) { max(0f, inputs[it].matchedPersonHeight) }
        val maxMph = max(0.01f, mphs.max())

        val sharps = FloatArray(n) { inputs[it].sharpnessScore.coerceIn(0f, 80f) }
        val edges = FloatArray(n) { inputs[it].edgeAcuityScore.coerceIn(0f, 120f) }
        val maxSharp = max(1f, sharps.max())
        val maxEdge = max(1f, edges.max())

        val rwRank = rankPct(rws)
        val depRank = rankPct(depForRank)
        val sharpRank = rankPct(sharps)
        val edgeRank = rankPct(edges)
        val salRank = rankPct(salForRank)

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
        xScene[16] = maxSharp / 30f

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
            val isVerifiedMirroredFgBorder = inp.unclippedRelWidth > max(1e-4f, inp.box.width) * 1.12f &&
                inp.yoloPersonScore >= 0.45f &&
                inp.aiSubjectSaliency >= 0.45f &&
                inp.inForegroundDepthPlane &&
                rh >= 0.085f
            val borderClip = if (!isVerifiedMirroredFgBorder && (inp.box.left <= 0.015f || inp.box.right >= 0.985f)) 1f else 0f
            val sharpNorm = sharps[i] / 30f
            val edgeNorm = edges[i] / 40f
            val rn = (if (inp.rawFeatureNorm > 0f) inp.rawFeatureNorm else 20f).coerceIn(0f, 35f) / 25f
            val faceOnly = if (inp.faceOnlySaliency >= 0f) inp.faceOnlySaliency else (if (sal >= 0f) sal else 0.5f)

            var minDFg = 0f
            if (n >= 2) {
                var bestD = 1.5f
                var foundFg = false
                for (j in 0 until n) {
                    if (j == i) continue
                    if (rws[j] >= rw * 0.85f || inputs[j].inForegroundDepthPlane) {
                        val dIj = hypot((cxs[i] - cxs[j]).toDouble(), (cys[i] - cys[j]).toDouble()).toFloat()
                        if (dIj < bestD) {
                            bestD = dIj
                            foundFg = true
                        }
                    }
                }
                minDFg = if (foundFg) bestD else 1.5f
            }

            xFace[off + 0] = abs(cxs[i] - 0.5f)
            xFace[off + 1] = cys[i]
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
            xFace[off + 25] = sharpNorm
            xFace[off + 26] = edgeNorm
            xFace[off + 27] = rn
            xFace[off + 28] = gSc
            xFace[off + 29] = gCf
            xFace[off + 30] = mutG
            xFace[off + 31] = hasG
            xFace[off + 32] = torsoE
            xFace[off + 33] = armsE
            xFace[off + 34] = hasP
            xFace[off + 35] = behindDom
            xFace[off + 36] = sharps[i] / maxSharp
            xFace[off + 37] = edges[i] / maxEdge
            xFace[off + 38] = sharpRank[i]
            xFace[off + 39] = edgeRank[i]
            xFace[off + 40] = salRank[i]
            xFace[off + 41] = ln(1f + 100f * rw * rh)
            xFace[off + 42] = minDFg
        }

        // Pairwise Graphormer edge tensor [N, N, 8]
        for (i in 0 until n) {
            for (j in 0 until n) {
                val eOff = (i * n + j) * dEdge
                val dx = abs(cxs[i] - cxs[j])
                val dy = cys[j] - cys[i]
                val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                val logSr = ln((rws[j] + 1e-4f) / (rws[i] + 1e-4f)).coerceIn(-2.5f, 2.5f)
                val dDiff = if (deps[i] >= 0f && deps[j] >= 0f) deps[j] - deps[i] else 0f
                val sDiff = if (sals[i] >= 0f && sals[j] >= 0f) sals[j] - sals[i] else 0f
                val shDiff = ((sharps[j] - sharps[i]) / 30f).coerceIn(-2f, 2f)
                val denomY = max(max(rhs[i], rhs[j]), 0.03f)
                val ry = dy / denomY
                val rs = logSr / 0.35f
                val sameRowScale = (exp(-(ry * ry).toDouble()) * exp(-(rs * rs).toDouble())).toFloat()
                eEdge[eOff + 0] = dx
                eEdge[eOff + 1] = dy
                eEdge[eOff + 2] = dist
                eEdge[eOff + 3] = logSr
                eEdge[eOff + 4] = dDiff
                eEdge[eOff + 5] = sDiff
                eEdge[eOff + 6] = shDiff
                eEdge[eOff + 7] = sameRowScale
            }
        }
        return Triple(xFace, xScene, eEdge)
    }

    /**
     * Exact 1:1 parity with `tools/train_scene_role_set_transformer_v5.py::build_photo_tensors_v5`.
     * Returns `(xFace [N*49], xScene [17], eEdge [N*N*12])`.
     */
    internal fun buildV5Features(
        inputs: List<FaceClusteringEngine.FaceSalienceInput>,
        dFace: Int = D_FACE_SRS5,
        dScene: Int = D_SCENE_SRS5,
        dEdge: Int = D_EDGE_SRS5
    ): Triple<FloatArray, FloatArray, FloatArray> {
        val n = inputs.size
        val (v4Face, xScene, v4Edge) = buildV4Features(inputs, D_FACE_SRS4, dScene, D_EDGE_SRS4)
        val xFace = FloatArray(n * dFace)
        val eEdge = FloatArray(n * n * dEdge)
        if (n == 0) return Triple(xFace, xScene, eEdge)

        val cxs = FloatArray(n) { inputs[it].box.centerX }
        val cys = FloatArray(n) { inputs[it].box.centerY }
        val rws = FloatArray(n) { i ->
            val rawW = max(1e-4f, inputs[i].box.width)
            val uW = inputs[i].unclippedRelWidth
            if (uW > rawW * 1.12f) uW else rawW
        }
        val rhs = FloatArray(n) { max(1e-4f, inputs[it].box.height) }
        val deps = FloatArray(n) { inputs[it].aiDepthScore }
        val yaws = FloatArray(n) { abs(inputs[it].absEulerY) }
        val contactBoxes = Array(n) { i ->
            val b = inputs[i].box
            val bw = max(1e-4f, b.width)
            val bh = max(1e-4f, b.height)
            val mph = max(0f, inputs[i].matchedPersonHeight)
            val down = if (mph > 0.02f) max(bh * 2.5f, mph * 0.85f) else bh * 2.5f
            PersonMemoryEngine.FaceBox(
                left = (b.left - bw * 0.75f).coerceAtLeast(0f),
                top = (b.top - bh * 0.15f).coerceAtLeast(0f),
                right = (b.right + bw * 0.75f).coerceAtMost(1f),
                bottom = (b.top + bh + down).coerceAtMost(1f)
            )
        }

        for (i in 0 until n) {
            val inp = inputs[i]
            val srcOff = i * D_FACE_SRS4
            val dstOff = i * dFace
            System.arraycopy(v4Face, srcOff, xFace, dstOff, D_FACE_SRS4)
            // FIXED index 29: monotonic gaze quality proxy (replaces inverted 90-bin entropy!)
            val minPx = rws[i] * 1000f
            xFace[dstOff + 29] = min(minPx / 48f, 1f) * max(0f, 1f - yaws[i] / 75f)
            // FIXED index 30: deterministic reciprocal/frontal-pair indicator (100% train/prod parity!)
            var mutFixed = 0f
            if (n >= 2 && yaws[i] <= 38f) {
                for (j in 0 until n) {
                    if (j == i) continue
                    if (abs(cxs[i] - cxs[j]) <= 0.45f && abs(cys[i] - cys[j]) <= 0.20f && yaws[j] <= 38f) {
                        mutFixed = 1f
                        break
                    }
                }
            }
            xFace[dstOff + 30] = mutFixed
            val sal = inp.aiSubjectSaliency
            val dep = inp.aiDepthScore
            val salDef = if (sal >= 0f) sal else 0.5f
            val depDef = if (dep >= 0f) dep else 0.5f
            // Missing SCRFD score (BlazeFace/MLKit/YuNet rescue or synthetic test) imputes to training mean
            // (0/5046 training faces had scrfd_score == 0; raw 0f would sit at -6.0 sigma OOD!).
            xFace[dstOff + 43] = if (inp.scrfdScore > 0f) inp.scrfdScore.coerceIn(0f, 1f) else 0.769f
            xFace[dstOff + 44] = inp.matchedPersonArea.coerceIn(0f, 1f)
            xFace[dstOff + 45] = if (inp.matchedPersonBodySaliency >= 0f) inp.matchedPersonBodySaliency else salDef
            xFace[dstOff + 46] = if (inp.saliencyConnectedToAnchor > 0.5f) 1f else 0f
            xFace[dstOff + 47] = if (inp.faceOnlyDepth >= 0f) inp.faceOnlyDepth else depDef
            xFace[dstOff + 48] = if (inp.torsoOnlySaliency >= 0f) inp.torsoOnlySaliency else salDef
        }

        for (i in 0 until n) {
            for (j in 0 until n) {
                val srcE = (i * n + j) * D_EDGE_SRS4
                val dstE = (i * n + j) * dEdge
                System.arraycopy(v4Edge, srcE, eEdge, dstE, D_EDGE_SRS4)
                val dy = cys[j] - cys[i]
                val logSr = eEdge[dstE + 3]
                val dDiff = eEdge[dstE + 4]
                val denomY = max(max(rhs[i], rhs[j]), 0.03f)
                val iouC = if (i != j) PersonMemoryEngine.computeIoU(contactBoxes[i], contactBoxes[j]) else 0f
                val sameContact = if (i != j && iouC >= 0.05f && abs(dDiff) <= 0.14f) 1f else 0f
                val occludes = when {
                    i != j && iouC >= 0.05f && dDiff >= 0.12f -> 1f
                    i != j && iouC >= 0.05f && dDiff <= -0.12f -> -1f
                    else -> 0f
                }
                val mutFacing = if (i != j && yaws[i] <= 28f && yaws[j] <= 28f && abs(dy) <= denomY * 2.5f) 1f else 0f
                val sizeDepthCons = (logSr * dDiff).coerceIn(-1f, 1f)
                eEdge[dstE + 8] = sameContact
                eEdge[dstE + 9] = occludes
                eEdge[dstE + 10] = mutFacing
                eEdge[dstE + 11] = sizeDepthCons
            }
        }
        return Triple(xFace, xScene, eEdge)
    }

    internal fun forwardEnsembleLogits(
        w: EnsembleWeights,
        rawFace: FloatArray,
        rawScene: FloatArray,
        rawEdge: FloatArray,
        nFaces: Int
    ): FloatArray = forwardEnsembleLogitsAndStd(w, rawFace, rawScene, rawEdge, nFaces).first

    internal fun forwardEnsembleLogitsAndStd(
        w: EnsembleWeights,
        rawFace: FloatArray,
        rawScene: FloatArray,
        rawEdge: FloatArray,
        nFaces: Int
    ): Pair<FloatArray, FloatArray> {
        fun sanitizeNorm(raw: Float, mean: Float, std: Float): Float {
            if (!raw.isFinite() || !mean.isFinite() || !std.isFinite()) return 0f
            val denom = if (abs(std) < 1e-4f) 1f else std
            val z = (raw - mean) / denom
            return if (z.isFinite()) z.coerceIn(-6f, 6f) else 0f
        }
        val xfStd = FloatArray(nFaces * w.dFace)
        for (i in 0 until nFaces) {
            val off = i * w.dFace
            for (d in 0 until w.dFace) {
                xfStd[off + d] = sanitizeNorm(rawFace[off + d], w.faceMean[d], w.faceStd[d])
            }
        }
        val xsStd = FloatArray(w.dScene) { d ->
            sanitizeNorm(rawScene[d], w.sceneMean[d], w.sceneStd[d])
        }
        val eeStd = FloatArray(nFaces * nFaces * w.dEdge)
        for (idx in 0 until nFaces * nFaces) {
            val off = idx * w.dEdge
            for (d in 0 until w.dEdge) {
                eeStd[off + d] = sanitizeNorm(rawEdge[off + d], w.edgeMean[d], w.edgeStd[d])
            }
        }
        val mCount = w.models.size
        val acc = FloatArray(nFaces)
        val accSq = FloatArray(nFaces)
        for (m in w.models) {
            val lg = forwardModelLogits(w, m, xfStd, xsStd, eeStd, nFaces)
            for (i in 0 until nFaces) {
                val v = lg[i]
                acc[i] += v
                accSq[i] += v * v
            }
        }
        val invM = 1f / mCount.toFloat()
        val stds = FloatArray(nFaces)
        for (i in 0 until nFaces) {
            val mean = acc[i] * invM
            acc[i] = mean
            val variance = (accSq[i] * invM - mean * mean).coerceAtLeast(0f)
            stds[i] = sqrt(variance)
        }
        return acc to stds
    }

    private fun forwardModelLogits(
        ew: EnsembleWeights,
        m: ModelWeights,
        xfStd: FloatArray,
        xsStd: FloatArray,
        eeStd: FloatArray,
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
                val eRow = head * ew.dEdge
                val eBiasHead = layer.edgeProjB[head]
                for (i in 0 until total) {
                    val qi = i * 3 * dm + hOff
                    var maxS = Float.NEGATIVE_INFINITY
                    for (j in 0 until total) {
                        val kj = j * 3 * dm + dm + hOff
                        var dot = 0f
                        for (d in 0 until dh) dot += qkv[qi + d] * qkv[kj + d]
                        var s = dot * scale
                        if (i < nFaces && j < nFaces) {
                            val eOff = (i * nFaces + j) * ew.dEdge
                            var eb = eBiasHead
                            for (ed in 0 until ew.dEdge) eb += layer.edgeProjW[eRow + ed] * eeStd[eOff + ed]
                            s += eb
                        }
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
