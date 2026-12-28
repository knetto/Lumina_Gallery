package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot

/**
 * Pure-Kotlin eye-gaze decoding and optical-axis camera-lens eye-contact scoring helpers.
 * Kept free of Android/ORT dependencies for deterministic JVM unit testing.
 *
 * Sign conventions (verified empirically):
 * - **MobileOne-S0 Gaze (`scoreCameraEyeContact`)**: negative `gazeYawDeg` = looking viewer's
 *   RIGHT, positive `gazeYawDeg` = looking viewer's LEFT. Thus a face on the right side of the
 *   frame (`centerX > 0.5`) needs positive yaw `≈ +(centerX - 0.5) * 36°` to look into the lens.
 * - **ML Kit / Lumina head pose (`estimateHeadLensEyeContact`)**: opposite horizontal sign —
 *   positive `signedEulerY` = looking viewer's RIGHT, negative `signedEulerY` = looking viewer's
 *   LEFT. Thus a face on the right side needs negative head yaw `≈ -(centerX - 0.5) * 36°`.
 */
internal object FaceGazeScorer {

    const val INPUT_SIZE: Int = 448
    const val NUM_BINS: Int = 90
    const val BIN_WIDTH_DEG: Float = 4f
    const val ANGLE_OFFSET_DEG: Float = 180f

    data class GazePrediction(
        val yawDeg: Float,
        val pitchDeg: Float,
        val angleOffLensDeg: Float,
        val cameraEyeContactScore: Float,
        val gazeConfidence: Float = -1f
    )

    /**
     * Decodes a 90-bin gaze classification logit vector into `(angleDeg, confidence)` where
     * `confidence = 1 - H(p) / ln(N)` (`0` = flat/uncertain, `1` = sharp peak).
     */
    fun decodeGazeAngleWithConfidence(logits: FloatArray): Pair<Float, Float> {
        if (logits.isEmpty()) return Float.NaN to 0f
        var maxLogit = Float.NEGATIVE_INFINITY
        for (v in logits) {
            if (!v.isFinite()) return Float.NaN to 0f
            if (v > maxLogit) maxLogit = v
        }
        if (!maxLogit.isFinite()) return Float.NaN to 0f
        val n = logits.size
        var sumExp = 0.0
        var weightedSum = 0.0
        val exps = DoubleArray(n)
        for (i in 0 until n) {
            val e = exp((logits[i] - maxLogit).toDouble())
            exps[i] = e
            sumExp += e
            weightedSum += e * i.toDouble()
        }
        if (sumExp <= 0.0 || !sumExp.isFinite()) return Float.NaN to 0f
        val inv = 1.0 / sumExp
        var entropy = 0.0
        for (i in 0 until n) {
            val p = exps[i] * inv
            if (p > 1e-12) entropy -= p * kotlin.math.ln(p)
        }
        val maxEnt = kotlin.math.ln(n.toDouble().coerceAtLeast(2.0))
        val confidence = (1.0 - entropy / maxEnt).toFloat().coerceIn(0f, 1f)
        val angle = ((weightedSum * inv) * BIN_WIDTH_DEG.toDouble() - ANGLE_OFFSET_DEG.toDouble()).toFloat()
        return angle to confidence
    }

    /**
     * Decodes a 90-bin gaze classification logit vector into a continuous angle in degrees via
     * numerically stable softmax expectation: `sum(p[i] * i) * 4 - 180`.
     */
    fun decodeGazeAngleDeg(logits: FloatArray): Float = decodeGazeAngleWithConfidence(logits).first

    /**
     * Computes F-formation mutual / focal-object joint attention score `[0..1]`:
     * projects a 2D gaze ray from `box.center` along `-sin(gazeYawDeg)` (since MobileOne-S0
     * reports negative yaw when looking viewer's RIGHT!) and checks alignment toward either a
     * same-plane foreground peer face (e.g., two friends interacting in `atelier_guy`) or a
     * dominant foreground object (e.g., cake, pet, vehicle).
     */
    fun computeMutualOrFocalGazeScore(
        faceIdx: Int,
        box: PersonMemoryEngine.FaceBox,
        gazeYawDeg: Float,
        gazeConfidence: Float,
        allFaces: List<FaceClusteringEngine.FaceSalienceInput>,
        foregroundObjectBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): Float {
        if (!gazeYawDeg.isFinite() || abs(gazeYawDeg) < 8f) return 0f
        val confWeight = if (gazeConfidence in 0f..1f) (0.4f + 0.6f * gazeConfidence) else 0.75f
        // MobileOne-S0 sign convention: negative yaw = looking viewer's RIGHT (+X direction).
        val dirX = -kotlin.math.sin(Math.toRadians(gazeYawDeg.toDouble())).toFloat()
        val cx = box.centerX
        val cy = box.centerY
        var best = 0f
        var convergingForegroundPeers = 0
        for (peer in allFaces) {
            if (peer.index == faceIdx) continue
            if (peer.box.width < 0.025f) continue
            val dx = peer.box.centerX - cx
            val dy = peer.box.centerY - cy
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            if (dist < 0.03f || dist > 0.75f) continue
            // Require gaze ray pointing horizontally toward the peer
            if (dx * dirX <= 0f) continue
            val align = abs(dx) / dist
            val heightGap = abs(dy) / dist
            val rayScore = (align * (1f - heightGap * 0.55f)).coerceIn(0f, 1f)
            if (rayScore < 0.45f) continue
            // Check whether peer gaze is known vs uncomputed (NaN):
            val peerYaw = peer.cameraGazeYawDeg
            val peerGazeKnown = peerYaw.isFinite() && abs(peerYaw) >= 8f
            val peerReciprocal = peerGazeKnown &&
                ((-kotlin.math.sin(Math.toRadians(peerYaw.toDouble())).toFloat()) * (-dx) > 0f)
            if (peer.inForegroundDepthPlane) convergingForegroundPeers++
            val cand = when {
                peerReciprocal -> rayScore * 1.0f * confWeight
                !peerGazeKnown && peer.inForegroundDepthPlane && peer.box.width >= 0.05f ->
                    rayScore * 0.85f * confWeight
                peerGazeKnown && convergingForegroundPeers >= 2 ->
                    rayScore * 0.75f * confWeight
                else -> 0f
            }
            if (cand > best) best = cand
        }
        for (obj in foregroundObjectBoxes) {
            if (!obj.isValidBox) continue
            val dx = obj.centerX - cx
            val dy = obj.centerY - cy
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            if (dist < 0.04f || dist > 0.80f || dx * dirX <= 0f) continue
            val align = abs(dx) / dist
            val cand = (align * 0.80f * confWeight).coerceIn(0f, 1f)
            if (cand > best) best = cand
        }
        return best.coerceIn(0f, 1f)
    }

    /**
     * Computes 2D/3D gaze convergence & peripheral downward-disengagement:
     * - `sharedAttentionScore in 0..1`: high when 2+ foreground faces have `(yaw, pitch)` rays
     *   converging onto a common focal point/object within `0.18` normalized radius (rescues candid
     *   shared-activity groups like painting, watching a cake, or sports!).
     * - `soloDownwardDisengaged`: true when a peripheral face (`!inForegroundDepthPlane || relW < maxRelW * 0.65f`)
     *   looks sharply downward (`gazePitchDeg < -22°`, `gazeConf >= 0.40f`) at a phone/ground while
     *   `>= 2` peers look directly into the lens (`cameraEyeContactScore >= 0.55f`).
     */
    fun computeSharedAttentionAndDisengagement(
        faceIdx: Int,
        box: PersonMemoryEngine.FaceBox,
        gazeYawDeg: Float,
        gazePitchDeg: Float,
        gazeConfidence: Float,
        allFaces: List<FaceClusteringEngine.FaceSalienceInput>,
        foregroundObjectBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): Pair<Float, Boolean> {
        if (!gazeYawDeg.isFinite()) return 0f to false
        val confWeight = if (gazeConfidence in 0f..1f) (0.4f + 0.6f * gazeConfidence) else 0.70f
        val dirX = -kotlin.math.sin(Math.toRadians(gazeYawDeg.toDouble())).toFloat()
        val hasPitch = gazePitchDeg.isFinite()
        val dirY = if (hasPitch) -kotlin.math.sin(Math.toRadians(gazePitchDeg.toDouble())).toFloat() else 0f
        val rayLen = hypot(dirX.toDouble(), dirY.toDouble()).toFloat()

        var bestShared = 0f
        if (rayLen >= 0.14f) {
            val ux = dirX / rayLen
            val uy = dirY / rayLen
            val cx = box.centerX
            val cy = box.centerY
            for (peer in allFaces) {
                if (peer.index == faceIdx) continue
                // Fall back to sign-corrected head pose `-peer.signedEulerY` when MobileOne-S0 gaze
                // was skipped for anchor faces (`NaN`), so shared attention converges across 100% of peers!
                val effectivePeerYaw = when {
                    peer.cameraGazeYawDeg.isFinite() -> peer.cameraGazeYawDeg
                    peer.signedEulerY.isFinite() && abs(peer.signedEulerY) in 10f..75f -> -peer.signedEulerY
                    else -> continue
                }
                val pDx = -kotlin.math.sin(Math.toRadians(effectivePeerYaw.toDouble())).toFloat()
                val pDy = if (peer.cameraGazePitchDeg.isFinite()) {
                    -kotlin.math.sin(Math.toRadians(peer.cameraGazePitchDeg.toDouble())).toFloat()
                } else 0f
                val pLen = hypot(pDx.toDouble(), pDy.toDouble()).toFloat()
                if (pLen < 0.14f) continue
                val vx = pDx / pLen
                val vy = pDy / pLen
                // 2D ray intersection: (cx, cy) + t*(ux, uy) == (px, py) + s*(vx, vy)
                val det = ux * vy - uy * vx
                if (abs(det) < 0.12f) continue
                val wx = peer.box.centerX - cx
                val wy = peer.box.centerY - cy
                val t = (wx * vy - wy * vx) / det
                val s = (wx * uy - wy * ux) / det
                if (t in 0.04f..0.85f && s in 0.04f..0.85f) {
                    val ix = (cx + t * ux).coerceIn(0f, 1f)
                    val iy = (cy + t * uy).coerceIn(0f, 1f)
                    val hitsObject = foregroundObjectBoxes.any { obj ->
                        hypot((obj.centerX - ix).toDouble(), (obj.centerY - iy).toDouble()) <= 0.22
                    }
                    val proximity = (1f - (maxOf(t, s) / 0.90f)).coerceIn(0.25f, 1f)
                    val score = (if (hitsObject) 0.95f else 0.72f) * proximity * confWeight
                    if (score > bestShared) bestShared = score
                }
            }
        }

        val maxRelW = allFaces.maxOfOrNull { it.box.width } ?: box.width
        val selfInput = allFaces.firstOrNull { it.index == faceIdx }
        val isPeripheral = (selfInput != null && !selfInput.inForegroundDepthPlane) ||
            (maxRelW > 0f && box.width < maxRelW * 0.65f)
        val cameraPeers = allFaces.count { it.index != faceIdx && it.cameraEyeContactScore >= 0.55f }
        val soloDownward = hasPitch &&
            isPeripheral &&
            gazePitchDeg < -22f &&
            (gazeConfidence < 0f || gazeConfidence >= 0.40f) &&
            cameraPeers >= 2

        return bestShared.coerceIn(0f, 1f) to soloDownward
    }

    data class DirectedAttentionNode(
        val attentionInDegree: Float = 0f,
        val attentiveLookerScore: Float = 0f,
        val lookingAtForegroundTarget: Boolean = false
    )

    /**
     * Directed 2.5D Attention Graph over 100% of faces (MobileOne-S0 `(yaw, pitch)` falling back
     * smoothly to sign-corrected `(-signedEulerY, eulerX)`):
     * - Credits `attentionInDegree(j)` on focal targets (baby, birthday person, bride, speaker)
     *   even when turned sideways!
     * - Credits `attentiveLookerScore(i)` & `lookingAtForegroundTarget(i)` on parents/friends
     *   looking down at a held child, pet, or cake so they are never misclassified as disengaged!
     */
    fun computeDirectedAttentionGraph(
        allFaces: List<FaceClusteringEngine.FaceSalienceInput>,
        foregroundObjectBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): Map<Int, DirectedAttentionNode> {
        if (allFaces.isEmpty()) return emptyMap()
        val inDeg = HashMap<Int, Float>(allFaces.size)
        val outScore = HashMap<Int, Float>(allFaces.size)
        val hittingTarget = HashSet<Int>(allFaces.size)
        for (src in allFaces) {
            val yaw = when {
                src.cameraGazeYawDeg.isFinite() -> src.cameraGazeYawDeg
                src.signedEulerY.isFinite() && abs(src.signedEulerY) in 8f..75f -> -src.signedEulerY
                else -> Float.NaN
            }
            val pitch = when {
                src.cameraGazePitchDeg.isFinite() -> src.cameraGazePitchDeg
                src.eulerX.isFinite() && abs(src.eulerX) in 8f..60f -> src.eulerX
                else -> 0f
            }
            if (!yaw.isFinite() && abs(pitch) < 10f) continue
            val useYaw = if (yaw.isFinite()) yaw else 0f
            val dirX = -kotlin.math.sin(Math.toRadians(useYaw.toDouble())).toFloat()
            val dirY = -kotlin.math.sin(Math.toRadians(pitch.toDouble())).toFloat()
            val rayLen = hypot(dirX.toDouble(), dirY.toDouble()).toFloat()
            if (rayLen < 0.14f) continue
            val ux = dirX / rayLen
            val uy = dirY / rayLen
            val lookerWeight = if (src.inForegroundDepthPlane || src.aiSubjectSaliency >= 0.50f) 1.0f else 0.55f
            var bestOut = 0f
            for (dst in allFaces) {
                if (dst.index == src.index) continue
                if (src.aiDepthScore in 0f..1f && dst.aiDepthScore in 0f..1f &&
                    abs(src.aiDepthScore - dst.aiDepthScore) > 0.24f
                ) continue
                val wx = dst.box.centerX - src.box.centerX
                val wy = dst.box.centerY - src.box.centerY
                val dist = hypot(wx.toDouble(), wy.toDouble()).toFloat()
                if (dist !in 0.04f..0.85f) continue
                val align = (wx * ux + wy * uy) / dist
                if (align >= 0.78f) {
                    val weight = ((align - 0.72f) / 0.28f).coerceIn(0f, 1f) *
                        (1f - dist * 0.45f).coerceIn(0.4f, 1f)
                    inDeg[dst.index] = (inDeg[dst.index] ?: 0f) + weight * lookerWeight
                    val dstFgWeight = if (dst.inForegroundDepthPlane || dst.aiSubjectSaliency >= 0.50f) 1.0f else 0.45f
                    val o = weight * dstFgWeight
                    if (o > bestOut) bestOut = o
                    if (dstFgWeight >= 0.9f && align >= 0.82f) hittingTarget.add(src.index)
                }
            }
            for (obj in foregroundObjectBoxes) {
                if (!obj.isValidBox) continue
                val wx = obj.centerX - src.box.centerX
                val wy = obj.centerY - src.box.centerY
                val dist = hypot(wx.toDouble(), wy.toDouble()).toFloat()
                if (dist !in 0.04f..0.85f) continue
                val align = (wx * ux + wy * uy) / dist
                if (align >= 0.80f) {
                    val o = ((align - 0.72f) / 0.28f).coerceIn(0f, 1f) * 0.90f
                    if (o > bestOut) bestOut = o
                    hittingTarget.add(src.index)
                }
            }
            if (bestOut > 0f) outScore[src.index] = bestOut.coerceIn(0f, 1f)
        }
        return allFaces.associate { f ->
            f.index to DirectedAttentionNode(
                attentionInDegree = (inDeg[f.index] ?: 0f).coerceIn(0f, 3f),
                attentiveLookerScore = (outScore[f.index] ?: 0f).coerceIn(0f, 1f),
                lookingAtForegroundTarget = f.index in hittingTarget
            )
        }
    }

    /**
     * Computes a padded square pixel crop `[x0, y0, x1, y1]` centered on [box] using `1.20×`
     * (`half = max(w, h) * 0.60`) of the larger face dimension, clamped within image bounds.
     */
    fun computePaddedSquareCropBounds(
        box: PersonMemoryEngine.FaceBox,
        imgW: Int,
        imgH: Int
    ): IntArray {
        val safeW = imgW.coerceAtLeast(2)
        val safeH = imgH.coerceAtLeast(2)
        val cx = box.centerX * safeW
        val cy = box.centerY * safeH
        val half = maxOf(box.width * safeW, box.height * safeH) * 0.60f
        val x0 = (cx - half).toInt().coerceIn(0, (safeW - 2).coerceAtLeast(0))
        val y0 = (cy - half).toInt().coerceIn(0, (safeH - 2).coerceAtLeast(0))
        val x1 = (cx + half).toInt().coerceIn(x0 + 2, safeW)
        val y1 = (cy + half).toInt().coerceIn(y0 + 2, safeH)
        return intArrayOf(x0, y0, x1, y1)
    }

    /**
     * Scores how closely a MobileOne-S0 `(gazeYawDeg, gazePitchDeg)` prediction aligns with the
     * camera lens optical axis for a face positioned at `(centerX, centerY)`.
     * Uses true EXIF `effectiveFocal35mm` horizontal/vertical FOV calibration when available
     * (telephoto 85mm vs ultrawide 14mm) instead of a fixed `36°` approximation.
     * Returns `Pair(cameraEyeContactScore in 0..1, angleOffLensDeg)`.
     */
    fun scoreCameraEyeContact(
        gazeYawDeg: Float,
        gazePitchDeg: Float,
        centerX: Float,
        centerY: Float,
        eyeOpenProb: Float = -1f,
        absHeadYawDeg: Float = Float.NaN,
        effectiveFocal35mm: Float = -1f
    ): Pair<Float, Float> {
        if (!gazeYawDeg.isFinite() || !gazePitchDeg.isFinite()) return -1f to Float.NaN
        val fovScaleX = if (effectiveFocal35mm.isFinite() && effectiveFocal35mm >= 10f) {
            (2.0 * kotlin.math.atan(18.0 / effectiveFocal35mm.toDouble()) * (180.0 / Math.PI))
                .toFloat().coerceIn(18f, 58f)
        } else 36f
        val fovScaleY = fovScaleX * 0.67f
        val lensTargetYaw = (centerX - 0.5f) * fovScaleX
        val lensTargetPitch = (centerY - 0.5f) * fovScaleY
        val angleOffLens = hypot(
            (gazeYawDeg - lensTargetYaw).toDouble(),
            ((gazePitchDeg - lensTargetPitch) * 1.15f).toDouble()
        ).toFloat()
        var score = exp(-((angleOffLens / 28f) * (angleOffLens / 28f)).toDouble())
            .toFloat()
            .coerceIn(0f, 1f)
        if (eyeOpenProb in 0f..0.25f) {
            // Soft blink/closed-eye attenuation (never hard-zero so blinking subjects stay protected)
            score *= 0.65f + 0.35f * (eyeOpenProb / 0.25f)
        }
        if (absHeadYawDeg.isFinite() && absHeadYawDeg >= 36f) {
            val yawCap = when {
                absHeadYawDeg >= 55f -> 0.14f
                absHeadYawDeg >= 45f -> 0.14f + ((55f - absHeadYawDeg) / 10f) * 0.24f
                else -> 0.38f + ((45f - absHeadYawDeg) / 9f) * 0.62f
            }
            if (score > yawCap) score = yawCap
        }
        return score.coerceIn(0f, 1f) to angleOffLens
    }

    /**
     * Layer-1 zero-cost optical-axis camera-lens alignment estimate from 3D head pose.
     * Gently dampened toward neutral `0.5f` because head pose alone cannot observe eye deflection.
     */
    fun estimateHeadLensEyeContact(
        signedEulerY: Float,
        absEulerY: Float,
        eulerX: Float,
        centerX: Float,
        centerY: Float,
        eyeOpenProb: Float = -1f
    ): Float {
        val hasSignedYaw = signedEulerY.isFinite()
        val yawDiff = if (hasSignedYaw) {
            // ML Kit / Lumina signedEulerY: +yaw = viewer's RIGHT, -yaw = viewer's LEFT.
            val lensTargetHeadYaw = -(centerX - 0.5f) * 36f
            abs(signedEulerY - lensTargetHeadYaw)
        } else {
            abs(if (absEulerY.isFinite()) absEulerY else 0f)
        }
        val pitchDiff = if (eulerX.isFinite() && (hasSignedYaw || eulerX != 0f)) {
            abs(eulerX - (centerY - 0.5f) * 24f)
        } else {
            0f
        }
        val ang = hypot(yawDiff.toDouble(), (pitchDiff * 1.15f).toDouble()).toFloat()
        val raw = exp(-((ang / 34f) * (ang / 34f)).toDouble()).toFloat().coerceIn(0f, 1f)
        var score = 0.5f + (raw - 0.5f) * 0.65f
        if (eyeOpenProb in 0f..0.25f) {
            score *= 0.65f + 0.35f * (eyeOpenProb / 0.25f)
        }
        return score.coerceIn(0f, 1f)
    }

    /**
     * Detects when two nearby similar-scale faces BOTH look off-camera in the same horizontal
     * direction (e.g., two tourists posing together for someone else's camera off to the right!).
     * Never triggers on subjects looking inward toward each other or straight into this lens.
     */
    fun hasSharedOffCameraGazeConvergence(
        faceIdx: Int,
        box: PersonMemoryEngine.FaceBox,
        eyeContactScore: Float,
        gazeYawDeg: Float,
        peers: List<FaceClusteringEngine.FaceSalienceInput>
    ): Boolean {
        if (eyeContactScore !in 0f..0.45f || !gazeYawDeg.isFinite() || abs(gazeYawDeg) < 10f) return false
        val w = box.width.coerceAtLeast(1e-4f)
        val cx = box.centerX
        val cy = box.centerY
        for (peer in peers) {
            if (peer.index == faceIdx) continue
            if (peer.cameraEyeContactScore !in 0f..0.45f || !peer.cameraGazeYawDeg.isFinite()) continue
            val ratio = peer.box.width / w
            if (ratio !in 0.55f..1.85f) continue
            val dist = hypot((peer.box.centerX - cx).toDouble(), (peer.box.centerY - cy).toDouble()).toFloat()
            if (dist > 0.30f) continue
            if (peer.cameraGazeYawDeg * gazeYawDeg > 0f && abs(peer.cameraGazeYawDeg - gazeYawDeg) <= 24f) {
                return true
            }
        }
        return false
    }
}

/**
 * Lazy on-device `MobileOne-S0 Gaze` FP16 ONNX estimator (~2.51 MB asset, ~7–8 ms CPU/face).
 * Invoked ONLY on borderline `ROLE_TIEBREAKER` / `SET_CONTEXT_BYSTANDER_VETO` candidates (0 ms on
 * obvious portraits and posed groups).
 */
internal class FaceGazeEngine(private val context: Context) {

    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private val modelsDir: File by lazy { File(context.noBackupFilesDir, "models").apply { mkdirs() } }
    @Volatile private var session: OrtSession? = null
    @Volatile private var inputName: String = "input"
    @Volatile private var unavailable: Boolean = false
    private var inputBuffers: InputBuffers? = null

    private class InputBuffers {
        val bitmap: Bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val canvas: Canvas = Canvas(bitmap)
        val paint: Paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect: Rect = Rect(0, 0, SIZE, SIZE)
        val pixels: IntArray = IntArray(SIZE * SIZE)
        val channelArr: FloatArray = FloatArray(SIZE * SIZE * 3)
        val channels = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
    }

    private fun materializeModelFile(): File? = runCatching {
        val target = File(modelsDir, MODEL_ASSET_NAME)
        val expectedSize = runCatching {
            context.assets.openFd(MODEL_ASSET_NAME).use { it.length }
        }.getOrDefault(-1L)
        if (target.isFile && target.length() > 1_000_000L && (expectedSize <= 0L || target.length() == expectedSize)) {
            return@runCatching target
        }
        val tmp = File(modelsDir, "$MODEL_ASSET_NAME.tmp")
        context.assets.open(MODEL_ASSET_NAME).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        target.takeIf { it.isFile && it.length() > 1_000_000L }
    }.getOrNull()

    private fun ensureSession(): OrtSession? {
        session?.let { return it }
        if (unavailable) return null
        return try {
            val file = materializeModelFile() ?: run {
                unavailable = true
                return null
            }
            val extractProbeVector: (OrtSession) -> FloatArray? = { sess ->
                val pIn = sess.inputNames.firstOrNull() ?: "input"
                val plane = SIZE * SIZE
                val buf = java.nio.ByteBuffer.allocateDirect(plane * 3 * Float.SIZE_BYTES)
                    .order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer()
                val arr = FloatArray(plane * 3) { i -> ((i % 31) - 15) * 0.04f }
                buf.put(arr)
                buf.rewind()
                OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, SIZE.toLong(), SIZE.toLong())).use { tensor ->
                    sess.run(mapOf(pIn to tensor)).use { result ->
                        val yt = (result.get("yaw").orElse(null) as? OnnxTensor)
                            ?: (result.get(0) as? OnnxTensor)
                            ?: return@use null
                        val pt = (result.get("pitch").orElse(null) as? OnnxTensor)
                            ?: (if (result.size() > 1) result.get(1) as? OnnxTensor else null)
                            ?: return@use null
                        val yArr = extractFloatArray(yt) ?: return@use null
                        val pArr = extractFloatArray(pt) ?: return@use null
                        FloatArray(yArr.size + pArr.size).also {
                            yArr.copyInto(it, 0)
                            pArr.copyInto(it, yArr.size)
                        }
                    }
                }
            }
            val created = OnnxRuntimeSupport.createSessionWithFallback(
                env = env,
                modelPath = file.absolutePath,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                enableXnnpack = true,
                enableNnapi = false,
                isQuantizedInt8 = false,
                hasStaticShape = true,
                minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                enableWebGpu = true,
                context = context,
                modelKey = MODEL_ASSET_NAME,
                gpuVerifier = { sess ->
                    OnnxRuntimeSupport.verifySessionParityAgainstCpu(
                        env = env,
                        modelPath = file.absolutePath,
                        gpuSession = sess,
                        extractVector = extractProbeVector,
                        isQuantizedInt8 = false
                    )
                },
                enableQnnHtp = true,
                qnnVerifier = { sess ->
                    OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
                        env = env,
                        modelPath = file.absolutePath,
                        accelSession = sess,
                        extractVector = extractProbeVector,
                        isQuantizedInt8 = false
                    )
                }
            )
            inputName = created.inputNames.firstOrNull() ?: "input"
            session = created
            created
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MobileOne-S0 Gaze OOM — falling back to head-to-lens estimate", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MobileOne-S0 Gaze unavailable — falling back to head-to-lens estimate", e)
            unavailable = true
            null
        }
    }

    @Synchronized
    fun estimateGaze(
        source: Bitmap,
        box: PersonMemoryEngine.FaceBox,
        eyeOpenProb: Float = -1f,
        absHeadYawDeg: Float = Float.NaN,
        effectiveFocal35mm: Float = -1f,
        rollDegrees: Float = 0f
    ): FaceGazeScorer.GazePrediction? {
        if (!box.isValidBox || source.width < 16 || source.height < 16) return null
        val detector = ensureSession() ?: return null
        return try {
            val work = inputBuffers ?: InputBuffers().also { inputBuffers = it }
            val fw = (box.right - box.left) * source.width
            val fh = (box.bottom - box.top) * source.height
            val side = maxOf(fw, fh) * 1.45f
            val cx = ((box.left + box.right) * 0.5f) * source.width
            val cy = ((box.top + box.bottom) * 0.5f) * source.height
            val half = (side * 0.5f).coerceAtLeast(8f)
            val touchesBorder = cx - half < 0f || cy - half < 0f || cx + half > source.width || cy + half > source.height
            val needsRotation = rollDegrees.isFinite() && abs(rollDegrees) >= 12f
            if (needsRotation || touchesBorder) {
                // Keep exact square aspect ratio near borders & upright-align tilted faces so
                // MobileOne-S0 never sees anisotropically stretched or sideways-rotated eyes!
                work.canvas.drawColor(android.graphics.Color.rgb(124, 116, 104))
                val m = android.graphics.Matrix().apply {
                    postTranslate(-cx, -cy)
                    if (needsRotation) postRotate(-rollDegrees)
                    val scale = SIZE.toFloat() / (half * 2f)
                    postScale(scale, scale)
                    postTranslate(SIZE * 0.5f, SIZE * 0.5f)
                }
                work.canvas.drawBitmap(source, m, work.paint)
            } else {
                val bounds = FaceGazeScorer.computePaddedSquareCropBounds(box, source.width, source.height)
                val srcRect = Rect(bounds[0], bounds[1], bounds[2], bounds[3])
                work.canvas.drawBitmap(source, srcRect, work.dstRect, work.paint)
            }
            work.bitmap.getPixels(work.pixels, 0, SIZE, 0, 0, SIZE, SIZE)

            val plane = SIZE * SIZE
            val plane2 = plane * 2
            val inv255 = 1f / 255f
            val pixels = work.pixels
            val arr = work.channelArr
            for (i in pixels.indices) {
                val rgb = pixels[i]
                val r = ((rgb ushr 16) and 0xFF) * inv255
                val g = ((rgb ushr 8) and 0xFF) * inv255
                val b = (rgb and 0xFF) * inv255
                arr[i] = (r - MEAN_R) * INV_STD_R
                arr[i + plane] = (g - MEAN_G) * INV_STD_G
                arr[i + plane2] = (b - MEAN_B) * INV_STD_B
            }
            work.channels.clear()
            work.channels.put(arr)
            work.channels.rewind()

            OnnxTensor.createTensor(env, work.channels, longArrayOf(1L, 3L, SIZE.toLong(), SIZE.toLong())).use { tensor ->
                detector.run(mapOf(inputName to tensor)).use { result ->
                    val yawTensor = (result.get("yaw").orElse(null) as? OnnxTensor)
                        ?: (result.get(0) as? OnnxTensor)
                        ?: return null
                    val pitchTensor = (result.get("pitch").orElse(null) as? OnnxTensor)
                        ?: (if (result.size() > 1) result.get(1) as? OnnxTensor else null)
                        ?: return null
                    val yawLogits = extractFloatArray(yawTensor) ?: return null
                    val pitchLogits = extractFloatArray(pitchTensor) ?: return null
                    val (yawDeg, yawConf) = FaceGazeScorer.decodeGazeAngleWithConfidence(yawLogits)
                    val (pitchDeg, pitchConf) = FaceGazeScorer.decodeGazeAngleWithConfidence(pitchLogits)
                    if (!yawDeg.isFinite() || !pitchDeg.isFinite()) return null
                    val gazeConf = (0.5f * (yawConf + pitchConf)).coerceIn(0f, 1f)
                    val (score, angleOffLens) = FaceGazeScorer.scoreCameraEyeContact(
                        gazeYawDeg = yawDeg,
                        gazePitchDeg = pitchDeg,
                        centerX = box.centerX,
                        centerY = box.centerY,
                        eyeOpenProb = eyeOpenProb,
                        absHeadYawDeg = absHeadYawDeg,
                        effectiveFocal35mm = effectiveFocal35mm
                    )
                    if (!score.isFinite() || score < 0f) return null
                    FaceGazeScorer.GazePrediction(
                        yawDeg = yawDeg,
                        pitchDeg = pitchDeg,
                        angleOffLensDeg = angleOffLens,
                        cameraEyeContactScore = score,
                        gazeConfidence = gazeConf
                    )
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "FaceGaze inference OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "FaceGaze inference error", e)
            null
        }
    }

    private fun extractFloatArray(tensor: OnnxTensor): FloatArray? {
        val fb = tensor.floatBuffer
        val count = fb.remaining()
        if (count < FaceGazeScorer.NUM_BINS) return null
        return FloatArray(count).also { fb.get(it) }
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        OnnxRuntimeSupport.clearActiveModelKey(MODEL_ASSET_NAME)
        unavailable = false
        inputBuffers?.bitmap?.recycle()
        inputBuffers = null
    }

    companion object {
        private const val TAG = "FaceGazeEngine"
        const val MODEL_ASSET_NAME = "face_gaze_mobileone_s0_fp16.onnx"
        private const val SIZE = FaceGazeScorer.INPUT_SIZE
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f
    }
}
