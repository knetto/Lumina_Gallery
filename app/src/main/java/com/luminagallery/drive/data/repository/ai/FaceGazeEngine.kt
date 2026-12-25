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
        val cameraEyeContactScore: Float
    )

    /**
     * Decodes a 90-bin gaze classification logit vector into a continuous angle in degrees via
     * numerically stable softmax expectation: `sum(p[i] * i) * 4 - 180`.
     */
    fun decodeGazeAngleDeg(logits: FloatArray): Float {
        if (logits.isEmpty()) return Float.NaN
        var maxLogit = Float.NEGATIVE_INFINITY
        for (v in logits) {
            if (!v.isFinite()) return Float.NaN
            if (v > maxLogit) maxLogit = v
        }
        if (!maxLogit.isFinite()) return Float.NaN
        var sumExp = 0.0
        var weightedSum = 0.0
        for (i in logits.indices) {
            val e = exp((logits[i] - maxLogit).toDouble())
            sumExp += e
            weightedSum += e * i.toDouble()
        }
        if (sumExp <= 0.0 || !sumExp.isFinite()) return Float.NaN
        return ((weightedSum / sumExp) * BIN_WIDTH_DEG.toDouble() - ANGLE_OFFSET_DEG.toDouble()).toFloat()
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
     * Returns `Pair(cameraEyeContactScore in 0..1, angleOffLensDeg)`.
     */
    fun scoreCameraEyeContact(
        gazeYawDeg: Float,
        gazePitchDeg: Float,
        centerX: Float,
        centerY: Float,
        eyeOpenProb: Float = -1f,
        absHeadYawDeg: Float = Float.NaN
    ): Pair<Float, Float> {
        if (!gazeYawDeg.isFinite() || !gazePitchDeg.isFinite()) return -1f to Float.NaN
        val lensTargetYaw = (centerX - 0.5f) * 36f
        val lensTargetPitch = (centerY - 0.5f) * 24f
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
            val created = OnnxRuntimeSupport.createSessionWithFallback(
                env = env,
                modelPath = file.absolutePath,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                enableXnnpack = true,
                enableNnapi = false,
                isQuantizedInt8 = false,
                hasStaticShape = true,
                minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                enableWebGpu = false,
                context = context,
                modelKey = MODEL_ASSET_NAME,
                enableQnnHtp = false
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
        absHeadYawDeg: Float = Float.NaN
    ): FaceGazeScorer.GazePrediction? {
        if (!box.isValidBox || source.width < 16 || source.height < 16) return null
        val detector = ensureSession() ?: return null
        return try {
            val bounds = FaceGazeScorer.computePaddedSquareCropBounds(box, source.width, source.height)
            val srcRect = Rect(bounds[0], bounds[1], bounds[2], bounds[3])
            val work = inputBuffers ?: InputBuffers().also { inputBuffers = it }
            work.canvas.drawBitmap(source, srcRect, work.dstRect, work.paint)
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
                        ?: (result.get(0).value as? OnnxTensor)
                        ?: return null
                    val pitchTensor = (result.get("pitch").orElse(null) as? OnnxTensor)
                        ?: (if (result.size() > 1) result.get(1).value as? OnnxTensor else null)
                        ?: return null
                    val yawLogits = extractFloatArray(yawTensor) ?: return null
                    val pitchLogits = extractFloatArray(pitchTensor) ?: return null
                    val yawDeg = FaceGazeScorer.decodeGazeAngleDeg(yawLogits)
                    val pitchDeg = FaceGazeScorer.decodeGazeAngleDeg(pitchLogits)
                    if (!yawDeg.isFinite() || !pitchDeg.isFinite()) return null
                    val (score, angleOffLens) = FaceGazeScorer.scoreCameraEyeContact(
                        gazeYawDeg = yawDeg,
                        gazePitchDeg = pitchDeg,
                        centerX = box.centerX,
                        centerY = box.centerY,
                        eyeOpenProb = eyeOpenProb,
                        absHeadYawDeg = absHeadYawDeg
                    )
                    if (!score.isFinite() || score < 0f) return null
                    FaceGazeScorer.GazePrediction(
                        yawDeg = yawDeg,
                        pitchDeg = pitchDeg,
                        angleOffLensDeg = angleOffLens,
                        cameraEyeContactScore = score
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
