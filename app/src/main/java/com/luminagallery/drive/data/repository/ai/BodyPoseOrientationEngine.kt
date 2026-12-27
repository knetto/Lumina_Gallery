package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.Log
import com.qualcomm.qti.QnnDelegate
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs

/**
 * Pure-Kotlin upper-body / shoulder-orientation scoring helpers for MoveNet SinglePose Lightning
 * INT8 (`pose_movenet_lightning_int8.tflite`). Kept Android/TFLite-free for deterministic JVM tests.
 *
 * Sign convention (verified empirically on real photos & 1,361 benchmark faces):
 * - Anatomical `LEFT_SHOULDER (5)` appears on the viewer's RIGHT when the person faces the camera,
 *   so `signedShoulderSpan = (leftShoulderX - rightShoulderX) / faceWidth` is:
 *     - positive (`+1.2 .. +3.0`): open front-facing shoulders
 *     - near zero (`+0.2 .. +1.0`): sideways / walking past profile
 *     - negative (`< 0.0`): back-turned looking over the shoulder
 */
internal object BodyPoseOrientationScorer {

    const val INPUT_SIZE: Int = 192
    const val NUM_KEYPOINTS: Int = 17
    const val KP_NOSE: Int = 0
    const val KP_LEFT_SHOULDER: Int = 5
    const val KP_RIGHT_SHOULDER: Int = 6
    const val KP_LEFT_ELBOW: Int = 7
    const val KP_RIGHT_ELBOW: Int = 8
    const val KP_LEFT_WRIST: Int = 9
    const val KP_RIGHT_WRIST: Int = 10
    const val KP_LEFT_HIP: Int = 11
    const val KP_RIGHT_HIP: Int = 12

    data class BodyPosePrediction(
        val signedShoulderSpan: Float,
        val shoulderConfidence: Float,
        val torsoEngagementScore: Float,
        val armsEngagedScore: Float = 0f,
        val bodyOrientationToGroup: Float = 0f,
        val posingGestureScore: Float = 0f,
        val phoneTuckedPosture: Float = 0f,
        val headLeanX: Float = 0f,
        val leftWristNorm: Pair<Float, Float>? = null,
        val rightWristNorm: Pair<Float, Float>? = null,
        val shoulderBoxNorm: PersonMemoryEngine.FaceBox? = null,
        val leftShoulderNorm: Pair<Float, Float>? = null,
        val rightShoulderNorm: Pair<Float, Float>? = null
    )

    /**
     * 3D torso/shoulder facing vs. head yaw shift:
     * - Head turned toward a friend (`32..64°`) while shoulders stay square/open to camera (`+0.22f`)
     * - Sideways-walking profile torso with deep shoulder offset and no posing gesture (`-0.24f`)
     */
    fun compute3DTorsoFacingShift(
        pose: BodyPosePrediction?,
        absEulerY: Float,
        leftShoulderDepth: Float,
        rightShoulderDepth: Float
    ): Float {
        if (pose == null || pose.shoulderConfidence < 0.30f) return 0f
        val hasBothDepths = leftShoulderDepth in 0f..1f && rightShoulderDepth in 0f..1f
        val shDepthDiff = if (hasBothDepths) abs(leftShoulderDepth - rightShoulderDepth) else -1f
        if (absEulerY in 32f..64f && pose.signedShoulderSpan >= 1.15f && (!hasBothDepths || shDepthDiff <= 0.14f)) {
            return 0.22f
        }
        if (pose.shoulderConfidence >= 0.32f &&
            abs(pose.signedShoulderSpan) <= 0.45f &&
            hasBothDepths &&
            shDepthDiff >= 0.16f &&
            pose.armsEngagedScore < 0.25f &&
            pose.posingGestureScore < 0.25f
        ) {
            return -0.24f
        }
        return 0f
    }

    data class LimbContactMetrics(
        val hasLimbContactWithPeer: Boolean = false,
        val inwardLeanPairCount: Int = 0
    )

    /**
     * Detects genuine physical arm-around-shoulder / hug / carrying contact (wrist inside a
     * depth-compatible peer's expanded upper-torso/shoulder box) and inward head-lean convergence
     * between adjacent peers — far more specific than raw dilated mask overlap in crowds!
     */
    fun computeLimbContactAndLeanPairs(
        poses: Map<Int, BodyPosePrediction>,
        faceCentersX: Map<Int, Float>,
        faceDepths: Map<Int, Float>
    ): Map<Int, LimbContactMetrics> {
        if (poses.size < 2) return emptyMap()
        val contact = HashSet<Int>()
        val leanCounts = HashMap<Int, Int>()
        val keys = poses.keys.toList()
        for (idxA in keys.indices) {
            val i = keys[idxA]
            val pi = poses[i] ?: continue
            val di = faceDepths[i] ?: -1f
            val cxi = faceCentersX[i] ?: continue
            for (idxB in keys.indices) {
                if (idxA == idxB) continue
                val j = keys[idxB]
                val pj = poses[j] ?: continue
                val dj = faceDepths[j] ?: -1f
                if (di in 0f..1f && dj in 0f..1f && abs(di - dj) > 0.16f) continue
                val shBoxJ = pj.shoulderBoxNorm
                if (shBoxJ != null && shBoxJ.isValidBox) {
                    val padX = shBoxJ.width * 0.18f
                    val padY = shBoxJ.height * 0.25f
                    val wL = pi.leftWristNorm
                    val wR = pi.rightWristNorm
                    val lHit = wL != null && wL.first in (shBoxJ.left - padX)..(shBoxJ.right + padX) &&
                        wL.second in (shBoxJ.top - padY)..(shBoxJ.bottom + padY)
                    val rHit = wR != null && wR.first in (shBoxJ.left - padX)..(shBoxJ.right + padX) &&
                        wR.second in (shBoxJ.top - padY)..(shBoxJ.bottom + padY)
                    if (lHit || rHit) {
                        contact.add(i)
                        contact.add(j)
                    }
                }
                if (idxB > idxA) {
                    val cxj = faceCentersX[j] ?: continue
                    val dist = abs(cxj - cxi)
                    val sameDepthPlane = !(di in 0f..1f && dj in 0f..1f && abs(di - dj) > 0.10f)
                    if (sameDepthPlane && dist in 0.05f..0.28f) {
                        val signIJ = if (cxj > cxi) 1f else -1f
                        if (pi.headLeanX * signIJ > 0.32f && pj.headLeanX * (-signIJ) > 0.32f) {
                            leanCounts[i] = (leanCounts[i] ?: 0) + 1
                            leanCounts[j] = (leanCounts[j] ?: 0) + 1
                        }
                    }
                }
            }
        }
        return keys.associateWith { id ->
            LimbContactMetrics(
                hasLimbContactWithPeer = id in contact,
                inwardLeanPairCount = leanCounts[id] ?: 0
            )
        }
    }

    data class SquareCropSpec(
        val x0: Int,
        val y0: Int,
        val x1: Int,
        val y1: Int,
        val side: Int,
        val padLeft: Int,
        val padTop: Int
    )

    /**
     * Computes a centered square letterbox pixel crop focused on the face + upper torso / shoulders
     * so MoveNet's `192×192` input preserves maximum shoulder resolution.
     */
    fun computeUpperBodyCrop(
        faceBox: PersonMemoryEngine.FaceBox,
        personBox: PersonMemoryEngine.FaceBox?,
        imgW: Int,
        imgH: Int
    ): SquareCropSpec {
        val safeW = imgW.coerceAtLeast(4)
        val safeH = imgH.coerceAtLeast(4)
        val fw = faceBox.width.coerceAtLeast(1e-4f)
        val fh = faceBox.height.coerceAtLeast(1e-4f)
        val fcx = faceBox.centerX

        val cl: Float
        val cr: Float
        val ct: Float
        val cb: Float
        if (personBox != null && personBox.isValidBox) {
            val pw = personBox.width.coerceAtLeast(1e-4f)
            val ph = personBox.height.coerceAtLeast(1e-4f)
            cl = minOf(faceBox.left - fw * 0.8f, personBox.left - pw * 0.12f)
            cr = maxOf(faceBox.right + fw * 0.8f, personBox.right + pw * 0.12f)
            ct = minOf(faceBox.top - fh * 0.45f, personBox.top - ph * 0.05f)
            cb = minOf(personBox.bottom + ph * 0.08f, faceBox.bottom + fh * 4.2f)
        } else {
            cl = fcx - fw * 2.2f
            cr = fcx + fw * 2.2f
            ct = faceBox.top - fh * 0.55f
            cb = faceBox.bottom + fh * 3.8f
        }

        val x0 = (cl * safeW).toInt().coerceIn(0, (safeW - 4).coerceAtLeast(0))
        val y0 = (ct * safeH).toInt().coerceIn(0, (safeH - 4).coerceAtLeast(0))
        val x1 = (cr * safeW).toInt().coerceIn(x0 + 4, safeW)
        val y1 = (cb * safeH).toInt().coerceIn(y0 + 4, safeH)
        val cw = (x1 - x0).coerceAtLeast(4)
        val ch = (y1 - y0).coerceAtLeast(4)
        val side = maxOf(cw, ch)
        return SquareCropSpec(
            x0 = x0,
            y0 = y0,
            x1 = x1,
            y1 = y1,
            side = side,
            padLeft = (side - cw) / 2,
            padTop = (side - ch) / 2
        )
    }

    /**
     * Scores torso openness & visibility into `[0f..1f]` from normalized image shoulder coordinates.
     */
    fun scoreTorsoEngagement(
        leftShoulderX: Float,
        leftShoulderY: Float,
        leftConf: Float,
        rightShoulderX: Float,
        rightShoulderY: Float,
        rightConf: Float,
        faceBox: PersonMemoryEngine.FaceBox
    ): BodyPosePrediction {
        val fw = faceBox.width.coerceAtLeast(1e-4f)
        val shConf = minOf(leftConf, rightConf).coerceIn(0f, 1f)
        val signedSpan = (leftShoulderX - rightShoulderX) / fw
        val shBelowFace = ((leftShoulderY + rightShoulderY) * 0.5f) > faceBox.centerY
        val shOffset = abs(((leftShoulderX + rightShoulderX) * 0.5f) - faceBox.centerX) / fw

        var vis = ((shConf - 0.12f) / 0.40f).coerceIn(0f, 1f)
        if (!shBelowFace || shOffset > 1.8f) {
            vis *= 0.35f
        }
        val orient = when {
            shConf < 0.32f -> 0.70f
            signedSpan >= 1.15f -> 1.0f
            signedSpan >= 0.20f -> 0.45f + 0.55f * ((signedSpan - 0.20f) / 0.95f)
            else -> 0.25f
        }
        return BodyPosePrediction(
            signedShoulderSpan = signedSpan,
            shoulderConfidence = shConf,
            torsoEngagementScore = (vis * orient).coerceIn(0f, 1f)
        )
    }

    /**
     * Extracts expressive arm engagement (peace-sign, waving, selfie-arm, hugging) and
     * torso orientation to the group center from all 17 MoveNet keypoints `[17, 3]` `(y, x, conf)`.
     */
    fun scoreFullUpperBodyPose(
        keypointsNormImg: Array<FloatArray>, // [17] -> (x, y, conf) in full-image [0..1]
        faceBox: PersonMemoryEngine.FaceBox,
        groupCenterX: Float = 0.5f
    ): BodyPosePrediction {
        val ls = keypointsNormImg[KP_LEFT_SHOULDER]
        val rs = keypointsNormImg[KP_RIGHT_SHOULDER]
        val base = scoreTorsoEngagement(
            leftShoulderX = ls[0], leftShoulderY = ls[1], leftConf = ls[2],
            rightShoulderX = rs[0], rightShoulderY = rs[1], rightConf = rs[2],
            faceBox = faceBox
        )
        val shY = 0.5f * (ls[1] + rs[1])
        val fh = faceBox.height.coerceAtLeast(1e-4f)
        val lh = keypointsNormImg[KP_LEFT_HIP]
        val rh = keypointsNormImg[KP_RIGHT_HIP]
        val torsoRefY = if (lh[2] >= 0.2f && rh[2] >= 0.2f) 0.5f * (lh[1] + rh[1]) else shY + fh * 2.5f
        val armRaiseThresholdY = shY + 0.35f * (torsoRefY - shY).coerceAtLeast(fh * 0.6f)

        var bestArm = 0f
        for (idx in intArrayOf(KP_LEFT_ELBOW, KP_RIGHT_ELBOW, KP_LEFT_WRIST, KP_RIGHT_WRIST)) {
            val pt = keypointsNormImg[idx]
            val conf = pt[2].coerceIn(0f, 1f)
            if (conf < 0.22f) continue
            val isWrist = idx == KP_LEFT_WRIST || idx == KP_RIGHT_WRIST
            val lift = ((armRaiseThresholdY - pt[1]) / (fh * 1.6f)).coerceIn(0f, 1f)
            val score = lift * conf * (if (isWrist) 1.0f else 0.72f)
            if (score > bestArm) bestArm = score
        }

        // Torso orientation score: open shoulders facing camera (+1), turned toward group (+0.5), back-turned (-1)
        val spanNorm = (base.signedShoulderSpan / 1.8f).coerceIn(-1f, 1f)
        val towardGroupBonus = if (abs(faceBox.centerX - groupCenterX) > 0.08f && ls[2] >= 0.25f && rs[2] >= 0.25f) {
            val shoulderCenterX = 0.5f * (ls[0] + rs[0])
            if ((groupCenterX - faceBox.centerX) * (shoulderCenterX - faceBox.centerX) > 0f) 0.15f else -0.10f
        } else 0f
        val orientation = (spanNorm + towardGroupBonus).coerceIn(-1f, 1f)

        // Split posing gesture (raised wrist to cheek/head/shoulder) vs phone-tucked posture
        val fw = faceBox.width.coerceAtLeast(1e-4f)
        val nose = keypointsNormImg[KP_NOSE]
        val lw = keypointsNormImg[KP_LEFT_WRIST]
        val rw = keypointsNormImg[KP_RIGHT_WRIST]
        val shMidX = 0.5f * (ls[0] + rs[0])
        val shoulderW = abs(ls[0] - rs[0]).coerceAtLeast(fw * 0.8f)
        var posingGesture = 0f
        for (wr in arrayOf(lw, rw)) {
            if (wr[2] >= 0.25f && wr[1] <= shY + 0.15f * fh) {
                val heightLift = ((shY + 0.15f * fh - wr[1]) / (fh * 1.1f)).coerceIn(0f, 1f)
                val s = heightLift * wr[2].coerceIn(0f, 1f)
                if (s > posingGesture) posingGesture = s
            }
        }
        val hipY = if (lh[2] >= 0.2f && rh[2] >= 0.2f) 0.5f * (lh[1] + rh[1]) else shY + fh * 3.0f
        val leftTucked = lw[2] >= 0.25f && abs(lw[0] - shMidX) < shoulderW * 0.72f &&
            lw[1] in (shY + fh * 0.6f)..hipY
        val rightTucked = rw[2] >= 0.25f && abs(rw[0] - shMidX) < shoulderW * 0.72f &&
            rw[1] in (shY + fh * 0.6f)..hipY
        val phoneTucked = when {
            leftTucked && rightTucked -> 0.90f
            (leftTucked || rightTucked) && posingGesture < 0.2f -> 0.55f
            else -> 0f
        }
        val headLeanX = if (nose[2] >= 0.25f && ls[2] >= 0.25f && rs[2] >= 0.25f) {
            ((nose[0] - shMidX) / fw).coerceIn(-1.5f, 1.5f)
        } else 0f
        val shBox = if (ls[2] >= 0.22f && rs[2] >= 0.22f) {
            val sl = minOf(ls[0], rs[0]).coerceIn(0f, 1f)
            val sr = maxOf(ls[0], rs[0]).coerceIn(0f, 1f)
            val st = (minOf(ls[1], rs[1]) - fh * 0.20f).coerceIn(0f, 1f)
            val sb = (maxOf(ls[1], rs[1]) + fh * 1.40f).coerceIn(0f, 1f)
            PersonMemoryEngine.FaceBox(sl, st, sr, sb).takeIf { it.isValidBox }
        } else null

        return base.copy(
            armsEngagedScore = bestArm.coerceIn(0f, 1f),
            bodyOrientationToGroup = orientation,
            posingGestureScore = posingGesture.coerceIn(0f, 1f),
            phoneTuckedPosture = phoneTucked,
            headLeanX = headLeanX,
            leftWristNorm = if (lw[2] >= 0.25f) lw[0] to lw[1] else null,
            rightWristNorm = if (rw[2] >= 0.25f) rw[0] to rw[1] else null,
            shoulderBoxNorm = shBox,
            leftShoulderNorm = if (ls[2] >= 0.22f) ls[0].coerceIn(0f, 1f) to ls[1].coerceIn(0f, 1f) else null,
            rightShoulderNorm = if (rs[2] >= 0.22f) rs[0].coerceIn(0f, 1f) to rs[1].coerceIn(0f, 1f) else null
        )
    }
}

/**
 * Lazy on-device `MoveNet SinglePose Lightning INT8` estimator (`2.76 MB`, memory-mapped directly
 * from APK assets, ~5–7 ms CPU/face). Invoked ONLY on borderline role/bystander candidates.
 */
internal class BodyPoseOrientationEngine(private val context: Context) {

    @Volatile private var interpreter: Interpreter? = null
    private var qnnDelegate: QnnDelegate? = null
    @Volatile private var initAttempted: Boolean = false
    val isUsingQnnNpu: Boolean get() = qnnDelegate != null
    private var workBitmap: Bitmap? = null
    private var workCanvas: Canvas? = null
    private val workPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val srcRect = Rect()
    private val dstRect = RectF()
    private val pixels = IntArray(SIZE * SIZE)
    private val inputBytes = ByteArray(SIZE * SIZE * 3)
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(SIZE * SIZE * 3).order(ByteOrder.nativeOrder())
    private val outputTensor = Array(1) { Array(1) { Array(BodyPoseOrientationScorer.NUM_KEYPOINTS) { FloatArray(3) } } }

    private fun loadModelBuffer(): ByteBuffer? = runCatching {
        context.assets.openFd(MODEL_ASSET_NAME).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength) as MappedByteBuffer
            }
        }
    }.getOrElse {
        runCatching {
            val bytes = context.assets.open(MODEL_ASSET_NAME).use { it.readBytes() }
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }
        }.getOrNull()
    }

    private fun ensureInterpreter(): Interpreter? {
        interpreter?.let { return it }
        if (initAttempted) return null
        initAttempted = true
        return try {
            val modelBuf = loadModelBuffer() ?: return null
            val verified = QnnLiteRtSupport.createInterpreterWithQnnFallback(
                context = context,
                modelBuffer = modelBuf,
                modelKey = MODEL_ASSET_NAME,
                modelSizeBytes = modelBuf.capacity().toLong(),
                quantizedInt8 = true,
                cpuFallbackThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                probeOutputVector = { interp ->
                    val probeIn = ByteBuffer.allocateDirect(SIZE * SIZE * 3).order(ByteOrder.nativeOrder())
                    val probeArr = ByteArray(SIZE * SIZE * 3) { i -> ((i * 37) and 0xFF).toByte() }
                    probeIn.put(probeArr)
                    probeIn.rewind()
                    val probeOut = Array(1) { Array(1) { Array(BodyPoseOrientationScorer.NUM_KEYPOINTS) { FloatArray(3) } } }
                    interp.run(probeIn, probeOut)
                    FloatArray(BodyPoseOrientationScorer.NUM_KEYPOINTS * 3) { k ->
                        probeOut[0][0][k / 3][k % 3]
                    }.takeIf { it.all(Float::isFinite) }
                }
            )
            qnnDelegate = verified.qnnDelegate
            verified.interpreter.also { interpreter = it }
        } catch (oom: OutOfMemoryError) {
            initAttempted = false
            Log.w(TAG, "MoveNet Lightning OOM — skipping torso pose cue", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MoveNet Lightning unavailable — skipping torso pose cue", e)
            null
        }
    }

    /**
     * Fast MoveNet anatomical gate (~5 ms) on an exact-border mirror-completed upper-body tile.
     * Returns `true` ONLY when MoveNet confidently detects a body/arm/back-of-head with NO visible
     * head/face keypoints above the shoulders — blocking symmetric butterfly pareidolia on elbows,
     * knees, hips, and backs-of-heads before SCRFD runs on the mirror crop.
     */
    @Synchronized
    fun isLikelyNonFaceBorderFragment(mirrorUpperBodyCrop: Bitmap): Boolean {
        if (mirrorUpperBodyCrop.width < 24 || mirrorUpperBodyCrop.height < 24) return false
        val interp = ensureInterpreter() ?: return false
        return try {
            val bmp = workBitmap?.takeIf { !it.isRecycled } ?: Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888).also {
                workBitmap = it
                workCanvas = Canvas(it)
            }
            val canvas = workCanvas ?: Canvas(bmp).also { workCanvas = it }
            canvas.drawColor(Color.BLACK)
            val cw = mirrorUpperBodyCrop.width
            val ch = mirrorUpperBodyCrop.height
            val side = maxOf(cw, ch).toFloat()
            val dl = (side - cw) * 0.5f
            val dt = (side - ch) * 0.5f
            srcRect.set(0, 0, cw, ch)
            dstRect.set(dl * SIZE / side, dt * SIZE / side, (dl + cw) * SIZE / side, (dt + ch) * SIZE / side)
            canvas.drawBitmap(mirrorUpperBodyCrop, srcRect, dstRect, workPaint)
            bmp.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            var bIdx = 0
            for (px in pixels) {
                inputBytes[bIdx++] = ((px ushr 16) and 0xFF).toByte()
                inputBytes[bIdx++] = ((px ushr 8) and 0xFF).toByte()
                inputBytes[bIdx++] = (px and 0xFF).toByte()
            }
            inputBuffer.rewind()
            inputBuffer.put(inputBytes)
            inputBuffer.rewind()
            interp.run(inputBuffer, outputTensor)
            val kps = outputTensor[0][0]
            val noseC = kps[0][2]
            val leC = kps[1][2]
            val reC = kps[2][2]
            val lEarC = kps[3][2]
            val rEarC = kps[4][2]
            val maxFaceKp = maxOf(noseC, leC, reC)
            val maxHeadKp = maxOf(maxFaceKp, lEarC, rEarC)
            val ls = kps[BodyPoseOrientationScorer.KP_LEFT_SHOULDER]
            val rs = kps[BodyPoseOrientationScorer.KP_RIGHT_SHOULDER]
            val bodyKpsConf = (5 until BodyPoseOrientationScorer.NUM_KEYPOINTS).count { kps[it][2] >= 0.35f }
            // Pure arm/elbow/hip fragment: confident lower/limb body points, zero head keypoints.
            if (bodyKpsConf >= 3 && maxHeadKp < 0.18f) return true
            // Confident back-turned shoulders with no nose/eye visibility.
            // MoveNet outputs [y, x, score]: index 0 is Y, index 1 is X.
            if (ls[2] >= 0.35f && rs[2] >= 0.35f && (ls[0] - rs[0]).let { kotlin.math.abs(it) < 0.35f }) {
                val signedSpan = ls[1] - rs[1]
                if (signedSpan < -0.22f && maxFaceKp < 0.18f) return true
            }
            false
        } catch (_: Exception) {
            false
        }
    }

    @Synchronized
    fun estimateUpperBodyPose(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        personBox: PersonMemoryEngine.FaceBox? = null,
        groupCenterX: Float = 0.5f
    ): BodyPoseOrientationScorer.BodyPosePrediction? {
        if (!faceBox.isValidBox || source.width < 16 || source.height < 16) return null
        val interp = ensureInterpreter() ?: return null
        return try {
            val w = source.width
            val h = source.height
            val spec = BodyPoseOrientationScorer.computeUpperBodyCrop(faceBox, personBox, w, h)
            val bmp = workBitmap?.takeIf { !it.isRecycled } ?: Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888).also {
                workBitmap = it
                workCanvas = Canvas(it)
            }
            val canvas = workCanvas ?: Canvas(bmp).also { workCanvas = it }
            canvas.drawColor(Color.BLACK)
            val scale = SIZE.toFloat() / spec.side.toFloat()
            val cw = (spec.x1 - spec.x0).toFloat()
            val ch = (spec.y1 - spec.y0).toFloat()
            srcRect.set(spec.x0, spec.y0, spec.x1, spec.y1)
            dstRect.set(
                spec.padLeft * scale,
                spec.padTop * scale,
                (spec.padLeft + cw) * scale,
                (spec.padTop + ch) * scale
            )
            canvas.drawBitmap(source, srcRect, dstRect, workPaint)

            bmp.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            var bIdx = 0
            for (px in pixels) {
                inputBytes[bIdx++] = ((px ushr 16) and 0xFF).toByte()
                inputBytes[bIdx++] = ((px ushr 8) and 0xFF).toByte()
                inputBytes[bIdx++] = (px and 0xFF).toByte()
            }
            inputBuffer.clear()
            inputBuffer.put(inputBytes)
            inputBuffer.rewind()
            interp.run(inputBuffer, outputTensor)

            val kp = outputTensor[0][0]
            val invW = 1f / w.toFloat()
            val invH = 1f / h.toFloat()
            val mapped = Array(BodyPoseOrientationScorer.NUM_KEYPOINTS) { i ->
                val raw = kp[i]
                floatArrayOf(
                    (spec.x0 + (raw[1] * spec.side - spec.padLeft)) * invW,
                    (spec.y0 + (raw[0] * spec.side - spec.padTop)) * invH,
                    raw[2]
                )
            }
            val ls = mapped[BodyPoseOrientationScorer.KP_LEFT_SHOULDER]
            val rs = mapped[BodyPoseOrientationScorer.KP_RIGHT_SHOULDER]
            if (!ls[0].isFinite() || !ls[1].isFinite() || !rs[0].isFinite() || !rs[1].isFinite()) return null
            BodyPoseOrientationScorer.scoreFullUpperBodyPose(
                keypointsNormImg = mapped,
                faceBox = faceBox,
                groupCenterX = groupCenterX
            )
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MoveNet inference OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MoveNet inference error", e)
            null
        }
    }

    @Synchronized
    fun close() {
        runCatching { interpreter?.close() }
        runCatching { qnnDelegate?.close() }
        interpreter = null
        qnnDelegate = null
        initAttempted = false
        workBitmap?.recycle()
        workBitmap = null
        workCanvas = null
    }

    companion object {
        private const val TAG = "BodyPoseEngine"
        const val MODEL_ASSET_NAME = "pose_movenet_lightning_int8.tflite"
        private const val SIZE = BodyPoseOrientationScorer.INPUT_SIZE
    }
}
