package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** OpenCV Zoo YuNet 2023mar. The model takes unnormalized BGR planes at 640 x 640. */
internal class YuNetFaceDetector(private val context: Context) {
    private val env get() = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var unavailable = false
    private class Input {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val pixels = IntArray(SIZE * SIZE)
        val channelArr = FloatArray(SIZE * SIZE * 3)
        val channels = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dst = Rect()
    }
    private var input: Input? = null

    /** Null denotes an unavailable detector, an empty list denotes a successful negative. */
    @Synchronized
    fun detect(
        source: Bitmap,
        contentSize: Int = SIZE,
        minScore: Float = MIN_SCORE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate>? {
        if (unavailable) return null
        val detector = session ?: try {
            val modelFile = AiModelStorage.resolveModelFile(context, "face_detection_yunet_2023mar.onnx", minBytes = 100_000L)
            val created = if (modelFile != null) {
                OnnxRuntimeSupport.createSessionWithFallback(
                    env = env,
                    modelPath = modelFile.absolutePath,
                    intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                    enableXnnpack = true,
                    isQuantizedInt8 = false,
                    hasStaticShape = true,
                    minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                    context = context,
                    modelKey = "face_detection_yunet_2023mar.onnx"
                )
            } else {
                val bytes = context.assets.open("face_detection_yunet_2023mar.onnx").use { it.readBytes() }
                OnnxRuntimeSupport.createSessionWithFallback(
                    env = env,
                    modelBytes = bytes,
                    intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                    enableXnnpack = true,
                    isQuantizedInt8 = false,
                    hasStaticShape = true,
                    minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                    context = context,
                    modelKey = "face_detection_yunet_2023mar.onnx"
                )
            }
            created.also { session = it }
        } catch (oom: OutOfMemoryError) {
            Log.w("YuNet", "YuNet OOM during load", oom)
            return null
        } catch (e: Exception) {
            Log.w("YuNet", "Face inference unavailable, using existing detectors", e)
            unavailable = true
            return null
        }
        return try {
            val work = input ?: Input().also { input = it }
            val scale = contentSize.toFloat() / maxOf(source.width, source.height)
            val w = (source.width * scale).roundToInt().coerceIn(1, SIZE)
            val h = (source.height * scale).roundToInt().coerceIn(1, SIZE)
            val x = (SIZE - w) / 2
            val y = (SIZE - h) / 2
            work.dst.set(x, y, x + w, y + h)
            work.bitmap.eraseColor(Color.BLACK)
            work.canvas.drawBitmap(source, null, work.dst, work.paint)
            work.bitmap.getPixels(work.pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            val plane = SIZE * SIZE
            val plane2 = plane * 2
            val pixels = work.pixels
            val arr = work.channelArr
            for (i in pixels.indices) {
                val rgb = pixels[i]
                arr[i] = (rgb and 255).toFloat()
                arr[i + plane] = ((rgb ushr 8) and 255).toFloat()
                arr[i + plane2] = ((rgb ushr 16) and 255).toFloat()
            }
            work.channels.clear()
            work.channels.put(arr)
            work.channels.rewind()
            OnnxTensor.createTensor(env, work.channels, longArrayOf(1, 3, 640, 640)).use { tensor ->
                detector.run(mapOf("input" to tensor)).use { result ->
                    decode(result, work.dst, source.width, source.height, minScore)
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w("YuNet", "YuNet inference OOM", oom)
            null
        } catch (e: Exception) {
            Log.w("YuNet", "YuNet inference error on bitmap", e)
            null
        }
    }

    fun detectPhoto(
        source: Bitmap,
        minScore: Float = MIN_SCORE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate>? {
        val full = detect(source, minScore = minScore) ?: return null
        if (full.isNotEmpty() && full.none { it.width >= source.width * 0.22f }) return full
        // A face filling a selfie can exceed YuNet's effective size range. Project
        // the whole image at half scale so even a cropped face fits its receptive field.
        val portraits = detect(source, SIZE / 2, minScore = minScore) ?: return full
        val w = source.width.toFloat()
        val h = source.height.toFloat()
        return full + portraits.filter { candidate ->
            val box = candidate.toNormalizedBox(w, h)
            full.none { PersonMemoryEngine.computeIoU(it.toNormalizedBox(w, h), box) >= 0.42f }
        }
    }

    private fun decode(
        result: OrtSession.Result,
        dst: Rect,
        width: Int,
        height: Int,
        minScore: Float = MIN_SCORE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        fun buffer(name: String) = (result.get(name).get() as OnnxTensor).floatBuffer
        val sx = width.toFloat() / dst.width()
        val sy = height.toFloat() / dst.height()
        val effMinScore = minScore.coerceIn(0.45f, 0.99f)
        val effMinScoreSq = effMinScore * effMinScore - 1e-5f
        val candidates = mutableListOf<FaceEmbeddingEngine.DetectedFaceCandidate>()
        for (stride in intArrayOf(8, 16, 32)) {
            val cols = SIZE / stride
            val cls = buffer("cls_$stride")
            val obj = buffer("obj_$stride")
            val boxes = buffer("bbox_$stride")
            val points = buffer("kps_$stride")
            for (i in 0 until cols * cols) {
                val c = cls[i].coerceIn(0f, 1f)
                val o = obj[i].coerceIn(0f, 1f)
                val prod = c * o
                if (!prod.isFinite() || prod < effMinScoreSq) continue
                val score = sqrt(prod)
                if (!score.isFinite() || score < effMinScore) continue
                val col = i % cols
                val row = i / cols
                val cx = ((col + boxes[4*i]) * stride - dst.left) * sx
                val cy = ((row + boxes[4*i+1]) * stride - dst.top) * sy
                val halfW = exp(boxes[4*i+2]) * stride * sx / 2
                val halfH = exp(boxes[4*i+3]) * stride * sy / 2
                if (!cx.isFinite() || !cy.isFinite() || !halfW.isFinite() || !halfH.isFinite() || halfW <= 0f || halfH <= 0f) continue
                val l = (cx-halfW).coerceIn(0f, width.toFloat())
                val t = (cy-halfH).coerceIn(0f, height.toFloat())
                val r = (cx+halfW).coerceIn(0f, width.toFloat())
                val b = (cy+halfH).coerceIn(0f, height.toFloat())
                if (r <= l || b <= t) continue
                fun point(n: Int) = FaceClusteringEngine.Point2D(
                    ((col + points[i*10 + 2*n]) * stride - dst.left) * sx,
                    ((row + points[i*10 + 2*n+1]) * stride - dst.top) * sy
                )
                val rightEye = point(0)
                val leftEye = point(1)
                val nose = point(2)
                val rightMouth = point(3)
                val leftMouth = point(4)
                val mouth = FaceClusteringEngine.Point2D(
                    (rightMouth.x + leftMouth.x) / 2, (rightMouth.y + leftMouth.y) / 2
                )
                val roll = FaceClusteringEngine.computeUprightEyeRollDegrees(rightEye, leftEye, nose, mouth, 180f)
                val dx = leftEye.x - rightEye.x
                val dy = leftEye.y - rightEye.y
                val span = hypot(dx, dy).coerceAtLeast(1f)
                val yaw = ((nose.x - (leftEye.x + rightEye.x)/2) * dx +
                    (nose.y - (leftEye.y + rightEye.y)/2) * dy) / (span * span)
                candidates.add(FaceEmbeddingEngine.DetectedFaceCandidate(
                    left = l, top = t, right = r, bottom = b,
                    eulerX = 0f, eulerY = (yaw * 96f).coerceIn(-65f, 65f), eulerZ = -roll,
                    rightEye = rightEye, leftEye = leftEye, nose = nose,
                    mouthRight = rightMouth, mouthLeft = leftMouth, mouthBottom = null,
                    leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
                    yuNetConfidence = score
                ))
            }
        }
        val kept = mutableListOf<FaceEmbeddingEngine.DetectedFaceCandidate>()
        val keptBoxes = mutableListOf<PersonMemoryEngine.FaceBox>()
        for (face in candidates.sortedByDescending { it.yuNetConfidence }) {
            val box = face.toNormalizedBox(width.toFloat(), height.toFloat())
            if (keptBoxes.none { PersonMemoryEngine.computeIoU(it, box) >= 0.30f }) {
                kept.add(face)
                keptBoxes.add(box)
            }
        }
        return kept
    }

    @Synchronized
    fun close() {
        session?.close()
        session = null
        unavailable = false
        input?.bitmap?.recycle()
        input = null
    }

    companion object {
        const val MIN_SCORE = 0.85f
        private const val MIN_SCORE_SQ_GUARD = MIN_SCORE * MIN_SCORE - 1e-5f
        private const val SIZE = 640
    }
}
