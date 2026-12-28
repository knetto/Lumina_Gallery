package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin MediaPipe BlazeFace Full-Range (`face_detection_full_range.tflite`) SSD anchor
 * generator, tensor decoder, letterbox un-projector, weighted NMS, and 6-keypoint pose estimator.
 * Completely Android-free so every mathematical invariant is covered by JVM unit tests.
 */
object BlazeFaceFullRangeDecoder {

    const val INPUT_SIZE: Int = 192
    const val GRID_SIZE: Int = 48 // 192 / stride(4) = 48 -> 48 * 48 = 2304 anchors
    const val NUM_ANCHORS: Int = GRID_SIZE * GRID_SIZE
    const val NUM_COORDS: Int = 16 // [xc, yc, w, h, 6 * (kx, ky)]
    const val DEFAULT_MIN_SCORE: Float = 0.62f
    const val NMS_IOU_THRESHOLD: Float = 0.38f

    data class LetterboxSpec(
        val drawLeft: Float,
        val drawTop: Float,
        val drawWidth: Float,
        val drawHeight: Float
    )

    data class DecodedFace(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val score: Float,
        val rightEye: FaceClusteringEngine.Point2D,
        val leftEye: FaceClusteringEngine.Point2D,
        val nose: FaceClusteringEngine.Point2D,
        val mouth: FaceClusteringEngine.Point2D,
        val rightEar: FaceClusteringEngine.Point2D,
        val leftEar: FaceClusteringEngine.Point2D,
        val estimatedEulerY: Float,
        val estimatedEulerZ: Float
    )

    /** Computes aspect-preserving centered letterbox placement inside `192×192`. */
    fun computeLetterbox(sourceWidth: Int, sourceHeight: Int): LetterboxSpec {
        val sw = sourceWidth.toFloat().coerceAtLeast(1f)
        val sh = sourceHeight.toFloat().coerceAtLeast(1f)
        val scale = min(INPUT_SIZE / sw, INPUT_SIZE / sh)
        val dw = sw * scale
        val dh = sh * scale
        return LetterboxSpec(
            drawLeft = (INPUT_SIZE - dw) * 0.5f,
            drawTop = (INPUT_SIZE - dh) * 0.5f,
            drawWidth = dw.coerceAtLeast(1f),
            drawHeight = dh.coerceAtLeast(1f)
        )
    }

    /** Generates MediaPipe's exact 2304 fixed SSD anchor centers `(x, y)` in `[0..1]`. */
    fun generateAnchorCenters(): FloatArray {
        val centers = FloatArray(NUM_ANCHORS * 2)
        var idx = 0
        for (y in 0 until GRID_SIZE) {
            val cy = (y + 0.5f) / GRID_SIZE.toFloat()
            for (x in 0 until GRID_SIZE) {
                val cx = (x + 0.5f) / GRID_SIZE.toFloat()
                centers[idx++] = cx
                centers[idx++] = cy
            }
        }
        return centers
    }

    private val ANCHOR_CENTERS: FloatArray = generateAnchorCenters()

    private fun sigmoid(logit: Float): Float {
        val clamped = logit.coerceIn(-100f, 100f)
        return (1.0 / (1.0 + exp(-clamped.toDouble()))).toFloat()
    }

    /**
     * Decodes raw BlazeFace Full-Range tensors (`regressors[2304][16]` and `scores[2304][1]`),
     * applies MediaPipe weighted NMS (`IoU >= 0.30`), and maps boxes + 6 keypoints directly back
     * into original `[0..sourceWidth] × [0..sourceHeight]` pixel coordinates.
     */
    fun decodeDetections(
        regressors: Array<FloatArray>,
        scores: Array<FloatArray>,
        sourceWidth: Int,
        sourceHeight: Int,
        minScore: Float = DEFAULT_MIN_SCORE
    ): List<DecodedFace> {
        val count = minOf(regressors.size, scores.size, NUM_ANCHORS)
        if (count <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return emptyList()

        val lb = computeLetterbox(sourceWidth, sourceHeight)
        val normPadX = lb.drawLeft / INPUT_SIZE.toFloat()
        val normPadY = lb.drawTop / INPUT_SIZE.toFloat()
        val normDrawW = lb.drawWidth / INPUT_SIZE.toFloat()
        val normDrawH = lb.drawHeight / INPUT_SIZE.toFloat()
        val sw = sourceWidth.toFloat()
        val sh = sourceHeight.toFloat()

        fun unprojectX(tx: Float): Float = (((tx - normPadX) / normDrawW) * sw).coerceIn(0f, sw)
        fun unprojectY(ty: Float): Float = (((ty - normPadY) / normDrawH) * sh).coerceIn(0f, sh)

        val rawList = ArrayList<DecodedFace>(16)
        val minLogit = kotlin.math.ln((minScore / (1f - minScore)).toDouble()).toFloat()
        for (i in 0 until count) {
            val sArr = scores[i]
            if (sArr.isEmpty() || sArr[0] < minLogit) continue
            val prob = sigmoid(sArr[0])
            if (prob < minScore) continue

            val r = regressors[i]
            if (r.size < NUM_COORDS) continue
            val ax = ANCHOR_CENTERS[i * 2]
            val ay = ANCHOR_CENTERS[i * 2 + 1]

            // reverse_output_order = true -> [x_center, y_center, w, h, kp0_x, kp0_y, ... kp5_x, kp5_y]
            val xc = r[0] / INPUT_SIZE.toFloat() + ax
            val yc = r[1] / INPUT_SIZE.toFloat() + ay
            val bw = abs(r[2] / INPUT_SIZE.toFloat())
            val bh = abs(r[3] / INPUT_SIZE.toFloat())
            if (bw <= 1e-4f || bh <= 1e-4f) continue

            val left = unprojectX(xc - bw * 0.5f)
            val top = unprojectY(yc - bh * 0.5f)
            val right = unprojectX(xc + bw * 0.5f)
            val bottom = unprojectY(yc + bh * 0.5f)
            if (right - left < 8f || bottom - top < 8f) continue

            fun kp(k: Int): FaceClusteringEngine.Point2D = FaceClusteringEngine.Point2D(
                x = unprojectX(r[4 + k * 2] / INPUT_SIZE.toFloat() + ax),
                y = unprojectY(r[4 + k * 2 + 1] / INPUT_SIZE.toFloat() + ay)
            )

            val rightEye = kp(0)
            val leftEye = kp(1)
            val nose = kp(2)
            val mouth = kp(3)
            val rightEar = kp(4)
            val leftEar = kp(5)

            val roll = -FaceClusteringEngine.computeUprightEyeRollDegrees(rightEye, leftEye, nose, mouth, maxAbsDegrees = 180f)
            val yaw = estimateYawDegrees(
                eyeA = rightEye,
                eyeB = leftEye,
                nose = nose,
                earA = rightEar,
                earB = leftEar
            )

            rawList.add(
                DecodedFace(
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom,
                    score = prob,
                    rightEye = rightEye,
                    leftEye = leftEye,
                    nose = nose,
                    mouth = mouth,
                    rightEar = rightEar,
                    leftEar = leftEar,
                    estimatedEulerY = yaw,
                    estimatedEulerZ = roll
                )
            )
        }

        if (rawList.size <= 1) return rawList
        return weightedNms(rawList, NMS_IOU_THRESHOLD)
    }

    /**
     * Zero-jagged-array decoder reading directly from direct LiteRT [FloatBuffer] outputs.
     */
    fun decodeDetectionsFromBuffers(
        regressors: FloatBuffer,
        scores: FloatBuffer,
        sourceWidth: Int,
        sourceHeight: Int,
        minScore: Float = DEFAULT_MIN_SCORE
    ): List<DecodedFace> {
        val count = minOf(regressors.remaining() / NUM_COORDS, scores.remaining(), NUM_ANCHORS)
        if (count <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return emptyList()

        val lb = computeLetterbox(sourceWidth, sourceHeight)
        val normPadX = lb.drawLeft / INPUT_SIZE.toFloat()
        val normPadY = lb.drawTop / INPUT_SIZE.toFloat()
        val normDrawW = lb.drawWidth / INPUT_SIZE.toFloat()
        val normDrawH = lb.drawHeight / INPUT_SIZE.toFloat()
        val sw = sourceWidth.toFloat()
        val sh = sourceHeight.toFloat()
        val invInput = 1f / INPUT_SIZE.toFloat()

        fun unprojectX(tx: Float): Float = (((tx - normPadX) / normDrawW) * sw).coerceIn(0f, sw)
        fun unprojectY(ty: Float): Float = (((ty - normPadY) / normDrawH) * sh).coerceIn(0f, sh)

        val rawList = ArrayList<DecodedFace>(16)
        val minLogit = kotlin.math.ln((minScore / (1f - minScore)).toDouble()).toFloat()
        val sBase = scores.position()
        val rBase = regressors.position()
        for (i in 0 until count) {
            val logit = scores.get(sBase + i)
            if (logit < minLogit) continue
            val prob = sigmoid(logit)
            if (prob < minScore) continue

            val ro = rBase + i * NUM_COORDS
            val ax = ANCHOR_CENTERS[i * 2]
            val ay = ANCHOR_CENTERS[i * 2 + 1]

            val xc = regressors.get(ro) * invInput + ax
            val yc = regressors.get(ro + 1) * invInput + ay
            val bw = abs(regressors.get(ro + 2) * invInput)
            val bh = abs(regressors.get(ro + 3) * invInput)
            if (bw <= 1e-4f || bh <= 1e-4f) continue

            val left = unprojectX(xc - bw * 0.5f)
            val top = unprojectY(yc - bh * 0.5f)
            val right = unprojectX(xc + bw * 0.5f)
            val bottom = unprojectY(yc + bh * 0.5f)
            if (right - left < 8f || bottom - top < 8f) continue

            fun kp(k: Int): FaceClusteringEngine.Point2D = FaceClusteringEngine.Point2D(
                x = unprojectX(regressors.get(ro + 4 + k * 2) * invInput + ax),
                y = unprojectY(regressors.get(ro + 4 + k * 2 + 1) * invInput + ay)
            )

            val rightEye = kp(0)
            val leftEye = kp(1)
            val nose = kp(2)
            val mouth = kp(3)
            val rightEar = kp(4)
            val leftEar = kp(5)

            val roll = -FaceClusteringEngine.computeUprightEyeRollDegrees(rightEye, leftEye, nose, mouth, maxAbsDegrees = 180f)
            val yaw = estimateYawDegrees(
                eyeA = rightEye,
                eyeB = leftEye,
                nose = nose,
                earA = rightEar,
                earB = leftEar
            )

            rawList.add(
                DecodedFace(
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom,
                    score = prob,
                    rightEye = rightEye,
                    leftEye = leftEye,
                    nose = nose,
                    mouth = mouth,
                    rightEar = rightEar,
                    leftEar = leftEar,
                    estimatedEulerY = yaw,
                    estimatedEulerZ = roll
                )
            )
        }

        if (rawList.size <= 1) return rawList
        return weightedNms(rawList, NMS_IOU_THRESHOLD)
    }

    /**
     * Estimates head yaw angle in degrees (`-65°..+65°`) from MediaPipe's 6 keypoints using
     * roll-invariant nose projection onto the ear-to-ear (or eye-to-eye) unit axis so tilted/rolled
     * heads never pick up false yaw angles!
     */
    internal fun estimateYawDegrees(
        eyeA: FaceClusteringEngine.Point2D,
        eyeB: FaceClusteringEngine.Point2D,
        nose: FaceClusteringEngine.Point2D,
        earA: FaceClusteringEngine.Point2D,
        earB: FaceClusteringEngine.Point2D
    ): Float {
        val (lEar, rEar) = if (earA.x <= earB.x) earA to earB else earB to earA
        val earDx = rEar.x - lEar.x
        val earDy = rEar.y - lEar.y
        val earSpan = hypot(earDx.toDouble(), earDy.toDouble()).toFloat()
        if (earSpan >= 12f) {
            val ux = earDx / earSpan
            val uy = earDy / earSpan
            val midEarX = (lEar.x + rEar.x) * 0.5f
            val midEarY = (lEar.y + rEar.y) * 0.5f
            val projAlongEarAxis = (nose.x - midEarX) * ux + (nose.y - midEarY) * uy
            val asymmetry = (projAlongEarAxis / (earSpan * 0.5f)).coerceIn(-1f, 1f)
            return (asymmetry * 58f).coerceIn(-65f, 65f)
        }
        val (lEye, rEye) = if (eyeA.x <= eyeB.x) eyeA to eyeB else eyeB to eyeA
        val eyeDx = rEye.x - lEye.x
        val eyeDy = rEye.y - lEye.y
        val eyeSpan = hypot(eyeDx.toDouble(), eyeDy.toDouble()).toFloat()
        if (eyeSpan < 6f) return 0f
        val ux = eyeDx / eyeSpan
        val uy = eyeDy / eyeSpan
        val midEyeX = (lEye.x + rEye.x) * 0.5f
        val midEyeY = (lEye.y + rEye.y) * 0.5f
        val projAlongEyeAxis = (nose.x - midEyeX) * ux + (nose.y - midEyeY) * uy
        val asymmetry = (projAlongEyeAxis / (eyeSpan * 0.5f)).coerceIn(-1f, 1f)
        return (asymmetry * 48f).coerceIn(-65f, 65f)
    }

    private fun boxIoU(a: DecodedFace, b: DecodedFace): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)
        val interW = (interR - interL).coerceAtLeast(0f)
        val interH = (interB - interT).coerceAtLeast(0f)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f
        val areaA = (a.right - a.left).coerceAtLeast(0f) * (a.bottom - a.top).coerceAtLeast(0f)
        val areaB = (b.right - b.left).coerceAtLeast(0f) * (b.bottom - b.top).coerceAtLeast(0f)
        val union = (areaA + areaB - interArea).coerceAtLeast(1e-6f)
        return interArea / union
    }

    private fun weightedNms(candidates: List<DecodedFace>, iouThreshold: Float): List<DecodedFace> {
        val remaining = candidates.sortedByDescending { it.score }.toMutableList()
        val kept = ArrayList<DecodedFace>(minOf(remaining.size, 24))
        while (remaining.isNotEmpty()) {
            val best = remaining.removeAt(0)
            val cluster = ArrayList<DecodedFace>(4)
            cluster.add(best)
            val it = remaining.iterator()
            while (it.hasNext()) {
                val other = it.next()
                if (boxIoU(best, other) >= iouThreshold) {
                    cluster.add(other)
                    it.remove()
                }
            }
            if (cluster.size == 1) {
                kept.add(best)
            } else {
                var wSum = 0f
                var l = 0f; var t = 0f; var r = 0f; var b = 0f
                var reX = 0f; var reY = 0f; var leX = 0f; var leY = 0f
                var nX = 0f; var nY = 0f; var mX = 0f; var mY = 0f
                var rEarX = 0f; var rEarY = 0f; var lEarX = 0f; var lEarY = 0f
                for (c in cluster) {
                    val w = c.score
                    wSum += w
                    l += c.left * w; t += c.top * w; r += c.right * w; b += c.bottom * w
                    reX += c.rightEye.x * w; reY += c.rightEye.y * w
                    leX += c.leftEye.x * w; leY += c.leftEye.y * w
                    nX += c.nose.x * w; nY += c.nose.y * w
                    mX += c.mouth.x * w; mY += c.mouth.y * w
                    rEarX += c.rightEar.x * w; rEarY += c.rightEar.y * w
                    lEarX += c.leftEar.x * w; lEarY += c.leftEar.y * w
                }
                val inv = 1f / wSum.coerceAtLeast(1e-6f)
                val re = FaceClusteringEngine.Point2D(reX * inv, reY * inv)
                val le = FaceClusteringEngine.Point2D(leX * inv, leY * inv)
                val nose = FaceClusteringEngine.Point2D(nX * inv, nY * inv)
                val mouth = FaceClusteringEngine.Point2D(mX * inv, mY * inv)
                val rEar = FaceClusteringEngine.Point2D(rEarX * inv, rEarY * inv)
                val lEar = FaceClusteringEngine.Point2D(lEarX * inv, lEarY * inv)
                kept.add(
                    DecodedFace(
                        left = l * inv,
                        top = t * inv,
                        right = r * inv,
                        bottom = b * inv,
                        score = best.score,
                        rightEye = re,
                        leftEye = le,
                        nose = nose,
                        mouth = mouth,
                        rightEar = rEar,
                        leftEar = lEar,
                        estimatedEulerY = estimateYawDegrees(re, le, nose, rEar, lEar),
                        estimatedEulerZ = -FaceClusteringEngine.computeUprightEyeRollDegrees(re, le, nose, mouth, maxAbsDegrees = 180f)
                    )
                )
            }
        }
        return kept
    }
}

/**
 * On-device Google MediaPipe BlazeFace Full-Range neural face detector (`1.03 MB` TFLite model)
 * running on our existing LiteRT interpreter alongside ML Kit:
 *  - Specifically excels at full-body 2–5 m portraits (like cosplay/travel shots), tilted heads,
 *    sunglasses, bangs, and crowded group photos where ML Kit's short-range detector can miss.
 *  - Outputs calibrated neural confidence scores (`0..1`) + 6 facial landmarks in ~10 ms/photo.
 */
class BlazeFaceFullRangeDetector(private val context: Context) {

    private var interpreter: Interpreter? = null
    private var initAttempted: Boolean = false
    private var regressorOutIdx: Int = 0
    private var scoreOutIdx: Int = 1

    // All access is serialized by detectCandidates. Reuse the ~450 KB input, letterbox surface,
    // and flat direct output ByteBuffers across full-frame, rotated and tiled passes.
    private val size = BlazeFaceFullRangeDecoder.INPUT_SIZE
    private val pixels by lazy { IntArray(size * size) }
    private val inputFloatArr by lazy { FloatArray(size * size * 3) }
    private val inputBuffer by lazy {
        ByteBuffer.allocateDirect(size * size * 3 * 4).order(ByteOrder.nativeOrder())
    }
    private val inputFloatBuf by lazy { inputBuffer.asFloatBuffer() }
    private val regressorsBuf by lazy {
        ByteBuffer.allocateDirect(BlazeFaceFullRangeDecoder.NUM_ANCHORS * BlazeFaceFullRangeDecoder.NUM_COORDS * 4)
            .order(ByteOrder.nativeOrder())
    }
    private val regressorsFloatBuf by lazy { regressorsBuf.asFloatBuffer() }
    private val scoresBuf by lazy {
        ByteBuffer.allocateDirect(BlazeFaceFullRangeDecoder.NUM_ANCHORS * 4)
            .order(ByteOrder.nativeOrder())
    }
    private val scoresFloatBuf by lazy { scoresBuf.asFloatBuffer() }
    private var letterboxBitmap: Bitmap? = null
    private var letterboxCanvas: Canvas? = null
    private val letterboxPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val letterboxDst = RectF()

    private fun ensureInterpreter(): Interpreter? {
        if (interpreter != null) return interpreter
        if (initAttempted) return null
        try {
            val modelBuffer = loadModelBuffer(MODEL_ASSET_NAME)
            if (modelBuffer == null) {
                initAttempted = true
                return null
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(OnnxRuntimeSupport.optimalInferenceThreads())
                setUseXNNPACK(true)
            }
            val created = Interpreter(modelBuffer, opts)
            for (i in 0 until created.outputTensorCount) {
                val lastDim = created.getOutputTensor(i).shape().lastOrNull()
                if (lastDim == BlazeFaceFullRangeDecoder.NUM_COORDS) regressorOutIdx = i
                else if (lastDim == 1) scoreOutIdx = i
            }
            interpreter = created
            initAttempted = true
        } catch (_: OutOfMemoryError) {
            // Allow retry after GC/memory pressure subsides instead of permanently disabling BlazeFace.
        } catch (_: Throwable) {
            initAttempted = true
        }
        return interpreter
    }

    private fun loadModelBuffer(assetName: String): ByteBuffer? = runCatching {
        context.assets.openFd(assetName).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.length) as MappedByteBuffer
            }
        }
    }.getOrElse {
        runCatching {
            val bytes = context.assets.open(assetName).use { it.readBytes() }
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }
        }.getOrNull()
    }

    @Synchronized
    fun detectCandidates(
        bitmap: Bitmap,
        minScore: Float = BlazeFaceFullRangeDecoder.DEFAULT_MIN_SCORE,
        offsetX: Float = 0f,
        offsetY: Float = 0f,
        sourceTileScale: Float = 1f
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        val interp = ensureInterpreter() ?: return emptyList()
        if (bitmap.width < 32 || bitmap.height < 32) return emptyList()

        val lb = BlazeFaceFullRangeDecoder.computeLetterbox(bitmap.width, bitmap.height)
        val letterboxed = letterboxBitmap?.takeIf { !it.isRecycled } ?: runCatching {
            Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        }.getOrNull()?.also {
            letterboxBitmap = it
            letterboxCanvas = Canvas(it)
        } ?: return emptyList()
        val canvas = letterboxCanvas ?: Canvas(letterboxed).also { letterboxCanvas = it }

        canvas.drawColor(Color.BLACK)
        letterboxDst.set(lb.drawLeft, lb.drawTop, lb.drawLeft + lb.drawWidth, lb.drawTop + lb.drawHeight)
        canvas.drawBitmap(bitmap, null, letterboxDst, letterboxPaint)

        letterboxed.getPixels(pixels, 0, size, 0, 0, size, size)
        val arr = inputFloatArr
        val inv1275 = 1f / 127.5f
        var outIdx = 0
        for (px in pixels) {
            arr[outIdx++] = ((px ushr 16) and 0xFF) * inv1275 - 1.0f
            arr[outIdx++] = ((px ushr 8) and 0xFF) * inv1275 - 1.0f
            arr[outIdx++] = (px and 0xFF) * inv1275 - 1.0f
        }
        inputFloatBuf.clear()
        inputFloatBuf.put(arr)
        inputBuffer.rewind()
        regressorsBuf.rewind()
        scoresBuf.rewind()

        val outputs = HashMap<Int, Any>(2).apply {
            put(regressorOutIdx, regressorsBuf)
            put(scoreOutIdx, scoresBuf)
        }

        runCatching { interp.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs) }
            .onFailure { return emptyList() }

        regressorsFloatBuf.rewind()
        scoresFloatBuf.rewind()
        val decoded = BlazeFaceFullRangeDecoder.decodeDetectionsFromBuffers(
            regressors = regressorsFloatBuf,
            scores = scoresFloatBuf,
            sourceWidth = bitmap.width,
            sourceHeight = bitmap.height,
            minScore = minScore
        )
        return decoded.map { d ->
            // Expand BlazeFace tight square face box slightly vertically to match ML Kit portrait framing
            val bh = d.bottom - d.top
            val topPad = bh * 0.10f
            val botPad = bh * 0.08f
            val l = (d.left + offsetX).coerceAtLeast(offsetX)
            val t = (d.top - topPad + offsetY).coerceAtLeast(offsetY)
            val r = (d.right + offsetX).coerceAtMost(offsetX + bitmap.width)
            val b = (d.bottom + botPad + offsetY).coerceAtMost(offsetY + bitmap.height)
            FaceEmbeddingEngine.DetectedFaceCandidate(
                left = l,
                top = t,
                right = r,
                bottom = b,
                eulerX = 0f,
                eulerY = d.estimatedEulerY,
                eulerZ = d.estimatedEulerZ,
                leftEye = FaceClusteringEngine.Point2D(d.leftEye.x + offsetX, d.leftEye.y + offsetY),
                rightEye = FaceClusteringEngine.Point2D(d.rightEye.x + offsetX, d.rightEye.y + offsetY),
                nose = FaceClusteringEngine.Point2D(d.nose.x + offsetX, d.nose.y + offsetY),
                // BlazeFace measures the mouth center. The aligner supports this landmark
                // directly, including for a sideways face where horizontal corners are wrong.
                mouthLeft = null,
                mouthRight = null,
                mouthBottom = FaceClusteringEngine.Point2D(d.mouth.x + offsetX, d.mouth.y + offsetY),
                leftEyeOpenProb = null,
                rightEyeOpenProb = null,
                smilingProb = null,
                sourceTileScale = sourceTileScale,
                neuralConfidence = d.score
            )
        }
    }

    @Synchronized
    fun close() {
        runCatching { interpreter?.close() }
        interpreter = null
        initAttempted = false
        letterboxBitmap?.recycle()
        letterboxBitmap = null
        letterboxCanvas = null
    }

    companion object {
        private const val MODEL_ASSET_NAME = "face_detection_full_range.tflite"
    }
}
