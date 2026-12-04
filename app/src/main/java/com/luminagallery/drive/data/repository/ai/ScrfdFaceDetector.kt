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
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Pure-Kotlin InsightFace SCRFD-2.5G (`face_detection_scrfd_2.5g.onnx`, `buffalo_m`) anchor &
 * tensor decoder, separated from Android classes for deterministic JVM unit testing.
 */
internal object ScrfdFaceDecoder {

    const val INPUT_SIZE: Int = 640
    const val DEFAULT_MIN_SCORE: Float = 0.62f
    const val RESCUE_MIN_SCORE: Float = 0.50f
    const val NMS_IOU_THRESHOLD: Float = 0.40f
    val STRIDES: IntArray = intArrayOf(8, 16, 32)
    private const val ANCHORS_PER_CELL: Int = 2

    data class StrideOutputs(
        val stride: Int,
        val scores: FloatArray,
        val bboxes: FloatArray,
        val kps: FloatArray
    )

    fun decode(
        strideOutputs: List<StrideOutputs>,
        dstLeft: Int,
        dstTop: Int,
        dstWidth: Int,
        dstHeight: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        minScore: Float = DEFAULT_MIN_SCORE,
        sourceTileScale: Float = 1f
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        if (dstWidth <= 0 || dstHeight <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return emptyList()
        val sx = sourceWidth.toFloat() / dstWidth.toFloat()
        val sy = sourceHeight.toFloat() / dstHeight.toFloat()
        val sw = sourceWidth.toFloat()
        val sh = sourceHeight.toFloat()

        val raw = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(24)
        for (layer in strideOutputs) {
            val stride = layer.stride
            val cols = INPUT_SIZE / stride
            val scores = layer.scores
            val bboxes = layer.bboxes
            val kps = layer.kps
            val totalAnchors = minOf(scores.size, bboxes.size / 4, kps.size / 10, cols * cols * ANCHORS_PER_CELL)
            val strideF = stride.toFloat()
            for (idx in 0 until totalAnchors) {
                val score = scores[idx]
                if (!score.isFinite() || score < minScore) continue

                val cell = idx / ANCHORS_PER_CELL
                val ax = (cell % cols) * strideF
                val ay = (cell / cols) * strideF

                val bOff = idx * 4
                val l = ((ax - bboxes[bOff] * strideF - dstLeft) * sx).coerceIn(0f, sw)
                val t = ((ay - bboxes[bOff + 1] * strideF - dstTop) * sy).coerceIn(0f, sh)
                val r = ((ax + bboxes[bOff + 2] * strideF - dstLeft) * sx).coerceIn(0f, sw)
                val b = ((ay + bboxes[bOff + 3] * strideF - dstTop) * sy).coerceIn(0f, sh)
                if (r - l < 4f || b - t < 4f) continue

                val kOff = idx * 10
                fun point(n: Int) = FaceClusteringEngine.Point2D(
                    x = ((ax + kps[kOff + 2 * n] * strideF - dstLeft) * sx).coerceIn(0f, sw),
                    y = ((ay + kps[kOff + 2 * n + 1] * strideF - dstTop) * sy).coerceIn(0f, sh)
                )

                val rightEye = point(0)
                val leftEye = point(1)
                val nose = point(2)
                val rightMouth = point(3)
                val leftMouth = point(4)
                val mouth = FaceClusteringEngine.Point2D(
                    x = (rightMouth.x + leftMouth.x) * 0.5f,
                    y = (rightMouth.y + leftMouth.y) * 0.5f
                )
                val roll = FaceClusteringEngine.computeUprightEyeRollDegrees(
                    rightEye, leftEye, nose, mouth, maxAbsDegrees = 180f
                )
                val dx = leftEye.x - rightEye.x
                val dy = leftEye.y - rightEye.y
                val span = hypot(dx, dy).coerceAtLeast(1f)
                val yaw = ((nose.x - (leftEye.x + rightEye.x) * 0.5f) * dx +
                    (nose.y - (leftEye.y + rightEye.y) * 0.5f) * dy) / (span * span)

                raw.add(
                    FaceEmbeddingEngine.DetectedFaceCandidate(
                        left = l,
                        top = t,
                        right = r,
                        bottom = b,
                        eulerX = 0f,
                        eulerY = (yaw * 96f).coerceIn(-65f, 65f),
                        eulerZ = -roll,
                        leftEye = leftEye,
                        rightEye = rightEye,
                        nose = nose,
                        mouthLeft = leftMouth,
                        mouthRight = rightMouth,
                        mouthBottom = null,
                        leftEyeOpenProb = null,
                        rightEyeOpenProb = null,
                        smilingProb = null,
                        sourceTileScale = sourceTileScale,
                        scrfdConfidence = score
                    )
                )
            }
        }

        if (raw.size <= 1) return raw
        val kept = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(raw.size)
        val keptBoxes = ArrayList<PersonMemoryEngine.FaceBox>(raw.size)
        for (face in raw.sortedByDescending { it.scrfdConfidence ?: 0f }) {
            val box = face.toNormalizedBox(sw, sh)
            if (keptBoxes.none { PersonMemoryEngine.computeIoU(it, box) >= NMS_IOU_THRESHOLD }) {
                kept.add(face)
                keptBoxes.add(box)
            }
        }
        return kept
    }
}

/**
 * 100% offline InsightFace SCRFD-2.5G (`face_detection_scrfd_2.5g.onnx`, `buffalo_m`, 3.1 MB)
 * face detector & 5-point canonical landmark extractor on ONNX Runtime CPU:
 *  - Materializes the ONNX file once to `noBackupFilesDir/models/` so ORT memory-maps weights
 *    without holding duplicate heap copies.
 *  - Feeds NCHW `[1, 3, 640, 640]` float32 RGB normalized via `(px - 127.5f) / 128.0f`, matching
 *    InsightFace `buffalo_m` bit-for-bit.
 *  - Excels across portraits, selfies with glasses/sunglasses, group photos, lighting extremes,
 *    and 3/4 poses while producing crisp 5-point landmarks calibrated for `w600k_mbf.onnx`.
 */
internal class ScrfdFaceDetector(private val context: Context) {

    private val env get() = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "input.1"
    private var outputNames: List<String> = emptyList()
    private var unavailable = false

    val activeModelAssetName: String
        get() = CANDIDATE_MODEL_ASSETS.firstOrNull { hasAsset(it) } ?: MODEL_ASSET_NAME

    private fun hasAsset(assetName: String): Boolean = runCatching {
        context.assets.open(assetName).close()
        true
    }.getOrDefault(false)

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private class InputBuffers {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(SIZE * SIZE)
        val channels = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    }

    private var inputBuffers: InputBuffers? = null

    private fun materializeModelFile(): File? {
        for (assetName in CANDIDATE_MODEL_ASSETS) {
            val file = materializeAssetFile(assetName)
            if (file != null) return file
        }
        return null
    }

    private fun materializeAssetFile(assetName: String): File? = runCatching {
        val target = File(modelsDir, assetName)
        val expectedSize = runCatching {
            context.assets.openFd(assetName).use { it.length }
        }.getOrDefault(-1L)
        if (target.isFile && target.length() > 1_000_000L && (expectedSize <= 0L || target.length() == expectedSize)) {
            return@runCatching target
        }
        val tmp = File(modelsDir, "$assetName.tmp")
        context.assets.open(assetName).use { input ->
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
            OrtSession.SessionOptions().use { opts ->
                OnnxRuntimeSupport.configureSessionOptions(
                    opts,
                    intraOpThreads = 2,
                    minimizeMemory = true
                )
                val created = env.createSession(file.absolutePath, opts)
                inputName = created.inputNames.firstOrNull() ?: "input.1"
                outputNames = created.outputNames.toList()
                session = created
                created
            }
        } catch (oom: OutOfMemoryError) {
            Log.w("ScrfdFace", "SCRFD OOM — falling back to YuNet/BlazeFace", oom)
            null
        } catch (e: Exception) {
            Log.w("ScrfdFace", "SCRFD-2.5G unavailable, falling back to YuNet/BlazeFace", e)
            unavailable = true
            null
        }
    }

    /** Null denotes an unavailable detector; an empty list denotes a clean negative. */
    @Synchronized
    fun detect(
        source: Bitmap,
        minScore: Float = ScrfdFaceDecoder.DEFAULT_MIN_SCORE,
        contentSize: Int = SIZE,
        sourceTileScale: Float = 1f
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate>? {
        val detector = ensureSession() ?: return null
        if (outputNames.size < 9) return null
        return try {
            val work = inputBuffers ?: InputBuffers().also { inputBuffers = it }
            val scale = contentSize.toFloat() / maxOf(source.width, source.height).coerceAtLeast(1)
            val w = (source.width * scale).roundToInt().coerceIn(1, SIZE)
            val h = (source.height * scale).roundToInt().coerceIn(1, SIZE)
            val x = (SIZE - w) / 2
            val y = (SIZE - h) / 2
            val dst = Rect(x, y, x + w, y + h)
            work.bitmap.eraseColor(Color.BLACK)
            Canvas(work.bitmap).drawBitmap(source, null, dst, work.paint)
            work.bitmap.getPixels(work.pixels, 0, SIZE, 0, 0, SIZE, SIZE)

            val plane = SIZE * SIZE
            val invStd = 1f / 128f
            for (i in work.pixels.indices) {
                val rgb = work.pixels[i]
                work.channels.put(i, (((rgb ushr 16) and 255) - 127.5f) * invStd)
                work.channels.put(i + plane, (((rgb ushr 8) and 255) - 127.5f) * invStd)
                work.channels.put(i + 2 * plane, ((rgb and 255) - 127.5f) * invStd)
            }
            work.channels.rewind()

            OnnxTensor.createTensor(env, work.channels, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { tensor ->
                detector.run(mapOf(inputName to tensor)).use { result ->
                    val scoresByStride = HashMap<Int, FloatArray>(3)
                    val bboxesByStride = HashMap<Int, FloatArray>(3)
                    val kpsByStride = HashMap<Int, FloatArray>(3)
                    for ((_, rawVal) in result) {
                        val onnxTensor = rawVal as? OnnxTensor ?: continue
                        val shape = onnxTensor.info.shape
                        if (shape.size < 2) continue
                        val rows = shape[0].toInt()
                        val cols = shape[1].toInt()
                        val stride = when (rows) {
                            12800 -> 8
                            3200 -> 16
                            800 -> 32
                            else -> continue
                        }
                        val fb = onnxTensor.floatBuffer
                        val arr = FloatArray(fb.remaining()).also { fb.get(it) }
                        when (cols) {
                            1 -> scoresByStride[stride] = arr
                            4 -> bboxesByStride[stride] = arr
                            10 -> kpsByStride[stride] = arr
                        }
                    }
                    val layers = ArrayList<ScrfdFaceDecoder.StrideOutputs>(3)
                    for (stride in ScrfdFaceDecoder.STRIDES) {
                        val sc = scoresByStride[stride] ?: continue
                        val bb = bboxesByStride[stride] ?: continue
                        val kp = kpsByStride[stride] ?: continue
                        layers.add(ScrfdFaceDecoder.StrideOutputs(stride, sc, bb, kp))
                    }
                    if (layers.isEmpty()) return null
                    ScrfdFaceDecoder.decode(
                        strideOutputs = layers,
                        dstLeft = dst.left,
                        dstTop = dst.top,
                        dstWidth = dst.width(),
                        dstHeight = dst.height(),
                        sourceWidth = source.width,
                        sourceHeight = source.height,
                        minScore = minScore,
                        sourceTileScale = sourceTileScale
                    )
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w("ScrfdFace", "SCRFD inference OOM", oom)
            null
        } catch (e: Exception) {
            Log.w("ScrfdFace", "SCRFD-2.5G inference error", e)
            null
        }
    }

    /**
     * Full-frame detection with an automatic half-scale portrait pass when no face was found or a
     * giant close-up face fills the frame (`width >= 22%`), catching edge-cropped selfies cleanly.
     */
    fun detectPhoto(
        source: Bitmap,
        minScore: Float = ScrfdFaceDecoder.DEFAULT_MIN_SCORE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate>? {
        val full = detect(source, minScore = minScore, contentSize = SIZE) ?: return null
        if (full.isNotEmpty() && full.none { it.width >= source.width * 0.22f }) return full
        val portraits = detect(source, minScore = minScore, contentSize = SIZE / 2) ?: return full
        val w = source.width.toFloat().coerceAtLeast(1f)
        val h = source.height.toFloat().coerceAtLeast(1f)
        return full + portraits.filter { candidate ->
            val box = candidate.toNormalizedBox(w, h)
            full.none { PersonMemoryEngine.computeIoU(it.toNormalizedBox(w, h), box) >= 0.42f }
        }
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
        const val FLAGSHIP_MODEL_ASSET_NAME = "face_detection_scrfd_10g.onnx"
        const val MODEL_ASSET_NAME = "face_detection_scrfd_2.5g.onnx"
        private val CANDIDATE_MODEL_ASSETS = listOf(FLAGSHIP_MODEL_ASSET_NAME, MODEL_ASSET_NAME)
        private const val SIZE = ScrfdFaceDecoder.INPUT_SIZE
    }
}
