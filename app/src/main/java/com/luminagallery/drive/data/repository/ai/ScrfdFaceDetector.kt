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
import java.nio.FloatBuffer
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

    data class StrideBufferOutputs(
        val stride: Int,
        val scores: FloatBuffer,
        val bboxes: FloatBuffer,
        val kps: FloatBuffer
    )

    fun decodeBuffers(
        strideOutputs: List<StrideBufferOutputs>,
        dstLeft: Int,
        dstTop: Int,
        dstWidth: Int,
        dstHeight: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        minScore: Float = DEFAULT_MIN_SCORE,
        sourceTileScale: Float = 1f,
        inputSize: Int = INPUT_SIZE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        if (dstWidth <= 0 || dstHeight <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return emptyList()
        val sx = sourceWidth.toFloat() / dstWidth.toFloat()
        val sy = sourceHeight.toFloat() / dstHeight.toFloat()
        val sw = sourceWidth.toFloat()
        val sh = sourceHeight.toFloat()

        val raw = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(24)
        for (layer in strideOutputs) {
            val stride = layer.stride
            val cols = inputSize / stride
            val scores = layer.scores
            val bboxes = layer.bboxes
            val kps = layer.kps
            val totalAnchors = minOf(
                scores.remaining(),
                bboxes.remaining() / 4,
                kps.remaining() / 10,
                cols * cols * ANCHORS_PER_CELL
            )
            val sBase = scores.position()
            val bBase = bboxes.position()
            val kBase = kps.position()
            val strideF = stride.toFloat()
            for (idx in 0 until totalAnchors) {
                val score = scores.get(sBase + idx)
                if (!score.isFinite() || score < minScore) continue

                val cell = idx / ANCHORS_PER_CELL
                val ax = (cell % cols) * strideF
                val ay = (cell / cols) * strideF

                val bOff = bBase + idx * 4
                val l = ((ax - bboxes.get(bOff) * strideF - dstLeft) * sx).coerceIn(0f, sw)
                val t = ((ay - bboxes.get(bOff + 1) * strideF - dstTop) * sy).coerceIn(0f, sh)
                val r = ((ax + bboxes.get(bOff + 2) * strideF - dstLeft) * sx).coerceIn(0f, sw)
                val b = ((ay + bboxes.get(bOff + 3) * strideF - dstTop) * sy).coerceIn(0f, sh)
                if (r - l < 4f || b - t < 4f) continue

                val kOff = kBase + idx * 10
                fun point(n: Int) = FaceClusteringEngine.Point2D(
                    x = (ax + kps.get(kOff + 2 * n) * strideF - dstLeft) * sx,
                    y = (ay + kps.get(kOff + 2 * n + 1) * strideF - dstTop) * sy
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
                val estYaw = estimateYawFromFivePoints(rightEye, leftEye, nose, mouth)
                val estPitch = estimatePitchFromFivePoints(rightEye, leftEye, nose, mouth)

                raw.add(
                    FaceEmbeddingEngine.DetectedFaceCandidate(
                        left = l,
                        top = t,
                        right = r,
                        bottom = b,
                        eulerX = estPitch,
                        eulerY = estYaw,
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
            if (keptBoxes.indices.none { i ->
                    PersonMemoryEngine.computeIoU(keptBoxes[i], box) >= NMS_IOU_THRESHOLD &&
                        kept[i].canShareFaceLocation(face)
                }) {
                kept.add(face)
                keptBoxes.add(box)
            }
        }
        return kept
    }

    fun decode(
        strideOutputs: List<StrideOutputs>,
        dstLeft: Int,
        dstTop: Int,
        dstWidth: Int,
        dstHeight: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        minScore: Float = DEFAULT_MIN_SCORE,
        sourceTileScale: Float = 1f,
        inputSize: Int = INPUT_SIZE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        if (dstWidth <= 0 || dstHeight <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return emptyList()
        val sx = sourceWidth.toFloat() / dstWidth.toFloat()
        val sy = sourceHeight.toFloat() / dstHeight.toFloat()
        val sw = sourceWidth.toFloat()
        val sh = sourceHeight.toFloat()

        val raw = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(24)
        for (layer in strideOutputs) {
            val stride = layer.stride
            val cols = inputSize / stride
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
                // Keep predicted 5-point keypoints unclamped (display box is clamped above) so
                // tight edge-cropped selfies preserve exact 5-point Procrustes alignment geometry!
                fun point(n: Int) = FaceClusteringEngine.Point2D(
                    x = (ax + kps[kOff + 2 * n] * strideF - dstLeft) * sx,
                    y = (ay + kps[kOff + 2 * n + 1] * strideF - dstTop) * sy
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
                val estYaw = estimateYawFromFivePoints(rightEye, leftEye, nose, mouth)
                val estPitch = estimatePitchFromFivePoints(rightEye, leftEye, nose, mouth)

                raw.add(
                    FaceEmbeddingEngine.DetectedFaceCandidate(
                        left = l,
                        top = t,
                        right = r,
                        bottom = b,
                        eulerX = estPitch,
                        eulerY = estYaw,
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
            if (keptBoxes.indices.none { i ->
                    PersonMemoryEngine.computeIoU(keptBoxes[i], box) >= NMS_IOU_THRESHOLD &&
                        kept[i].canShareFaceLocation(face)
                }) {
                kept.add(face)
                keptBoxes.add(box)
            }
        }
        return kept
    }

    /**
     * Estimates head pitch (`eulerX` in degrees: positive = chin up, negative = looking down)
     * directly from SCRFD's 5-point landmarks in the roll-invariant eye-to-mouth frame, calibrated
     * against InsightFace's canonical 112x112 neutral ratio `0.495`. Fixes the blind spot where
     * looking-down adults detected only by SCRFD fooled baby geometry and frontal quality scoring.
     */
    internal fun estimatePitchFromFivePoints(
        eyeA: FaceClusteringEngine.Point2D,
        eyeB: FaceClusteringEngine.Point2D,
        nose: FaceClusteringEngine.Point2D,
        mouthMid: FaceClusteringEngine.Point2D
    ): Float {
        val midEyeX = (eyeA.x + eyeB.x) * 0.5f
        val midEyeY = (eyeA.y + eyeB.y) * 0.5f
        val ex = eyeB.x - eyeA.x
        val ey = eyeB.y - eyeA.y
        val span = hypot(ex, ey)
        if (span < 2f) return 0f
        val ux = ex / span
        val uy = ey / span
        val mx = mouthMid.x - midEyeX
        val my = mouthMid.y - midEyeY
        var vx = -uy
        var vy = ux
        if (mx * vx + my * vy < 0f) {
            vx = -vx
            vy = -vy
        }
        val dEn = (nose.x - midEyeX) * vx + (nose.y - midEyeY) * vy
        val dNm = (mouthMid.x - nose.x) * vx + (mouthMid.y - nose.y) * vy
        val total = dEn + dNm
        if (total < 2f) return 0f
        // Continuous clamped ratio eliminates +/-45 deg discontinuity cliffs when looking sharply down/up
        val ratio = (dEn / total).coerceIn(0.08f, 0.92f)
        val excess = ratio - 0.495f
        // Damp upper-ratio negative pitch above +0.065 (where wide smiles lift mouth corners
        // toward the nose tip) so frontal smiling selfies don't falsely saturate past -42 deg!
        val scaled = if (excess > 0.065f) 0.065f + (excess - 0.065f) * 0.55f else excess
        return (-140f * scaled).coerceIn(-45f, 45f)
    }

    /**
     * Bounded projective `atan` yaw estimator anchored by BOTH inter-ocular span and yaw-invariant
     * eye-to-mouth vertical span. Prevents normal 35–48 deg 3/4 turns (whose horizontal eye span
     * foreshortens by `cos(theta)`) from blowing up linearly and saturating at `±65 deg`, while
     * still mapping genuine ear-only steep profiles cleanly into `60..68 deg`!
     */
    internal fun estimateYawFromFivePoints(
        eyeA: FaceClusteringEngine.Point2D,
        eyeB: FaceClusteringEngine.Point2D,
        nose: FaceClusteringEngine.Point2D,
        mouthMid: FaceClusteringEngine.Point2D
    ): Float {
        val midEyeX = (eyeA.x + eyeB.x) * 0.5f
        val midEyeY = (eyeA.y + eyeB.y) * 0.5f
        val ex = eyeB.x - eyeA.x
        val ey = eyeB.y - eyeA.y
        val eyeSpan = hypot(ex, ey).coerceAtLeast(1f)
        val vSpan = hypot(mouthMid.x - midEyeX, mouthMid.y - midEyeY).coerceAtLeast(1f)
        val denom = maxOf(eyeSpan * 0.55f, vSpan * 0.24f).coerceAtLeast(1f)
        if (eyeSpan >= vSpan * 0.32f) {
            val ux = ex / eyeSpan
            val uy = ey / eyeSpan
            val noseProj = (nose.x - midEyeX) * ux + (nose.y - midEyeY) * uy
            return Math.toDegrees(kotlin.math.atan((noseProj / denom).toDouble())).toFloat().coerceIn(-68f, 68f)
        }
        // In steep side profiles, both predicted eyes collapse onto the same point so `(eyeB - eyeA)`
        // tilts vertically or flips sign asymmetrically. Project nose onto the roll-invariant axis
        // perpendicular to the eye-to-mouth midline instead!
        val vx = (mouthMid.x - midEyeX) / vSpan
        val vy = (mouthMid.y - midEyeY) / vSpan
        val hx = vy
        val hy = -vx
        val noseProj = (nose.x - midEyeX) * hx + (nose.y - midEyeY) * hy
        val noseYaw = Math.toDegrees(kotlin.math.atan((noseProj / denom).toDouble())).toFloat()
        if (eyeSpan < vSpan * 0.25f) {
            val collapseRatio = ((0.25f - eyeSpan / vSpan) / 0.25f).coerceIn(0f, 1f)
            val minCollapsedYaw = 46f + collapseRatio * 16f
            val sign = if (noseProj < 0f) -1f else 1f
            return (sign * maxOf(kotlin.math.abs(noseYaw), minCollapsedYaw)).coerceIn(-68f, 68f)
        }
        return noseYaw.coerceIn(-68f, 68f)
    }

    /**
     * Confidence- and resolution-weighted 5-point landmark fusion (WBF) for two overlapping
     * **same-schema SCRFD** detections (`conf >= 0.52f`, strictly never mixing ML Kit's lower
     * `NOSE_BASE` with SCRFD's pronasale!). Cuts 1–2 px alignment jitter on small group faces.
     */
    internal fun fuseSameSchemaScrfdCandidates(
        a: FaceEmbeddingEngine.DetectedFaceCandidate,
        b: FaceEmbeddingEngine.DetectedFaceCandidate
    ): FaceEmbeddingEngine.DetectedFaceCandidate? {
        if (!a.hasScrfdGeometry || !b.hasScrfdGeometry) return null
        val confA = a.scrfdConfidence ?: return null
        val confB = b.scrfdConfidence ?: return null
        if (confA < 0.52f || confB < 0.52f) return null
        val leA = a.leftEye ?: return null
        val reA = a.rightEye ?: return null
        val nA = a.nose ?: return null
        val mlA = a.mouthLeft ?: return null
        val mrA = a.mouthRight ?: return null
        val leB = b.leftEye ?: return null
        val reB = b.rightEye ?: return null
        val nB = b.nose ?: return null
        val mlB = b.mouthLeft ?: return null
        val mrB = b.mouthRight ?: return null

        val eyeDist = hypot(leA.x - reA.x, leA.y - reA.y)
        if (eyeDist < 3f) return null
        val maxDrift = eyeDist * 0.25f
        fun dist(p1: FaceClusteringEngine.Point2D, p2: FaceClusteringEngine.Point2D): Float =
            hypot(p1.x - p2.x, p1.y - p2.y)
        if (dist(leA, leB) > maxDrift ||
            dist(reA, reB) > maxDrift ||
            dist(nA, nB) > maxDrift ||
            dist(mlA, mlB) > maxDrift * 1.4f ||
            dist(mrA, mrB) > maxDrift * 1.4f
        ) {
            return null
        }

        val wA = confA * confA * a.sourceTileScale.coerceIn(0.5f, 2.5f)
        val wB = confB * confB * b.sourceTileScale.coerceIn(0.5f, 2.5f)
        val invW = 1f / (wA + wB).coerceAtLeast(1e-6f)
        fun blend(p1: FaceClusteringEngine.Point2D, p2: FaceClusteringEngine.Point2D) =
            FaceClusteringEngine.Point2D(
                x = (p1.x * wA + p2.x * wB) * invW,
                y = (p1.y * wA + p2.y * wB) * invW
            )

        val fLe = blend(leA, leB)
        val fRe = blend(reA, reB)
        val fNose = blend(nA, nB)
        val fMl = blend(mlA, mlB)
        val fMr = blend(mrA, mrB)
        val fMouth = FaceClusteringEngine.Point2D((fMl.x + fMr.x) * 0.5f, (fMl.y + fMr.y) * 0.5f)
        val roll = FaceClusteringEngine.computeUprightEyeRollDegrees(fRe, fLe, fNose, fMouth, maxAbsDegrees = 180f)
        val estYaw = estimateYawFromFivePoints(fRe, fLe, fNose, fMouth)
        val pitch = estimatePitchFromFivePoints(fRe, fLe, fNose, fMouth)
        val base = if (wB > wA) b else a
        return base.copy(
            left = (a.left * wA + b.left * wB) * invW,
            top = (a.top * wA + b.top * wB) * invW,
            right = (a.right * wA + b.right * wB) * invW,
            bottom = (a.bottom * wA + b.bottom * wB) * invW,
            eulerX = pitch,
            eulerY = estYaw,
            eulerZ = -roll,
            leftEye = fLe,
            rightEye = fRe,
            nose = fNose,
            mouthLeft = fMl,
            mouthRight = fMr,
            sourceTileScale = maxOf(a.sourceTileScale, b.sourceTileScale),
            scrfdConfidence = maxOf(confA, confB),
            hasScrfdGeometry = true
        )
    }

    /**
     * Only run the secondary `320×320` portrait pass when:
     *  - full `640×640` detection found 0 faces and [allowHalfScaleOnEmpty] is true, OR
     *  - no face crossed [DEFAULT_MIN_SCORE], OR
     *  - a giant close-up (`>= 22%` width/height) or border-clipped close-up (`>= 12%`) exists.
     * Skips redundant `320×320` inference on normal group and full-body photos.
     */
    internal fun shouldRunHalfScalePortraitPass(
        sourceWidth: Float,
        sourceHeight: Float,
        fullHits: List<FaceEmbeddingEngine.DetectedFaceCandidate>,
        allowHalfScaleOnEmpty: Boolean
    ): Boolean {
        if (sourceWidth <= 0f || sourceHeight <= 0f) return false
        if (fullHits.isEmpty()) return allowHalfScaleOnEmpty
        val hasStrongFullHit = fullHits.any { (it.scrfdConfidence ?: 0f) >= DEFAULT_MIN_SCORE }
        if (!hasStrongFullHit) return true
        val hasGiantCloseup = fullHits.any {
            it.width >= sourceWidth * 0.22f || it.height >= sourceHeight * 0.22f
        }
        if (hasGiantCloseup) return true
        return fullHits.any {
            it.width >= sourceWidth * 0.12f && (
                it.left <= sourceWidth * 0.025f ||
                    it.right >= sourceWidth * 0.975f ||
                    it.top <= sourceHeight * 0.025f ||
                    it.bottom >= sourceHeight * 0.975f
                )
        }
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
internal class ScrfdFaceDetector(private val context: Context, private val compactOnly: Boolean = false) {

    private val env get() = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "input.1"
    private var outputNames: List<String> = emptyList()
    private var unavailable = false
    private var loadedModelName: String? = null
    private var qnnStatic640Session: OrtSession? = null
    private var qnnStatic640InputName: String = "input.1"
    private var qnnStatic640OutputNames: List<String> = emptyList()
    private var qnnStatic640InitAttempted = false
    private var qnnStatic640ModelName: String? = null

    val activeModelAssetName: String
        get() = if (compactOnly) MODEL_ASSET_NAME else CANDIDATE_MODEL_ASSETS.firstOrNull { hasAsset(it) } ?: MODEL_ASSET_NAME

    val isUsingQnnNpu: Boolean
        get() {
            val model = qnnStatic640ModelName ?: activeModelAssetName
            return !compactOnly && OnnxRuntimeSupport.isQnnHtpActiveFor("${model}#qnn640")
        }

    val isUsingWebGpu: Boolean
        get() = !compactOnly && OnnxRuntimeSupport.isWebGpuActiveFor(loadedModelName ?: activeModelAssetName)

    val isHardwareAccelerated: Boolean
        get() = isUsingQnnNpu || isUsingWebGpu

    fun hasModelFile(): Boolean = hasAsset(activeModelAssetName)

    private fun hasAsset(assetName: String): Boolean =
        AiModelStorage.hasModel(context, assetName, minBytes = 1_000_000L)

    fun onModelPackUpdated() {
        synchronized(this) {
            val desired = activeModelAssetName
            if (session != null && loadedModelName != desired) {
                runCatching { session?.close() }
                session = null
                loadedModelName = null
            }
            if (qnnStatic640Session != null && qnnStatic640ModelName != desired) {
                runCatching { qnnStatic640Session?.close() }
                qnnStatic640Session = null
                qnnStatic640ModelName = null
            }
            if (session == null) {
                unavailable = false
            }
            if (qnnStatic640Session == null) {
                qnnStatic640InitAttempted = false
            }
        }
    }

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private class InputBuffers(val size: Int) {
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val pixels = IntArray(size * size)
        val channelArr = FloatArray(size * size * 3)
        val channels = ByteBuffer.allocateDirect(size * size * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dst = Rect()
    }

    private var inputBuffers640: InputBuffers? = null
    private var inputBuffers320: InputBuffers? = null
    private var groupBuffers: InputBuffers? = null
    private var reusableHalfBitmap: Bitmap? = null
    private var reusableHalfCanvas: Canvas? = null
    private val reusableHalfDst = Rect()
    private val reusableHalfPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    private fun buffersForSize(inputSize: Int): InputBuffers = if (inputSize == HALF_INPUT_SIZE) {
        inputBuffers320 ?: InputBuffers(HALF_INPUT_SIZE).also { inputBuffers320 = it }
    } else if (inputSize == GROUP_SIZE) {
        groupBuffers ?: InputBuffers(GROUP_SIZE).also { groupBuffers = it }
    } else {
        inputBuffers640 ?: InputBuffers(SIZE).also { inputBuffers640 = it }
    }

    private fun materializeModelFile(): File? {
        if (compactOnly) return materializeAssetFile(MODEL_ASSET_NAME)
        for (assetName in CANDIDATE_MODEL_ASSETS) {
            val file = materializeAssetFile(assetName)
            if (file != null) return file
        }
        return null
    }

    private fun materializeAssetFile(assetName: String): File? =
        AiModelStorage.resolveModelFile(context, assetName, minBytes = 1_000_000L)

    private fun ensureSession(): OrtSession? {
        session?.let { return it }
        if (unavailable) return null
        val candidates = if (compactOnly) listOf(MODEL_ASSET_NAME) else CANDIDATE_MODEL_ASSETS
        var hitOom = false
        for (assetName in candidates) {
            val file = materializeAssetFile(assetName) ?: continue
            try {
                val created = OnnxRuntimeSupport.createSessionWithFallback(
                    env = env,
                    modelPath = file.absolutePath,
                    intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                    enableXnnpack = false,
                    enableNnapi = false,
                    isQuantizedInt8 = false,
                    hasStaticShape = false,
                    minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                    enableWebGpu = !compactOnly,
                    context = context,
                    modelKey = file.name,
                    gpuVerifier = if (!compactOnly) { sess -> verifyScrfdWebGpuSession(sess) } else null
                )
                inputName = created.inputNames.firstOrNull() ?: "input.1"
                outputNames = created.outputNames.toList()
                loadedModelName = file.name
                session = created
                return created
            } catch (oom: OutOfMemoryError) {
                hitOom = true
                Log.w("ScrfdFace", "SCRFD ($assetName) OOM — trying fallback", oom)
            } catch (e: Exception) {
                Log.w("ScrfdFace", "SCRFD ($assetName) unavailable — trying fallback", e)
            }
        }
        if (!hitOom) unavailable = true
        return null
    }

    private fun verifyScrfdWebGpuSession(sess: OrtSession): Boolean {
        val verifyIn = sess.inputNames.firstOrNull() ?: "input.1"
        if (sess.outputNames.size < 9) return false
        for (side in intArrayOf(SIZE, HALF_INPUT_SIZE)) {
            val s8Rows = (side / 8) * (side / 8) * 2
            val s16Rows = (side / 16) * (side / 16) * 2
            val s32Rows = (side / 32) * (side / 32) * 2
            val expectedRows = setOf(s8Rows, s16Rows, s32Rows)
            val count = 3 * side * side
            val buf: FloatBuffer = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
            for (i in 0 until count) buf.put((i % 29 - 14) * 0.06f)
            buf.rewind()
            val ok = OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, side.toLong(), side.toLong())).use { t ->
                sess.run(mapOf(verifyIn to t)).use { result ->
                    val seenCols = HashMap<Int, MutableSet<Int>>(3)
                    for ((_, rawVal) in result) {
                        val onnxTensor = rawVal as? OnnxTensor ?: continue
                        val shape = onnxTensor.info.shape
                        if (shape.size < 2) return@use false
                        val rows = shape[0].toInt()
                        val cols = shape[1].toInt()
                        if (rows !in expectedRows || (cols != 1 && cols != 4 && cols != 10)) return@use false
                        val fb = onnxTensor.floatBuffer
                        val checkLen = minOf(fb.remaining(), 256)
                        for (i in 0 until checkLen) {
                            if (!fb.get(i).isFinite()) return@use false
                        }
                        seenCols.getOrPut(rows) { HashSet() }.add(cols)
                    }
                    expectedRows.all { r -> seenCols[r]?.containsAll(listOf(1, 4, 10)) == true }
                }
            }
            if (!ok) return false
        }
        return true
    }

    private fun ensureQnnStatic640Session(): OrtSession? {
        if (compactOnly) return null
        qnnStatic640Session?.let { return it }
        if (qnnStatic640InitAttempted) return null
        qnnStatic640InitAttempted = true
        if (!OnnxRuntimeSupport.isQualcommSnapdragonDevice(context)) return null
        val file = materializeModelFile() ?: return null
        if (file.name != FLAGSHIP_MODEL_ASSET_NAME) return null
        val qnnKey = "${file.name}#qnn640"
        return runCatching {
            val created = OnnxRuntimeSupport.createSessionWithFallback(
                env = env,
                modelPath = file.absolutePath,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                enableXnnpack = false,
                enableNnapi = false,
                isQuantizedInt8 = false,
                hasStaticShape = true,
                minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                enableWebGpu = false,
                context = context,
                modelKey = qnnKey,
                enableQnnHtp = true,
                // SCRFD-10G uses symbolic dim_param "?" for both H and W -> lock strictly to 640x640
                qnnSymbolicDims = mapOf("?" to SIZE.toLong()),
                qnnVerifier = { qnnSess -> verifyScrfdQnn640Session(file.absolutePath, qnnSess) }
            )
            if (OnnxRuntimeSupport.isQnnHtpActiveFor(qnnKey)) {
                qnnStatic640InputName = created.inputNames.firstOrNull() ?: "input.1"
                qnnStatic640OutputNames = created.outputNames.toList()
                qnnStatic640ModelName = file.name
                qnnStatic640Session = created
                created
            } else {
                // QNN fell back to CPU; close redundant duplicate session and use standard dynamic session
                runCatching { created.close() }
                null
            }
        }.onFailure { err ->
            Log.d("ScrfdFace", "SCRFD static 640 QNN unavailable: ${err.message}")
        }.getOrNull()
    }

    private fun verifyScrfdQnn640Session(modelPath: String, qnnSess: OrtSession): Boolean {
        if (qnnSess.outputNames.size < 9) return false
        val s8Rows = (SIZE / 8) * (SIZE / 8) * 2
        val s16Rows = (SIZE / 16) * (SIZE / 16) * 2
        val s32Rows = (SIZE / 32) * (SIZE / 32) * 2
        val expectedRows = setOf(s8Rows, s16Rows, s32Rows)
        val count = 3 * SIZE * SIZE
        val buf: FloatBuffer = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (i in 0 until count) buf.put((i % 29 - 14) * 0.06f)
        return OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
            env = env,
            modelPath = modelPath,
            accelSession = qnnSess,
            isQuantizedInt8 = false,
            extractVector = { sess ->
                val inKey = sess.inputNames.firstOrNull() ?: "input.1"
                buf.rewind()
                OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, SIZE.toLong(), SIZE.toLong())).use { t ->
                    sess.run(mapOf(inKey to t)).use { result ->
                        val seenCols = HashMap<Int, MutableSet<Int>>(3)
                        val scoreBuffers = HashMap<Int, FloatArray>(3)
                        for ((_, rawVal) in result) {
                            val onnxTensor = rawVal as? OnnxTensor ?: continue
                            val shape = onnxTensor.info.shape
                            if (shape.size < 2) return@use null
                            val rows = shape[0].toInt()
                            val cols = shape[1].toInt()
                            if (rows !in expectedRows || (cols != 1 && cols != 4 && cols != 10)) return@use null
                            val fb = onnxTensor.floatBuffer
                            if (cols == 1) {
                                val arr = FloatArray(minOf(fb.remaining(), rows))
                                fb.get(arr)
                                if (!arr.all { it.isFinite() }) return@use null
                                scoreBuffers[rows] = arr
                            } else {
                                val checkLen = minOf(fb.remaining(), 256)
                                for (i in 0 until checkLen) {
                                    if (!fb.get(i).isFinite()) return@use null
                                }
                            }
                            seenCols.getOrPut(rows) { HashSet() }.add(cols)
                        }
                        if (!expectedRows.all { r -> seenCols[r]?.containsAll(listOf(1, 4, 10)) == true }) {
                            return@use null
                        }
                        val total = s8Rows + s16Rows + s32Rows
                        val combined = FloatArray(total)
                        var off = 0
                        for (r in intArrayOf(s8Rows, s16Rows, s32Rows)) {
                            val part = scoreBuffers[r] ?: return@use null
                            System.arraycopy(part, 0, combined, off, part.size)
                            off += part.size
                        }
                        combined
                    }
                }
            },
            minCosine = 0.995f,
            maxNormRelDiff = 0.03f,
            maxSpeedRatio = 0.90
        )
    }

    /** Null denotes an unavailable detector; an empty list denotes a clean negative. */
    @Synchronized
    fun detect(
        source: Bitmap,
        minScore: Float = ScrfdFaceDecoder.DEFAULT_MIN_SCORE,
        contentSize: Int = SIZE,
        sourceTileScale: Float = 1f,
        inputSize: Int = SIZE
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate>? {
        val effInputSize = when {
            inputSize == HALF_INPUT_SIZE -> HALF_INPUT_SIZE
            inputSize == GROUP_SIZE -> GROUP_SIZE
            else -> SIZE
        }
        // Route 640x640 strictly to verified static Hexagon HTP NPU session on Snapdragon when active;
        // 320x320 and 960x960 always stay on the dynamic WebGPU/CPU session.
        val useQnn640 = effInputSize == SIZE && !compactOnly && ensureQnnStatic640Session() != null
        val detector = if (useQnn640) qnnStatic640Session else ensureSession()
        if (detector == null) return null
        val activeInputName = if (useQnn640) qnnStatic640InputName else inputName
        val activeOutputNames = if (useQnn640) qnnStatic640OutputNames else outputNames
        if (activeOutputNames.size < 9) return null
        val effContentSize = contentSize.coerceIn(1, effInputSize)
        return try {
            val work = buffersForSize(effInputSize)
            val scale = effContentSize.toFloat() / maxOf(source.width, source.height).coerceAtLeast(1)
            val w = (source.width * scale).roundToInt().coerceIn(1, effInputSize)
            val h = (source.height * scale).roundToInt().coerceIn(1, effInputSize)
            val x = (effInputSize - w) / 2
            val y = (effInputSize - h) / 2
            val dst = work.dst
            dst.set(x, y, x + w, y + h)
            work.bitmap.eraseColor(Color.BLACK)
            if (maxOf(source.width, source.height) > effContentSize * 2) {
                val halfW = (source.width / 2).coerceAtLeast(1)
                val halfH = (source.height / 2).coerceAtLeast(1)
                val halfBmp = reusableHalfBitmap?.takeIf {
                    !it.isRecycled && it.width == halfW && it.height == halfH
                } ?: run {
                    reusableHalfBitmap?.recycle()
                    Bitmap.createBitmap(halfW, halfH, Bitmap.Config.ARGB_8888).also {
                        reusableHalfBitmap = it
                        reusableHalfCanvas = Canvas(it)
                    }
                }
                val halfCanvas = reusableHalfCanvas ?: Canvas(halfBmp).also { reusableHalfCanvas = it }
                reusableHalfDst.set(0, 0, halfW, halfH)
                halfCanvas.drawBitmap(source, null, reusableHalfDst, reusableHalfPaint)
                work.canvas.drawBitmap(halfBmp, null, dst, work.paint)
            } else {
                work.canvas.drawBitmap(source, null, dst, work.paint)
            }
            work.bitmap.getPixels(work.pixels, 0, effInputSize, 0, 0, effInputSize, effInputSize)

            val plane = effInputSize * effInputSize
            val plane2 = plane * 2
            val invStd = 1f / 128f
            val pixels = work.pixels
            val arr = work.channelArr
            for (i in pixels.indices) {
                val rgb = pixels[i]
                arr[i] = (((rgb ushr 16) and 255) - 127.5f) * invStd
                arr[i + plane] = (((rgb ushr 8) and 255) - 127.5f) * invStd
                arr[i + plane2] = ((rgb and 255) - 127.5f) * invStd
            }
            work.channels.clear()
            work.channels.put(arr)
            work.channels.rewind()

            val s8Rows = (effInputSize / 8) * (effInputSize / 8) * 2
            val s16Rows = (effInputSize / 16) * (effInputSize / 16) * 2
            val s32Rows = (effInputSize / 32) * (effInputSize / 32) * 2
            OnnxTensor.createTensor(env, work.channels, longArrayOf(1, 3, effInputSize.toLong(), effInputSize.toLong())).use { tensor ->
                detector.run(mapOf(activeInputName to tensor)).use { result ->
                    val scoresByStride = HashMap<Int, FloatBuffer>(3)
                    val bboxesByStride = HashMap<Int, FloatBuffer>(3)
                    val kpsByStride = HashMap<Int, FloatBuffer>(3)
                    for ((_, rawVal) in result) {
                        val onnxTensor = rawVal as? OnnxTensor ?: continue
                        val shape = onnxTensor.info.shape
                        if (shape.size < 2) continue
                        val rows = shape[0].toInt()
                        val cols = shape[1].toInt()
                        val stride = when (rows) {
                            s8Rows -> 8
                            s16Rows -> 16
                            s32Rows -> 32
                            else -> continue
                        }
                        val fb = onnxTensor.floatBuffer
                        when (cols) {
                            1 -> scoresByStride[stride] = fb
                            4 -> bboxesByStride[stride] = fb
                            10 -> kpsByStride[stride] = fb
                        }
                    }
                    val layers = ArrayList<ScrfdFaceDecoder.StrideBufferOutputs>(3)
                    for (stride in ScrfdFaceDecoder.STRIDES) {
                        val sc = scoresByStride[stride] ?: continue
                        val bb = bboxesByStride[stride] ?: continue
                        val kp = kpsByStride[stride] ?: continue
                        layers.add(ScrfdFaceDecoder.StrideBufferOutputs(stride, sc, bb, kp))
                    }
                    if (layers.isEmpty()) return null
                    ScrfdFaceDecoder.decodeBuffers(
                        strideOutputs = layers,
                        dstLeft = dst.left,
                        dstTop = dst.top,
                        dstWidth = dst.width(),
                        dstHeight = dst.height(),
                        sourceWidth = source.width,
                        sourceHeight = source.height,
                        minScore = minScore,
                        sourceTileScale = sourceTileScale,
                        inputSize = effInputSize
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
     * Full-frame detection with an automatic 320x320 portrait pass (3.75x faster than 640x640)
     * when no face was found (if [allowHalfScaleOnEmpty]) or a giant close-up face fills the frame
     * (`width >= 22%`), catching edge-cropped selfies cleanly while skipping empty non-person scenes.
     */
    fun detectPhoto(
        source: Bitmap,
        minScore: Float = ScrfdFaceDecoder.DEFAULT_MIN_SCORE,
        allowHalfScaleOnEmpty: Boolean = true
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate>? {
        val full = detect(source, minScore = minScore, contentSize = SIZE, inputSize = SIZE) ?: return null
        if (!ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = source.width.toFloat(),
                sourceHeight = source.height.toFloat(),
                fullHits = full,
                allowHalfScaleOnEmpty = allowHalfScaleOnEmpty
            )
        ) {
            return full
        }
        val portraits = detect(
            source = source,
            minScore = minScore,
            contentSize = HALF_INPUT_SIZE,
            sourceTileScale = 0.5f,
            inputSize = HALF_INPUT_SIZE
        ) ?: return full
        val w = source.width.toFloat().coerceAtLeast(1f)
        val h = source.height.toFloat().coerceAtLeast(1f)
        // Prefer whichever scale achieved the higher SCRFD confidence when detections overlap!
        val merged = full.toMutableList()
        for (candidate in portraits) {
            val box = candidate.toNormalizedBox(w, h)
            val overlapIdx = merged.indexOfFirst {
                PersonMemoryEngine.computeIoU(it.toNormalizedBox(w, h), box) >= 0.42f &&
                    it.canShareFaceLocation(candidate)
            }
            if (overlapIdx < 0) {
                merged.add(candidate)
            } else {
                val existing = merged[overlapIdx]
                val fused = ScrfdFaceDecoder.fuseSameSchemaScrfdCandidates(existing, candidate)
                if (fused != null) {
                    merged[overlapIdx] = fused
                } else if ((candidate.scrfdConfidence ?: 0f) > (existing.scrfdConfidence ?: 0f) + 0.04f) {
                    merged[overlapIdx] = candidate
                }
            }
        }
        return merged
    }

    @Synchronized
    fun releaseGroupBuffers() {
        groupBuffers?.bitmap?.recycle()
        groupBuffers = null
        reusableHalfBitmap?.recycle()
        reusableHalfBitmap = null
        reusableHalfCanvas = null
    }

    @Synchronized
    fun close() {
        val prevLoaded = loadedModelName
        val prevQnn = qnnStatic640ModelName
        runCatching { session?.close() }
        session = null
        loadedModelName = null
        prevLoaded?.let(OnnxRuntimeSupport::clearActiveModelKey)
        runCatching { qnnStatic640Session?.close() }
        qnnStatic640Session = null
        qnnStatic640InitAttempted = false
        qnnStatic640ModelName = null
        prevQnn?.let { OnnxRuntimeSupport.clearActiveModelKey("${it}#qnn640") }
        unavailable = false
        inputBuffers640?.bitmap?.recycle()
        inputBuffers640 = null
        inputBuffers320?.bitmap?.recycle()
        inputBuffers320 = null
        groupBuffers?.bitmap?.recycle()
        groupBuffers = null
        reusableHalfBitmap?.recycle()
        reusableHalfBitmap = null
        reusableHalfCanvas = null
    }

    companion object {
        const val FLAGSHIP_MODEL_ASSET_NAME = "face_detection_scrfd_10g.onnx"
        const val MODEL_ASSET_NAME = "face_detection_scrfd_2.5g.onnx"
        private val CANDIDATE_MODEL_ASSETS = listOf(FLAGSHIP_MODEL_ASSET_NAME, MODEL_ASSET_NAME)
        private const val SIZE = ScrfdFaceDecoder.INPUT_SIZE
        internal const val HALF_INPUT_SIZE = 320
        const val GROUP_SIZE = 960
    }
}
