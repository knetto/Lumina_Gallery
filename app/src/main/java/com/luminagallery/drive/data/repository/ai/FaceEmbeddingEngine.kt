package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 100% offline on-device face-embedding engine powered by InsightFace `w600k_mbf.onnx`
 * (WebFace600K ArcFace 512-dim backbone on ONNX Runtime):
 *  - Extracts the ONNX file once to `noBackupFilesDir/models/` so the runtime memory-maps weights
 *    without holding duplicate heap copies.
 *  - Warps each face via exact 5-point InsightFace Procrustes similarity alignment onto
 *    canonical `112x112` landmark positions (fixing eye-order roll inversion!).
 *  - Feeds NCHW `[1, 3, 112, 112]` float32 RGB normalized via `(px - 127.5f) / 127.5f`, matching
 *    InsightFace / Immich `buffalo_s` bit-for-bit.
 *  - Runs horizontal-flip & optional multi-scale Test-Time Augmentation (TTA) averaging + L2
 *    normalization for dramatically higher recognition accuracy across poses, glasses, lighting,
 *    and age gaps.
 */
class FaceEmbeddingEngine(private val context: Context) {

    private val inferenceLock = Any()
    private var ortEnv: OrtEnvironment? = null
    @Volatile private var ortSession: OrtSession? = null
    @Volatile private var inputName: String = "input.1"
    @Volatile private var inputWidth: Int = DEFAULT_INPUT_SIZE
    @Volatile private var inputHeight: Int = DEFAULT_INPUT_SIZE
    @Volatile private var outputDim: Int = DEFAULT_EMBEDDING_DIM
    @Volatile private var supportsDynamicBatch: Boolean = false
    private var initAttempted: Boolean = false
    @Volatile private var loadedModelName: String? = null
    private var reusablePixels: IntArray? = null
    private var reusableNchwArr: FloatArray? = null
    private var reusableNchw1: FloatBuffer? = null
    private var reusableNchw2: FloatBuffer? = null
    private var reusableNchw4: FloatBuffer? = null
    private var reusableNchwBatch: FloatBuffer? = null

    val activeModelAssetName: String
        get() = CANDIDATE_MODEL_ASSETS.firstOrNull { hasAsset(it) } ?: MODEL_ASSET_NAME

    val isAdaFace101Active: Boolean
        get() = (loadedModelName ?: activeModelAssetName) == ADAFACE_101_ASSET_NAME

    val isUsingWebGpu: Boolean
        get() = OnnxRuntimeSupport.isWebGpuActiveFor(loadedModelName ?: activeModelAssetName)

    val isUsingQnnNpu: Boolean
        get() = OnnxRuntimeSupport.isQnnHtpActiveFor(loadedModelName ?: activeModelAssetName)

    /** True when dynamic batching is available so multi-face group chunks run in 1 dispatch on WebGPU or CPU. */
    val isMultiFaceBatchPreferred: Boolean
        get() = supportsDynamicBatch && !isUsingQnnNpu

    val isFlagshipR50Active: Boolean
        get() {
            val effective = loadedModelName ?: activeModelAssetName
            return effective == ADAFACE_101_ASSET_NAME ||
                effective == FLAGSHIP_R100_QUANT_ASSET_NAME ||
                effective == FLAGSHIP_R100_MODEL_ASSET_NAME ||
                effective == FLAGSHIP_MODEL_ASSET_NAME
        }

    val isFlagshipR100Active: Boolean
        get() {
            val effective = loadedModelName ?: activeModelAssetName
            return effective == ADAFACE_101_ASSET_NAME ||
                effective == FLAGSHIP_R100_QUANT_ASSET_NAME ||
                effective == FLAGSHIP_R100_MODEL_ASSET_NAME
        }

    data class EmbeddingWithNorm(
        val embedding: FloatArray,
        val rawFeatureNorm: Float,
        val isFlagshipR50: Boolean,
        val isFlagshipR100: Boolean = false,
        val flipConsistencyCosine: Float = -1f
    )

    private fun hasAsset(assetName: String): Boolean =
        AiModelStorage.hasModel(context, assetName, minBytes = 1_000_000L)

    fun onModelPackUpdated() {
        synchronized(inferenceLock) {
            val targetName = activeModelAssetName
            if (ortSession != null && loadedModelName != targetName) {
                loadedModelName?.let { OnnxRuntimeSupport.clearActiveModelKey(it) }
                runCatching { ortSession?.close() }
                ortSession = null
                loadedModelName = null
            }
            if (ortSession == null) {
                initAttempted = false
            }
        }
    }

    val faceCropsDir: File by lazy {
        File(context.noBackupFilesDir, "face_crops").apply { mkdirs() }
    }

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private fun ensureSession(): OrtSession? {
        if (ortSession != null) return ortSession
        synchronized(inferenceLock) {
            if (ortSession != null) return ortSession
            if (initAttempted) return null
            initAttempted = true
            val env = OrtEnvironment.getEnvironment()
            for (candidateAsset in CANDIDATE_MODEL_ASSETS) {
                val modelFile = materializeModelFile(candidateAsset) ?: continue
                val opened = runCatching {
                    val tryQnn = candidateAsset == ADAFACE_101_ASSET_NAME ||
                        candidateAsset == FLAGSHIP_R100_QUANT_ASSET_NAME
                    // Dynamic batch ('None' -> batch 1, 2, or 4) + PRelu/BN layers run on Hexagon HTP
                    // (static batch=2), verified WebGPU Vulkan GPU, or ARM64 MLAS CPU without XNNPACK bloat.
                    val session = OnnxRuntimeSupport.createSessionWithFallback(
                        env = env,
                        modelPath = modelFile.absolutePath,
                        intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                        enableXnnpack = false,
                        enableNnapi = false,
                        isQuantizedInt8 = false,
                        hasStaticShape = false,
                        minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                        enableWebGpu = true,
                        context = context,
                        modelKey = modelFile.name,
                        enableQnnHtp = tryQnn,
                        qnnSymbolicDims = if (tryQnn) mapOf("batch_size" to 2L) else emptyMap(),
                        qnnVerifier = if (tryQnn) {
                            { qnnSess ->
                                val verifyIn = qnnSess.inputNames.firstOrNull() ?: "input"
                                val inInfo = qnnSess.inputInfo[verifyIn]?.info as? TensorInfo
                                val shape = inInfo?.shape
                                val vh = shape?.getOrNull(2)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_SIZE
                                val vw = shape?.getOrNull(3)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_SIZE
                                val count = 2 * 3 * vh * vw
                                val buf = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                                    .order(ByteOrder.nativeOrder()).asFloatBuffer()
                                for (i in 0 until count) buf.put((i % 19 - 9) * 0.08f)
                                OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
                                    env = env,
                                    modelPath = modelFile.absolutePath,
                                    accelSession = qnnSess,
                                    isQuantizedInt8 = false,
                                    extractVector = { sess ->
                                        val inKey = sess.inputNames.firstOrNull() ?: verifyIn
                                        buf.rewind()
                                        OnnxTensor.createTensor(env, buf, longArrayOf(2L, 3L, vh.toLong(), vw.toLong())).use { t ->
                                            sess.run(mapOf(inKey to t)).use { res ->
                                                val rows = res[0].value as? Array<*> ?: return@use null
                                                val r0 = rows.getOrNull(0) as? FloatArray ?: return@use null
                                                val r1 = rows.getOrNull(1) as? FloatArray ?: return@use null
                                                if (r0.size < 32 || r1.size != r0.size || !r0.all { it.isFinite() } || !r1.all { it.isFinite() }) {
                                                    return@use null
                                                }
                                                FloatArray(r0.size * 2) { idx -> if (idx < r0.size) r0[idx] else r1[idx - r0.size] }
                                            }
                                        }
                                    },
                                    minCosine = 0.995f,
                                    maxNormRelDiff = 0.03f,
                                    maxSpeedRatio = 0.90
                                )
                            }
                        } else null,
                        gpuVerifier = { gpuSess ->
                            val verifyIn = gpuSess.inputNames.firstOrNull() ?: "input.1"
                            val inInfo = gpuSess.inputInfo[verifyIn]?.info as? TensorInfo
                            val shape = inInfo?.shape
                            val vh = shape?.getOrNull(2)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_SIZE
                            val vw = shape?.getOrNull(3)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_SIZE
                            val isDyn = shape != null && shape.isNotEmpty() && shape[0] <= 0L
                            val vb = if (isDyn) 2 else (shape?.getOrNull(0)?.toInt()?.takeIf { it > 0 } ?: 2)
                            val count = vb * 3 * vh * vw
                            val buf = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                                .order(ByteOrder.nativeOrder()).asFloatBuffer()
                            for (i in 0 until count) buf.put((i % 19 - 9) * 0.08f)
                            val batch2Ok = OnnxRuntimeSupport.verifySessionParityAgainstCpu(
                                env = env,
                                modelPath = modelFile.absolutePath,
                                gpuSession = gpuSess,
                                extractVector = { sess ->
                                    val inKey = sess.inputNames.firstOrNull() ?: verifyIn
                                    buf.rewind()
                                    OnnxTensor.createTensor(env, buf, longArrayOf(vb.toLong(), 3L, vh.toLong(), vw.toLong())).use { t ->
                                        sess.run(mapOf(inKey to t)).use { res ->
                                            val rows = res[0].value as? Array<*> ?: return@use null
                                            val r0 = rows.getOrNull(0) as? FloatArray ?: return@use null
                                            if (r0.size < 32 || !r0.all { it.isFinite() }) return@use null
                                            val r1 = rows.getOrNull(1) as? FloatArray
                                            if (r1 != null && r1.size == r0.size) {
                                                FloatArray(r0.size * 2) { idx -> if (idx < r0.size) r0[idx] else r1[idx - r0.size] }
                                            } else r0
                                        }
                                    }
                                },
                                minCosine = 0.995f,
                                maxNormRelDiff = 0.03f
                            )
                            if (!batch2Ok) return@createSessionWithFallback false
                            if (!isDyn) return@createSessionWithFallback true
                            // Also probe quad-TTA batch=4 so WebGPU shaders don't drift on multi-scale TTA
                            val count4 = 4 * 3 * vh * vw
                            val buf4 = ByteBuffer.allocateDirect(count4 * Float.SIZE_BYTES)
                                .order(ByteOrder.nativeOrder()).asFloatBuffer()
                            for (i in 0 until count4) buf4.put((i % 17 - 8) * 0.08f)
                            buf4.rewind()
                            OnnxTensor.createTensor(env, buf4, longArrayOf(4L, 3L, vh.toLong(), vw.toLong())).use { t4 ->
                                gpuSess.run(mapOf(verifyIn to t4)).use { res4 ->
                                    val rows4 = res4[0].value as? Array<*> ?: return@use false
                                    rows4.size == 4 && rows4.all { row ->
                                        val arr = row as? FloatArray ?: return@all false
                                        arr.size >= 32 && arr.all { it.isFinite() } && vectorL2Norm(arr) > 0.5f
                                    }
                                }
                            }
                        }
                    )
                    val firstIn = session.inputNames.firstOrNull()
                    if (!firstIn.isNullOrBlank()) {
                        inputName = firstIn
                        val info = session.inputInfo[firstIn]?.info as? TensorInfo
                        val shape = info?.shape
                        if (shape != null && shape.size >= 4) {
                            supportsDynamicBatch = !OnnxRuntimeSupport.isQnnHtpActiveFor(modelFile.name) && shape[0] <= 0L
                            val h = shape[2].toInt()
                            val w = shape[3].toInt()
                            if (h >= 32) inputHeight = h
                            if (w >= 32) inputWidth = w
                        }
                    }
                    val firstOut = session.outputNames.firstOrNull()
                    if (!firstOut.isNullOrBlank()) {
                        val info = session.outputInfo[firstOut]?.info as? TensorInfo
                        val shape = info?.shape
                        if (shape != null && shape.isNotEmpty()) {
                            val dim = shape.last().toInt()
                            if (dim >= 32) outputDim = dim
                        }
                    }
                    ortEnv = env
                    // Publish metadata BEFORE `ortSession` (volatile release barrier on ARM64)
                    loadedModelName = modelFile.name
                    ortSession = session
                    true
                }.onFailure { err ->
                    if (err is OutOfMemoryError) {
                        // Allow retrying once transient memory pressure clears
                        initAttempted = false
                    }
                }.getOrDefault(false)
                if (opened) break
            }
            return ortSession
        }
    }

    private fun materializeModelFile(assetName: String): File? =
        AiModelStorage.resolveModelFile(context, assetName, minBytes = 1_000_000L)

    /**
     * Unified face detection representation in full scan-bitmap coordinates, shared cleanly
     * between full-image ML Kit Pass 1 and zoomed overlapping tiled group-photo detections.
     */
    data class DetectedFaceCandidate(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val eulerX: Float,
        val eulerY: Float,
        val eulerZ: Float,
        val leftEye: FaceClusteringEngine.Point2D?,
        val rightEye: FaceClusteringEngine.Point2D?,
        val nose: FaceClusteringEngine.Point2D?,
        val mouthLeft: FaceClusteringEngine.Point2D?,
        val mouthRight: FaceClusteringEngine.Point2D?,
        val mouthBottom: FaceClusteringEngine.Point2D?,
        val leftEyeOpenProb: Float?,
        val rightEyeOpenProb: Float?,
        val smilingProb: Float?,
        val sourceTileScale: Float = 1f,
        val neuralConfidence: Float? = null,
        val detectedByMlKit: Boolean = false,
        val yuNetConfidence: Float? = null,
        val scrfdConfidence: Float? = null,
        val meshConfirmed: Boolean = false,
        val hasScrfdGeometry: Boolean = scrfdConfidence != null,
        val unclippedWidthPx: Float = 0f,
        val clippedEdge: Int = 0, // 0=NONE, 1=LEFT, 2=RIGHT, 3=TOP
        val visibleWidthFrac: Float = 1f,
        val fromSmallScenicHeadRescue: Boolean = false
    ) {
        val width: Float get() = (right - left).coerceAtLeast(0f)
        val height: Float get() = (bottom - top).coerceAtLeast(0f)
        val centerX: Float get() = (left + right) * 0.5f
        val centerY: Float get() = (top + bottom) * 0.5f
        val hasClassification: Boolean
            get() = leftEyeOpenProb != null || rightEyeOpenProb != null || smilingProb != null
        val faceConfidence: Float
            get() = maxOf(neuralConfidence ?: 0f, yuNetConfidence ?: 0f, scrfdConfidence ?: 0f)
        val hasStrongNeuralDetector: Boolean
            get() = scrfdConfidence != null || yuNetConfidence != null
        val corroborated: Boolean
            get() {
                var count = 0
                if (detectedByMlKit) count++
                if (neuralConfidence != null) count++
                if (yuNetConfidence != null) count++
                if (scrfdConfidence != null) count++
                return count >= 2
            }

        fun isWeakUnconfirmedDetection(cropHumanConfidence: Float): Boolean =
            !detectedByMlKit && yuNetConfidence == null && scrfdConfidence == null && neuralConfidence != null &&
                neuralConfidence < 0.74f && cropHumanConfidence < 0.45f

        val primaryMouthPoint: FaceClusteringEngine.Point2D?
            get() = when {
                mouthLeft != null && mouthRight != null -> FaceClusteringEngine.Point2D(
                    (mouthLeft.x + mouthRight.x) * 0.5f,
                    (mouthLeft.y + mouthRight.y) * 0.5f
                )
                mouthBottom != null -> mouthBottom
                mouthLeft != null -> mouthLeft
                mouthRight != null -> mouthRight
                else -> null
            }

        val landmarkCompletenessCount: Int
            get() = (if (leftEye != null) 1 else 0) +
                (if (rightEye != null) 1 else 0) +
                (if (nose != null) 1 else 0) +
                (if (primaryMouthPoint != null) 1 else 0)

        /** Compare detections in the same pixel coordinates before fusing detector passes.
         * Heads in different rows can overlap substantially. Two independent facial features
         * displaced along the same axis are stronger evidence than the surrounding rectangles.
         * Use the eye midpoint because detectors disagree on left/right eye ordering.
         */
        internal fun canShareFaceLocation(other: DetectedFaceCandidate): Boolean {
            val interW = (min(right, other.right) - max(left, other.left)).coerceAtLeast(0f)
            val interH = (min(bottom, other.bottom) - max(top, other.top)).coerceAtLeast(0f)
            val interArea = interW * interH
            val areaA = (width * height).coerceAtLeast(1f)
            val areaB = (other.width * other.height).coerceAtLeast(1f)
            val minArea = min(areaA, areaB)
            val unionArea = (areaA + areaB - interArea).coerceAtLeast(1f)
            val iou = interArea / unionArea
            val containment = interArea / minArea
            val sizeRatio = max(areaA, areaB) / minArea
            val w = min(width, other.width).coerceAtLeast(1f)
            val h = min(height, other.height).coerceAtLeast(1f)
            var compared = 0
            var shiftedX = 0
            var shiftedY = 0
            var shiftedEuclidCount = 0
            var stronglyShiftedCount = 0
            var euclidSum = 0f
            fun compare(dx: Float, dy: Float) {
                compared++
                if (dx > w * 0.20f) shiftedX++ else if (dx < -w * 0.20f) shiftedX--
                if (dy > h * 0.20f) shiftedY++ else if (dy < -h * 0.20f) shiftedY--
                val dist = kotlin.math.hypot((dx / w).toDouble(), (dy / h).toDouble()).toFloat()
                euclidSum += dist
                if (dist > 0.26f) shiftedEuclidCount++
                if (dist > 0.38f) stronglyShiftedCount++
            }
            var eyeMidDist = -1f
            if (leftEye != null && rightEye != null && other.leftEye != null && other.rightEye != null) {
                val edx = (leftEye.x + rightEye.x - other.leftEye.x - other.rightEye.x) * 0.5f
                val edy = (leftEye.y + rightEye.y - other.leftEye.y - other.rightEye.y) * 0.5f
                eyeMidDist = kotlin.math.hypot((edx / w).toDouble(), (edy / h).toDouble()).toFloat()
                compare(edx, edy)
            }
            if (nose != null && other.nose != null) compare(nose.x - other.nose.x, nose.y - other.nose.y)
            val mouth = primaryMouthPoint
            val otherMouth = other.primaryMouthPoint
            if (mouth != null && otherMouth != null) compare(mouth.x - otherMouth.x, mouth.y - otherMouth.y)
            // Unmistakably the same physical head (e.g. ML Kit vs SCRFD framing a close-up face at
            // IoU >= 0.52 and >= 85% containment) even when landmark predictions jitter > 20%,
            // unless >= 2 compared facial landmarks strongly contradict (> 38% normalized shift),
            // while keeping smaller heads peeking behind foreground subjects (IoU ~0.42, sr >= 2.1) separate.
            if (iou >= 0.52f && containment >= 0.85f && sizeRatio <= 1.85f && stronglyShiftedCount < 2) return true
            // Cross-detector vertical framing duplicate (e.g. ML Kit NOSE_BASE/MOUTH_BOTTOM vs SCRFD
            // pronasale/mouthCenter on the exact same eyes): when BOTH detectors place the eye midpoint
            // on the exact same physical eyes (<= 0.16), nose/mouth schema offsets cannot split one face.
            val crossDetectorSchema = hasScrfdGeometry != other.hasScrfdGeometry || detectedByMlKit != other.detectedByMlKit
            if (crossDetectorSchema && eyeMidDist in 0f..0.16f && iou >= 0.45f && containment >= 0.68f &&
                sizeRatio <= 1.65f && stronglyShiftedCount < 2
            ) {
                return true
            }
            val widthRatio = max(width, other.width) / w
            val heightRatio = max(height, other.height) / h
            val verticalContainment = interH / h
            val smallerCenterX = if (areaA <= areaB) centerX else other.centerX
            val smallerCenterY = if (areaA <= areaB) centerY else other.centerY
            val largerLeft = if (areaA <= areaB) other.left else left
            val largerRight = if (areaA <= areaB) other.right else right
            val largerTop = if (areaA <= areaB) other.top else top
            val largerBottom = if (areaA <= areaB) other.bottom else bottom
            val smallerCenterInside = smallerCenterX in largerLeft..largerRight && smallerCenterY in largerTop..largerBottom
            // Dead-aligned equal-sized vertical framing duplicate (e.g. shifted hairline/forehead crop
            // on the exact same person: IoU >= 0.56, containment >= 0.72, centerX <= 8%, centerY <= 28%)
            // must fuse even when the shifted crop drags >= 2 landmarks off!
            if (iou >= 0.56f && containment >= 0.72f &&
                sizeRatio <= 1.35f && widthRatio <= 1.20f && heightRatio <= 1.20f &&
                kotlin.math.abs(centerX - other.centerX) <= w * 0.08f &&
                kotlin.math.abs(centerY - other.centerY) <= h * 0.28f
            ) {
                return true
            }
            // Same-height sideways / giant-closeup horizontal framing-shift fusion (e.g. 90°-rotated
            // foreground selfie split into overlapping left/right sub-boxes along the face axis).
            val sameHeightHorizSubcrop = smallerCenterInside &&
                verticalContainment >= 0.90f &&
                heightRatio <= 1.20f &&
                kotlin.math.abs(centerY - other.centerY) <= h * 0.12f && (
                    (containment >= 0.80f && iou >= 0.30f && sizeRatio <= 2.85f) ||
                        (max(width, other.width) >= 220f && max(height, other.height) >= 160f &&
                            containment >= 0.52f && iou >= 0.30f && sizeRatio <= 1.85f &&
                            kotlin.math.abs(centerY - other.centerY) <= h * 0.08f)
                )
            if (sameHeightHorizSubcrop) return true
            if (compared >= 2) {
                val meanDist = euclidSum / compared.toFloat()
                return kotlin.math.abs(shiftedX) < 2 &&
                    kotlin.math.abs(shiftedY) < 2 &&
                    shiftedEuclidCount < 2 &&
                    meanDist <= 0.28f
            }
            // With limited landmarks, leave offset candidates for the embedding check.
            return kotlin.math.abs(centerX - other.centerX) <= w * 0.20f &&
                kotlin.math.abs(centerY - other.centerY) <= h * 0.20f
        }

        fun scaledTo(scaleX: Float, scaleY: Float, offsetX: Float = 0f, offsetY: Float = 0f): DetectedFaceCandidate {
            fun FaceClusteringEngine.Point2D?.scale(): FaceClusteringEngine.Point2D? =
                this?.let { FaceClusteringEngine.Point2D(it.x * scaleX + offsetX, it.y * scaleY + offsetY) }
            return copy(
                left = left * scaleX + offsetX,
                top = top * scaleY + offsetY,
                right = right * scaleX + offsetX,
                bottom = bottom * scaleY + offsetY,
                leftEye = leftEye.scale(),
                rightEye = rightEye.scale(),
                nose = nose.scale(),
                mouthLeft = mouthLeft.scale(),
                mouthRight = mouthRight.scale(),
                mouthBottom = mouthBottom.scale(),
                unclippedWidthPx = if (unclippedWidthPx > 0f) unclippedWidthPx * scaleX else 0f,
                clippedEdge = clippedEdge,
                visibleWidthFrac = visibleWidthFrac
            )
        }

        fun toNormalizedBox(imageWidth: Float, imageHeight: Float): PersonMemoryEngine.FaceBox {
            val w = imageWidth.coerceAtLeast(1f)
            val h = imageHeight.coerceAtLeast(1f)
            return PersonMemoryEngine.FaceBox(
                left = (left / w).coerceIn(0f, 1f),
                top = (top / h).coerceIn(0f, 1f),
                right = (right / w).coerceIn(0f, 1f),
                bottom = (bottom / h).coerceIn(0f, 1f)
            )
        }

        companion object {
            fun fromMlKitFace(
                face: Face,
                offsetX: Float = 0f,
                offsetY: Float = 0f,
                sourceTileScale: Float = 1f
            ): DetectedFaceCandidate {
                val box = face.boundingBox
                fun lm(type: Int): FaceClusteringEngine.Point2D? =
                    face.getLandmark(type)?.position?.let {
                        FaceClusteringEngine.Point2D(it.x + offsetX, it.y + offsetY)
                    }
                return DetectedFaceCandidate(
                    left = box.left.toFloat() + offsetX,
                    top = box.top.toFloat() + offsetY,
                    right = box.right.toFloat() + offsetX,
                    bottom = box.bottom.toFloat() + offsetY,
                    eulerX = face.headEulerAngleX,
                    eulerY = face.headEulerAngleY,
                    eulerZ = face.headEulerAngleZ,
                    leftEye = lm(FaceLandmark.LEFT_EYE),
                    rightEye = lm(FaceLandmark.RIGHT_EYE),
                    nose = lm(FaceLandmark.NOSE_BASE),
                    mouthLeft = lm(FaceLandmark.MOUTH_LEFT),
                    mouthRight = lm(FaceLandmark.MOUTH_RIGHT),
                    mouthBottom = lm(FaceLandmark.MOUTH_BOTTOM),
                    leftEyeOpenProb = face.leftEyeOpenProbability,
                    rightEyeOpenProb = face.rightEyeOpenProbability,
                    smilingProb = face.smilingProbability,
                    sourceTileScale = sourceTileScale,
                    detectedByMlKit = true
                )
            }
        }
    }

    /**
     * Extracts a canonical 5-point InsightFace aligned `outputSize x outputSize` bitmap for
     * MobileFaceNet recognition, falling back cleanly to eye-straightened tight box crop if
     * landmarks cannot form a valid similarity transform.
     */
    fun extractCanonicalRecognitionCrop(
        source: Bitmap,
        face: Face,
        outputSize: Int = inputWidth
    ): Bitmap? = extractCanonicalRecognitionCrop(
        source = source,
        candidate = DetectedFaceCandidate.fromMlKitFace(face),
        outputSize = outputSize
    )

    fun extractCanonicalRecognitionCrop(
        source: Bitmap,
        candidate: DetectedFaceCandidate,
        outputSize: Int = inputWidth,
        templateScaleFactor: Float = 1.0f
    ): Bitmap? = runCatching {
        val pairs = FaceClusteringEngine.buildCanonicalAlignmentPointPairs(
            eyeA = candidate.leftEye,
            eyeB = candidate.rightEye,
            nose = candidate.nose,
            mouthLeft = candidate.mouthLeft,
            mouthRight = candidate.mouthRight,
            mouthBottom = candidate.mouthBottom,
            templateScaleFactor = templateScaleFactor
        )
        if (pairs != null) {
            val transform = FaceClusteringEngine.solveSimilarityTransform(
                srcPoints = pairs.srcPoints,
                dstPoints = pairs.dstPoints,
                outputSize = outputSize
            )
            if (transform != null) {
                val scale = hypot(transform.a, transform.b)
                val out = Bitmap.createBitmap(outputSize, outputSize, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(out)
                val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
                val det = transform.a * transform.a + transform.b * transform.b
                val corners = arrayOf(
                    0f to 0f,
                    outputSize.toFloat() to 0f,
                    0f to outputSize.toFloat(),
                    outputSize.toFloat() to outputSize.toFloat()
                )
                var minSx = Float.POSITIVE_INFINITY
                var minSy = Float.POSITIVE_INFINITY
                var maxSx = Float.NEGATIVE_INFINITY
                var maxSy = Float.NEGATIVE_INFINITY
                if (det > 1e-8f) {
                    for ((dx, dy) in corners) {
                        val rx = dx - transform.tx
                        val ry = dy - transform.ty
                        val sx = (transform.a * rx + transform.b * ry) / det
                        val sy = (-transform.b * rx + transform.a * ry) / det
                        if (sx < minSx) minSx = sx
                        if (sx > maxSx) maxSx = sx
                        if (sy < minSy) minSy = sy
                        if (sy > maxSy) maxSy = sy
                    }
                }
                val crossesAnyBorder = det > 1e-8f && (
                    minSx < -1f || maxSx > source.width.toFloat() + 1f ||
                        minSy < -1f || maxSy > source.height.toFloat() + 1f
                    )
                // Phase 2: Canonical-Space Bilateral Completion (u -> outputSize-1-u) handles
                // border-clipped faces at EVERY scale (fixing the old `scale <= 0.499f` bug that
                // fed a 50% black -1.0f slab into AdaFace/GlintR100 for all faces <= 224px!).
                if (crossesAnyBorder && source.width >= 24 && source.height >= 24) {
                    val pad = 8
                    val x0 = floor(minSx).toInt().coerceAtLeast(0).let { (it - pad).coerceAtLeast(0) }
                    val y0 = floor(minSy).toInt().coerceAtLeast(0).let { (it - pad).coerceAtLeast(0) }
                    val x1 = ceil(maxSx).toInt().let { (it + pad).coerceAtMost(source.width) }
                    val y1 = ceil(maxSy).toInt().let { (it + pad).coerceAtMost(source.height) }
                    val roiW = x1 - x0
                    val roiH = y1 - y0
                    if (roiW >= 8 && roiH >= 8 && roiW.toLong() * roiH.toLong() <= 4_000_000L) {
                        var curPx = IntArray(roiW * roiH)
                        source.getPixels(curPx, 0, roiW, x0, y0, roiW, roiH)
                        var curW = roiW
                        var curH = roiH
                        var factor = 1
                        while (scale * factor < 0.5f && curW >= 32 && curH >= 32 && factor < 16) {
                            val (nextPx, nextW, nextH) = halvePixelsBox2x2(curPx, curW, curH)
                            curPx = nextPx
                            curW = nextW
                            curH = nextH
                            factor *= 2
                        }
                        val adj = adjustTransformForBoxHalvedRoi(transform, x0, y0, factor)
                        val adjDet = adj.a * adj.a + adj.b * adj.b
                        val completed = canonicalBilateralCompletePixels(
                            srcPx = curPx,
                            srcW = curW,
                            srcH = curH,
                            outSize = outputSize,
                            adjA = adj.a,
                            adjB = adj.b,
                            adjTx = adj.tx,
                            adjTy = adj.ty,
                            adjDet = adjDet
                        )
                        out.setPixels(completed, 0, outputSize, 0, 0, outputSize, outputSize)
                        return@runCatching out
                    }
                }
                // Non-border interior large portraits (>224px face, scale < 0.5f): 2x2 box-filter pyramid.
                var warpedViaBoxPyramid = false
                if (scale in 1e-4f..0.499f && source.width >= 32 && source.height >= 32 && det > 1e-8f) {
                    val pad = 16
                    val x0 = floor(minSx).toInt().coerceAtLeast(0).let { (it - pad).coerceAtLeast(0) }
                    val y0 = floor(minSy).toInt().coerceAtLeast(0).let { (it - pad).coerceAtLeast(0) }
                    val x1 = ceil(maxSx).toInt().let { (it + pad).coerceAtMost(source.width) }
                    val y1 = ceil(maxSy).toInt().let { (it + pad).coerceAtMost(source.height) }
                    val roiW = x1 - x0
                    val roiH = y1 - y0
                    if (roiW >= 16 && roiH >= 16 && roiW.toLong() * roiH.toLong() <= 4_000_000L) {
                        var curPx = IntArray(roiW * roiH)
                        source.getPixels(curPx, 0, roiW, x0, y0, roiW, roiH)
                        var curW = roiW
                        var curH = roiH
                        var factor = 1
                        while (scale * factor < 0.5f && curW >= 32 && curH >= 32 && factor < 16) {
                            val (nextPx, nextW, nextH) = halvePixelsBox2x2(curPx, curW, curH)
                            curPx = nextPx
                            curW = nextW
                            curH = nextH
                            factor *= 2
                        }
                        if (factor > 1) {
                            val halvedBmp = Bitmap.createBitmap(curW, curH, Bitmap.Config.ARGB_8888).also {
                                it.setPixels(curPx, 0, curW, 0, 0, curW, curH)
                            }
                            try {
                                val adjusted = adjustTransformForBoxHalvedRoi(transform, x0, y0, factor)
                                val matrix = Matrix().apply { setValues(adjusted.toMatrixValues()) }
                                canvas.drawBitmap(halvedBmp, matrix, paint)
                                warpedViaBoxPyramid = true
                            } finally {
                                halvedBmp.recycle()
                            }
                        }
                    }
                }
                if (!warpedViaBoxPyramid) {
                    val matrix = Matrix().apply { setValues(transform.toMatrixValues()) }
                    canvas.drawBitmap(source, matrix, paint)
                }
                return@runCatching out
            }
        }

        val fallbackPadding = when {
            templateScaleFactor < 1.0f -> 1.15f
            templateScaleFactor > 1.0f -> 0.98f
            else -> 1.08f
        }
        extractUprightFaceCrop(source, candidate, paddingFactor = fallbackPadding, outputSize = outputSize)
    }.getOrNull()

    /**
     * Extracts a straight, upright square face crop around [face] using viewer-sorted eye roll
     * (never inverting 180 degrees!). Use [paddingFactor] ~1.62f for flattering circular avatars
     * and ~1.32f–1.55f for AI non-human verification crops.
     */
    fun extractUprightFaceCrop(
        source: Bitmap,
        face: Face,
        paddingFactor: Float = AVATAR_PADDING_FACTOR,
        outputSize: Int = AVATAR_SIZE_PX
    ): Bitmap? = extractUprightFaceCrop(
        source = source,
        candidate = DetectedFaceCandidate.fromMlKitFace(face),
        paddingFactor = paddingFactor,
        outputSize = outputSize
    )

    fun extractUprightFaceCrop(
        source: Bitmap,
        candidate: DetectedFaceCandidate,
        paddingFactor: Float = AVATAR_PADDING_FACTOR,
        outputSize: Int = AVATAR_SIZE_PX
    ): Bitmap? = runCatching {
        val effWidth = if (candidate.clippedEdge != 0 && candidate.unclippedWidthPx > candidate.width) {
            candidate.unclippedWidthPx
        } else {
            candidate.width
        }
        val cx = when (candidate.clippedEdge) {
            1 -> candidate.right - effWidth * 0.5f
            2 -> candidate.left + effWidth * 0.5f
            else -> candidate.centerX
        }
        val cy = candidate.centerY
        val baseSize = max(effWidth, candidate.height).coerceAtLeast(16f)
        val cropSpan = baseSize * paddingFactor

        val eye1 = candidate.leftEye
        val eye2 = candidate.rightEye
        val mouthAnchor = candidate.primaryMouthPoint
        val rollDegrees = if (eye1 != null && eye2 != null) {
            FaceClusteringEngine.computeUprightEyeRollDegrees(
                eyeA = eye1,
                eyeB = eye2,
                nose = candidate.nose,
                mouth = mouthAnchor,
                maxAbsDegrees = if (candidate.nose != null || mouthAnchor != null) 180f else 45f
            )
        } else {
            (-candidate.eulerZ).coerceIn(-180f, 180f)
        }

        val verticalBiasPx = if (paddingFactor > 1.4f) -baseSize * 0.08f else 0f

        val out = Bitmap.createBitmap(outputSize, outputSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val scale = outputSize.toFloat() / cropSpan
        val matrix = Matrix().apply {
            postTranslate(-cx, -cy)
            postRotate(-rollDegrees)
            // Apply forehead/hair vertical framing bias in upright (post-rotation) coordinates
            // so rotated/lying-down heads lift anatomically upward instead of sideways!
            if (verticalBiasPx != 0f) postTranslate(0f, -verticalBiasPx)
            postScale(scale, scale)
            postTranslate(outputSize * 0.5f, outputSize * 0.5f)
        }
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        val halfSpan = cropSpan * 0.65f
        val touchesAnyEdge = (cx - halfSpan < 0f) || (cx + halfSpan > source.width.toFloat()) ||
            (cy - halfSpan < 0f) || (cy + halfSpan > source.height.toFloat())
        if (touchesAnyEdge && source.width >= 32 && source.height >= 32) {
            val rL = floor(cx - halfSpan).toInt()
            val rT = floor(cy - halfSpan).toInt()
            val rR = ceil(cx + halfSpan).toInt()
            val rB = ceil(cy + halfSpan).toInt()
            if ((rR - rL).toLong() * (rB - rT).toLong() <= 4_000_000L) {
                val mirrored = BorderReflectionHelper.extractMirrorPaddedRoi(source, rL, rT, rR, rB)
                try {
                    val mShift = Matrix(matrix).apply { preTranslate(rL.toFloat(), rT.toFloat()) }
                    canvas.drawBitmap(mirrored, mShift, paint)
                    return@runCatching out
                } finally {
                    mirrored.recycle()
                }
            }
        }
        canvas.drawBitmap(source, matrix, paint)
        out
    }.getOrNull()

    /**
     * Extracts a clean, unrotated, face-centered square portrait bitmap for visible circular
     * People avatars. Strictly clamped inside [source] bounds so circular avatars never show
     * rotated black corners or black edge bars.
     */
    fun extractAvatarPortraitCrop(
        source: Bitmap,
        face: Face,
        outputSize: Int = AVATAR_SIZE_PX
    ): Bitmap? {
        val box = face.boundingBox
        return extractAvatarPortraitCropFromBounds(
            source = source,
            faceLeft = box.left.toFloat(),
            faceTop = box.top.toFloat(),
            faceRight = box.right.toFloat(),
            faceBottom = box.bottom.toFloat(),
            outputSize = outputSize
        )
    }

    fun extractAvatarPortraitCrop(
        source: Bitmap,
        candidate: DetectedFaceCandidate,
        outputSize: Int = AVATAR_SIZE_PX
    ): Bitmap? = extractAvatarPortraitCropFromBounds(
        source = source,
        faceLeft = candidate.left,
        faceTop = candidate.top,
        faceRight = candidate.right,
        faceBottom = candidate.bottom,
        outputSize = outputSize
    )

    /**
     * Same unrotated, strictly in-bounds face-centered circular portrait crop computed from
     * normalized `[0..1]` face bounding box coordinates stored in Room (used to upgrade
     * existing People thumbnails without resetting clusters or names).
     */
    fun extractAvatarPortraitCropFromNormalizedBox(
        source: Bitmap,
        bboxLeft: Float,
        bboxTop: Float,
        bboxRight: Float,
        bboxBottom: Float,
        outputSize: Int = AVATAR_SIZE_PX
    ): Bitmap? = extractAvatarPortraitCropFromBounds(
        source = source,
        faceLeft = bboxLeft * source.width,
        faceTop = bboxTop * source.height,
        faceRight = bboxRight * source.width,
        faceBottom = bboxBottom * source.height,
        outputSize = outputSize
    )

    private fun extractAvatarPortraitCropFromBounds(
        source: Bitmap,
        faceLeft: Float,
        faceTop: Float,
        faceRight: Float,
        faceBottom: Float,
        outputSize: Int
    ): Bitmap? = runCatching {
        val rectF = computeCenteredAvatarCropRect(
            imageWidth = source.width,
            imageHeight = source.height,
            faceLeft = faceLeft,
            faceTop = faceTop,
            faceRight = faceRight,
            faceBottom = faceBottom
        ) ?: return@runCatching null

        val srcLeft = rectF.left.roundToInt().coerceIn(0, (source.width - 1).coerceAtLeast(0))
        val srcTop = rectF.top.roundToInt().coerceIn(0, (source.height - 1).coerceAtLeast(0))
        val srcRight = rectF.right.roundToInt().coerceIn(srcLeft + 1, source.width)
        val srcBottom = rectF.bottom.roundToInt().coerceIn(srcTop + 1, source.height)

        val out = Bitmap.createBitmap(outputSize, outputSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(
            source,
            Rect(srcLeft, srcTop, srcRight, srcBottom),
            Rect(0, 0, outputSize, outputSize),
            paint
        )
        out
    }.getOrNull()

    /**
     * Computes an L2-normalized MobileFaceNet embedding for a canonical 5-point aligned [face],
     * averaging original and horizontally-flipped passes for pose invariance.
     *
     * When [enhancedMultiScaleTta] is enabled (used for babies, young children, and small group
     * faces), averages 4 passes across two canonical alignment scales (`1.00×` and `0.94×` slightly
     * wider framing) × horizontal flip, dramatically reducing landmark jitter and lighting drift.
     */
    fun computeEmbedding(source: Bitmap, face: Face): FloatArray? =
        computeEmbedding(source, DetectedFaceCandidate.fromMlKitFace(face))

    fun computeEmbedding(
        source: Bitmap,
        candidate: DetectedFaceCandidate,
        enhancedMultiScaleTta: Boolean = false,
        innerFaceFocus: Boolean = false
    ): FloatArray? = computeEmbeddingWithNorm(
        source = source,
        candidate = candidate,
        enhancedMultiScaleTta = enhancedMultiScaleTta,
        innerFaceFocus = innerFaceFocus
    )?.embedding

    /**
     * Computes the L2-normalized ArcFace embedding alongside its average pre-normalized feature
     * norm (`||z||`) at zero extra compute cost — serving as a built-in neural Face Image Quality
     * Assessment (FIQA) score on Flagship `w600k_r50` (`19–27` real faces vs `8–14.5` non-faces).
     *
     * When [innerFaceFocus] is enabled (babies, toddlers/peuters, preschoolers/kleuters, young
     * kids), the secondary TTA scale zooms IN (`1.09×`) onto eyes, brows, nose bridge, and mouth
     * rather than zooming out (`0.94×`), stripping peripheral hair/bangs/pigtails/ears so GlintR100
     * relies on facial geometry instead of shared hair color or hairstyle.
     */
    fun computeEmbeddingWithNorm(
        source: Bitmap,
        candidate: DetectedFaceCandidate,
        enhancedMultiScaleTta: Boolean = false,
        innerFaceFocus: Boolean = false
    ): EmbeddingWithNorm? {
        if (ensureSession() == null) return null
        val yawTtaThresh = if (isAdaFace101Active) 28f else 20f
        val rollTtaThresh = if (isAdaFace101Active) 24f else 18f
        val useMultiScaleTta = enhancedMultiScaleTta ||
            innerFaceFocus ||
            kotlin.math.abs(candidate.eulerY) >= yawTtaThresh ||
            kotlin.math.abs(candidate.eulerZ) >= rollTtaThresh
        val weightedRawEmbeddings = ArrayList<Pair<FloatArray, Float>>(if (useMultiScaleTta) 4 else 2)
        val rawNorms = ArrayList<Float>(if (useMultiScaleTta) 4 else 2)

        val primaryCrop = extractCanonicalRecognitionCrop(
            source = source,
            candidate = candidate,
            outputSize = inputWidth,
            templateScaleFactor = 1.0f
        ) ?: return null
        val secondaryScaleSpec = if (useMultiScaleTta) {
            FaceClusteringEngine.secondaryTtaScaleFor(innerFaceFocus)
        } else null
        val secondaryCrop = if (secondaryScaleSpec != null) {
            extractCanonicalRecognitionCrop(
                source = source,
                candidate = candidate,
                outputSize = inputWidth,
                templateScaleFactor = secondaryScaleSpec.first
            )
        } else null
        try {
            if (secondaryCrop != null && secondaryScaleSpec != null && supportsDynamicBatch) {
                runInferenceQuadBatchRaw(
                    primary = primaryCrop,
                    secondary = secondaryCrop,
                    primaryWeight = 1.0f,
                    secondaryWeight = secondaryScaleSpec.second,
                    outWeightedRaw = weightedRawEmbeddings,
                    outRawNorms = rawNorms
                )
            } else {
                runInferenceFlippedPairRaw(primaryCrop, scaleWeight = 1.0f, weightedRawEmbeddings, rawNorms)
                if (secondaryCrop != null && secondaryScaleSpec != null && weightedRawEmbeddings.isNotEmpty()) {
                    // Do not mix off-scale secondary TTA views into FIQA rawFeatureNorm (keep norm
                    // calibrated to the canonical 1.00x primary pair so youth 1.09x zoom never depresses FIQA!)
                    runInferenceFlippedPairRaw(secondaryCrop, scaleWeight = secondaryScaleSpec.second, weightedRawEmbeddings, null)
                }
            }
        } finally {
            primaryCrop.recycle()
            secondaryCrop?.recycle()
        }

        if (weightedRawEmbeddings.isEmpty()) return null
        // Pre-L2 QMagFace norm-weighted TTA summation: crisp crops naturally have larger feature
        // norm ||z|| and dominate weaker edge-clipped views at zero extra inference cost!
        val merged = fusePreL2NormWeightedEmbeddings(weightedRawEmbeddings)
        if (merged.isEmpty() || vectorL2Norm(merged) <= 1e-4f) return null
        val avgNorm = if (rawNorms.isNotEmpty()) {
            val validNorms = rawNorms.filter { it.isFinite() && it > 1e-4f }
            if (validNorms.isNotEmpty()) validNorms.average().toFloat() else 0f
        } else 0f
        if (!avgNorm.isFinite()) return null
        // Zero-cost (< 1 us) flip-TTA consistency cosine between primary view 0 and mirrored view 1
        val flipCos = if (weightedRawEmbeddings.size >= 2) {
            val v0 = weightedRawEmbeddings[0].first
            val v1 = weightedRawEmbeddings[1].first
            if (v0.size == v1.size && v0.size >= 32) {
                FaceClusteringEngine.cosineSimilarity(v0, v1).coerceIn(-1f, 1f)
            } else -1f
        } else -1f
        return EmbeddingWithNorm(
            embedding = merged,
            rawFeatureNorm = if (isAdaFace101Active && avgNorm <= 1.5f) 0f else avgNorm,
            isFlagshipR50 = isFlagshipR50Active,
            isFlagshipR100 = isFlagshipR100Active,
            flipConsistencyCosine = flipCos
        )
    }

    /**
     * Multi-face WebGPU Vulkan batched inference: packs up to [maxFacesPerBatch] standard
     * normal+flip TTA adult faces (`[2*K, 3, 112, 112]`, `K <= 8`, max batch `16`) into a single
     * ONNX dispatch. Verified bit-identical on `adaface_ir_101_fp16.onnx` (`min_cos = 0.9999998`,
     * `max_norm_diff = 0.000000`). Falls back cleanly per-face if any chunk declines dynamic batching.
     */
    fun computeEmbeddingsBatch(
        source: Bitmap,
        candidatesByIndex: List<Pair<Int, DetectedFaceCandidate>>,
        maxFacesPerBatch: Int = MAX_WEBGPU_BATCH_FACES
    ): Map<Int, EmbeddingWithNorm> {
        if (candidatesByIndex.isEmpty() || ensureSession() == null) return emptyMap()
        if (!supportsDynamicBatch || candidatesByIndex.size < 2) {
            val out = HashMap<Int, EmbeddingWithNorm>(candidatesByIndex.size)
            for ((idx, cand) in candidatesByIndex) {
                computeEmbeddingWithNorm(source, cand, enhancedMultiScaleTta = false, innerFaceFocus = false)
                    ?.let { out[idx] = it }
            }
            return out
        }
        val chunkLimit = maxFacesPerBatch.coerceIn(2, MAX_WEBGPU_BATCH_FACES)
        val out = HashMap<Int, EmbeddingWithNorm>(candidatesByIndex.size)
        var offset = 0
        while (offset < candidatesByIndex.size) {
            val end = min(offset + chunkLimit, candidatesByIndex.size)
            val chunk = candidatesByIndex.subList(offset, end)
            offset = end

            val extracted = ArrayList<Pair<Int, Bitmap>>(chunk.size)
            val fallbackCandidates = ArrayList<Pair<Int, DetectedFaceCandidate>>(chunk.size)
            try {
                for ((idx, cand) in chunk) {
                    val crop = extractCanonicalRecognitionCrop(
                        source = source,
                        candidate = cand,
                        outputSize = inputWidth,
                        templateScaleFactor = 1.0f
                    ) ?: continue
                    extracted.add(idx to crop)
                    fallbackCandidates.add(idx to cand)
                }
                if (extracted.isEmpty()) continue
                val batchResults = runInferenceMultiFacePairBatch(extracted)
                if (batchResults != null && batchResults.size == extracted.size) {
                    out.putAll(batchResults)
                } else {
                    for ((idx, cand) in fallbackCandidates) {
                        computeEmbeddingWithNorm(source, cand, enhancedMultiScaleTta = false, innerFaceFocus = false)
                            ?.let { out[idx] = it }
                    }
                }
            } finally {
                for ((_, bmp) in extracted) bmp.recycle()
            }
        }
        return out
    }

    private fun runInferenceMultiFacePairBatch(
        cropsByIndex: List<Pair<Int, Bitmap>>
    ): Map<Int, EmbeddingWithNorm>? = synchronized(inferenceLock) {
        val session = ensureSession() ?: return@synchronized null
        val env = ortEnv ?: return@synchronized null
        if (!supportsDynamicBatch || cropsByIndex.isEmpty()) return@synchronized null
        val faceCount = cropsByIndex.size
        val batchViews = faceCount * 2
        runCatching {
            val w = inputWidth
            val h = inputHeight
            val singleSize = 3 * w * h
            val totalFloats = batchViews * singleSize
            val arr = ensureNchwArray(totalFloats)
            for (k in 0 until faceCount) {
                extractAndFillNchwArray(cropsByIndex[k].second, arr, batchIndex = k * 2, includeFlip = true)
            }
            val buf = ensureDirectFloatBuffer(reusableNchwBatch, totalFloats).also { reusableNchwBatch = it }
            buf.put(arr, 0, totalFloats)
            buf.position(0)
            val shape = longArrayOf(batchViews.toLong(), 3L, h.toLong(), w.toLong())
            OnnxTensor.createTensor(env, buf, shape).use { tensor ->
                session.run(mapOf(inputName to tensor)).use { result ->
                    val rows = result[0].value as? Array<*> ?: return@runCatching null
                    if (rows.size < batchViews) return@runCatching null
                    val out = HashMap<Int, EmbeddingWithNorm>(faceCount)
                    val ada101 = isAdaFace101Active
                    val r50 = isFlagshipR50Active
                    val r100 = isFlagshipR100Active
                    for (k in 0 until faceCount) {
                        val v0 = rows[k * 2] as? FloatArray ?: return@runCatching null
                        val v1 = rows[k * 2 + 1] as? FloatArray ?: return@runCatching null
                        if (v0.size < 32 || v1.size < 32) return@runCatching null
                        val n0 = vectorL2Norm(v0)
                        val n1 = vectorL2Norm(v1)
                        if (n0 <= 1e-4f || n1 <= 1e-4f) return@runCatching null
                        val avgNorm = (n0 + n1) * 0.5f
                        val merged = fusePreL2NormWeightedEmbeddings(listOf(v0 to 1.0f, v1 to 1.0f))
                        if (merged.isEmpty() || vectorL2Norm(merged) <= 1e-4f) return@runCatching null
                        val flipCos = FaceClusteringEngine.cosineSimilarity(v0, v1).coerceIn(-1f, 1f)
                        out[cropsByIndex[k].first] = EmbeddingWithNorm(
                            embedding = merged,
                            rawFeatureNorm = if (ada101 && avgNorm <= 1.5f) 0f else avgNorm,
                            isFlagshipR50 = r50,
                            isFlagshipR100 = r100,
                            flipConsistencyCosine = flipCos
                        )
                    }
                    out
                }
            }
        }.getOrNull()
    }

    /**
     * Computes a 512-dim ArcFace embedding directly from a user-drawn or pre-cropped upright face
     * bitmap (with pre-L2 norm-weighted horizontal-flip TTA) so manual face taps teach real facial prototypes!
     */
    fun computeEmbeddingFromCrop(faceCrop: Bitmap): FloatArray? {
        if (ensureSession() == null) return null
        val weightedRaw = ArrayList<Pair<FloatArray, Float>>(2)
        // Center-square non-square user-drawn crops before scaling to 112x112 to avoid anisotropic
        // facial distortion when a user taps/draws a tall or wide rectangle.
        val side = min(faceCrop.width, faceCrop.height)
        val squared = if (side >= 16 && faceCrop.width != faceCrop.height) {
            val sx = ((faceCrop.width - side) / 2).coerceAtLeast(0)
            val sy = ((faceCrop.height - side) / 2).coerceAtLeast(0)
            runCatching { Bitmap.createBitmap(faceCrop, sx, sy, side, side) }.getOrNull() ?: faceCrop
        } else {
            faceCrop
        }
        try {
            runInferenceFlippedPairRaw(squared, scaleWeight = 1.0f, weightedRaw, null)
        } finally {
            if (squared !== faceCrop) squared.recycle()
        }
        if (weightedRaw.isEmpty()) return null
        return fusePreL2NormWeightedEmbeddings(weightedRaw)
    }

    private fun vectorL2Norm(v: FloatArray): Float {
        var sumSq = 0.0
        for (x in v) {
            if (!x.isFinite()) return 0f
            sumSq += x.toDouble() * x.toDouble()
        }
        val norm = kotlin.math.sqrt(sumSq).toFloat()
        return if (norm.isFinite()) norm else 0f
    }

    private fun ensureDirectFloatBuffer(existing: FloatBuffer?, floatCount: Int): FloatBuffer =
        if (existing != null && existing.capacity() == floatCount) {
            existing.apply { clear() }
        } else {
            ByteBuffer.allocateDirect(floatCount * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
        }

    private fun ensureNchwArray(floatCount: Int): FloatArray =
        reusableNchwArr?.takeIf { it.size >= floatCount }
            ?: FloatArray(floatCount).also { reusableNchwArr = it }

    private fun extractAndFillNchwArray(
        bitmap: Bitmap,
        dstArr: FloatArray,
        batchIndex: Int,
        includeFlip: Boolean
    ) {
        val w = inputWidth
        val h = inputHeight
        val resized = if (bitmap.width == w && bitmap.height == h) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, w, h, true)
        }
        try {
            val planeSize = w * h
            val singleSize = 3 * planeSize
            val rawPixels = reusablePixels?.takeIf { it.size == planeSize }
                ?: IntArray(planeSize).also { reusablePixels = it }
            resized.getPixels(rawPixels, 0, w, 0, 0, w, h)
            val pixels = stabilizeFaceCropPixelsIfNeeded(rawPixels)
            writeFaceViewsToArray(pixels, w, h, dstArr, batchIndex * singleSize, includeFlip, bgr = isAdaFace101Active)
        } finally {
            if (resized !== bitmap) resized.recycle()
        }
    }

    /**
     * Batches primary (normal + flip) and secondary (normal + flip) crops in a single
     * `[4, 3, 112, 112]` direct-ByteBuffer ONNX inference call when dynamic batching is supported,
     * falling back cleanly to 2-pair inference if the runtime declines batch size 4.
     */
    private fun runInferenceQuadBatchRaw(
        primary: Bitmap,
        secondary: Bitmap,
        primaryWeight: Float,
        secondaryWeight: Float,
        outWeightedRaw: MutableList<Pair<FloatArray, Float>>,
        outRawNorms: MutableList<Float>?
    ) {
        val quadOk = synchronized(inferenceLock) {
            val session = ensureSession() ?: return@synchronized false
            val env = ortEnv ?: return@synchronized false
            if (!supportsDynamicBatch) return@synchronized false
            runCatching {
                val w = inputWidth
                val h = inputHeight
                val singleSize = 3 * w * h
                val quadSize = 4 * singleSize
                val arr4 = ensureNchwArray(quadSize)
                extractAndFillNchwArray(primary, arr4, batchIndex = 0, includeFlip = true)
                extractAndFillNchwArray(secondary, arr4, batchIndex = 2, includeFlip = true)
                val buf4 = ensureDirectFloatBuffer(reusableNchw4, quadSize).also { reusableNchw4 = it }
                buf4.put(arr4, 0, quadSize)
                buf4.position(0)
                val shape = longArrayOf(4L, 3L, h.toLong(), w.toLong())
                OnnxTensor.createTensor(env, buf4, shape).use { tensor ->
                    session.run(mapOf(inputName to tensor)).use { result ->
                        val rows = result[0].value as? Array<*> ?: return@runCatching false
                        if (rows.size < 4) return@runCatching false
                        val v0 = rows[0] as? FloatArray ?: return@runCatching false
                        val v1 = rows[1] as? FloatArray ?: return@runCatching false
                        val v2 = rows[2] as? FloatArray ?: return@runCatching false
                        val v3 = rows[3] as? FloatArray ?: return@runCatching false
                        if (v0.size < 32 || v1.size < 32 || v2.size < 32 || v3.size < 32) return@runCatching false
                        val n0 = vectorL2Norm(v0)
                        val n1 = vectorL2Norm(v1)
                        val n2 = vectorL2Norm(v2)
                        val n3 = vectorL2Norm(v3)
                        if (n0 <= 1e-4f || n1 <= 1e-4f || n2 <= 1e-4f || n3 <= 1e-4f) return@runCatching false
                        outRawNorms?.add(n0)
                        outRawNorms?.add(n1)
                        outWeightedRaw.add(v0 to primaryWeight)
                        outWeightedRaw.add(v1 to primaryWeight)
                        outWeightedRaw.add(v2 to secondaryWeight)
                        outWeightedRaw.add(v3 to secondaryWeight)
                        true
                    }
                }
            }.getOrDefault(false)
        }
        if (!quadOk) {
            runInferenceFlippedPairRaw(primary, scaleWeight = primaryWeight, outWeightedRaw, outRawNorms)
            if (outWeightedRaw.isNotEmpty()) {
                runInferenceFlippedPairRaw(secondary, scaleWeight = secondaryWeight, outWeightedRaw, null)
            }
        }
    }

    /**
     * Runs horizontal-flip TTA (normal + mirrored) with ONCE-only pixel extraction & stabilization,
     * zero per-face buffer churn, direct ByteBuffer NCHW input, pre-L2 raw output retention, and
     * batched `[2, 3, 112, 112]` ONNX inference when the model supports dynamic batching.
     */
    private fun runInferenceFlippedPairRaw(
        bitmap: Bitmap,
        scaleWeight: Float,
        outWeightedRaw: MutableList<Pair<FloatArray, Float>>,
        outRawNorms: MutableList<Float>? = null
    ) = synchronized(inferenceLock) {
        val session = ensureSession() ?: return@synchronized
        val env = ortEnv ?: return@synchronized
        runCatching {
            val w = inputWidth
            val h = inputHeight
            val resized = if (bitmap.width == w && bitmap.height == h) {
                bitmap
            } else {
                Bitmap.createScaledBitmap(bitmap, w, h, true)
            }
            try {
                val planeSize = w * h
                val rawPixels = reusablePixels?.takeIf { it.size == planeSize }
                    ?: IntArray(planeSize).also { reusablePixels = it }
                resized.getPixels(rawPixels, 0, w, 0, 0, w, h)
                val pixels = stabilizeFaceCropPixelsIfNeeded(rawPixels)
                val singleSize = 3 * planeSize
                val pairSize = 2 * singleSize
                val arr2 = ensureNchwArray(pairSize)
                writeFaceViewsToArray(pixels, w, h, arr2, 0, includeFlip = true, bgr = isAdaFace101Active)

                if (supportsDynamicBatch || isUsingQnnNpu) {
                    val batched = ensureDirectFloatBuffer(reusableNchw2, pairSize).also { reusableNchw2 = it }
                    batched.put(arr2, 0, pairSize)
                    batched.position(0)
                    val batchOk = runCatching {
                        val shape = longArrayOf(2L, 3L, h.toLong(), w.toLong())
                        OnnxTensor.createTensor(env, batched, shape).use { tensor ->
                            session.run(mapOf(inputName to tensor)).use { result ->
                                val rawVal = result[0].value
                                val rows = rawVal as? Array<*>
                                if (rows != null && rows.size >= 2) {
                                    val v0 = rows[0] as? FloatArray
                                    val v1 = rows[1] as? FloatArray
                                    if (v0 != null && v0.size >= 32 && v1 != null && v1.size >= 32) {
                                        val n0 = vectorL2Norm(v0)
                                        val n1 = vectorL2Norm(v1)
                                        if (n0 > 1e-4f && n1 > 1e-4f) {
                                            outRawNorms?.add(n0)
                                            outRawNorms?.add(n1)
                                            outWeightedRaw.add(v0 to scaleWeight)
                                            outWeightedRaw.add(v1 to scaleWeight)
                                            true
                                        } else false
                                    } else false
                                } else false
                            }
                        }
                    }.getOrDefault(false)
                    if (batchOk) return@runCatching
                    if (isUsingQnnNpu) {
                        // Mid-scan QNN HTP failure: fall back cleanly to CPU session for this face instead of silently dropping it!
                        val activeKey = loadedModelName ?: activeModelAssetName
                        val fallbackFile = materializeModelFile(activeKey)
                        if (fallbackFile != null) {
                            runCatching {
                                OrtSession.SessionOptions().use { cpuOpts ->
                                    OnnxRuntimeSupport.configureSessionOptions(
                                        opts = cpuOpts,
                                        intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                                        enableXnnpack = false,
                                        isQuantizedInt8 = false,
                                        hasStaticShape = false,
                                        minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context)
                                    )
                                    val cpuSess = env.createSession(fallbackFile.absolutePath, cpuOpts)
                                    runCatching { ortSession?.close() }
                                    ortSession = cpuSess
                                    OnnxRuntimeSupport.clearActiveModelKey(activeKey)
                                    supportsDynamicBatch = true
                                    val fbShape = longArrayOf(2L, 3L, h.toLong(), w.toLong())
                                    batched.rewind()
                                    OnnxTensor.createTensor(env, batched, fbShape).use { t ->
                                        cpuSess.run(mapOf(inputName to t)).use { res ->
                                            val rows = res[0].value as? Array<*>
                                            val v0 = rows?.getOrNull(0) as? FloatArray
                                            val v1 = rows?.getOrNull(1) as? FloatArray
                                            if (v0 != null && v0.size >= 32 && v1 != null && v1.size >= 32) {
                                                val n0 = vectorL2Norm(v0)
                                                val n1 = vectorL2Norm(v1)
                                                if (n0 > 1e-4f && n1 > 1e-4f) {
                                                    outRawNorms?.add(n0)
                                                    outRawNorms?.add(n1)
                                                    outWeightedRaw.add(v0 to scaleWeight)
                                                    outWeightedRaw.add(v1 to scaleWeight)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        return@runCatching
                    }
                    supportsDynamicBatch = false
                }

                val nchw = ensureDirectFloatBuffer(reusableNchw1, singleSize).also { reusableNchw1 = it }
                val shape = longArrayOf(1L, 3L, h.toLong(), w.toLong())
                for (slot in 0..1) {
                    nchw.clear()
                    nchw.put(arr2, slot * singleSize, singleSize)
                    nchw.position(0)
                    OnnxTensor.createTensor(env, nchw, shape).use { inputTensor ->
                        session.run(mapOf(inputName to inputTensor)).use { result ->
                            val rawVal = result[0].value
                            val rawVec: FloatArray? = when (rawVal) {
                                is Array<*> -> rawVal.firstOrNull() as? FloatArray
                                is FloatArray -> rawVal
                                else -> null
                            }
                            if (rawVec != null && rawVec.size >= 32) {
                                val n = vectorL2Norm(rawVec)
                                if (n > 1e-4f) {
                                    outRawNorms?.add(n)
                                    outWeightedRaw.add(rawVec to scaleWeight)
                                }
                            }
                        }
                    }
                }
            } finally {
                if (resized !== bitmap) resized.recycle()
            }
        }
    }

    /**
     * Persists a face-centered portrait bitmap to `noBackupFilesDir/face_crops/`.
     */
    fun saveAvatarBitmap(avatar: Bitmap, faceId: String): String? = try {
        val file = File(faceCropsDir, avatarFileName(faceId))
        FileOutputStream(file).use { out ->
            avatar.compress(Bitmap.CompressFormat.JPEG, 90, out)
        }
        bumpAvatarRevision(file.name)
        file.absolutePath
    } catch (_: Throwable) {
        null
    }

    fun deleteCropFile(path: String?) {
        if (path.isNullOrBlank()) return
        runCatching {
            val f = File(path)
            f.delete()
            bumpAvatarRevision(f.name)
        }
    }

    fun clearAllCropFiles() {
        runCatching {
            faceCropsDir.listFiles()?.forEach { it.delete() }
            bumpAllAvatarRevisions()
        }
    }

    fun close() {
        synchronized(inferenceLock) {
            val prevKey = loadedModelName
            runCatching { ortSession?.close() }
            ortSession = null
            loadedModelName = null
            prevKey?.let(OnnxRuntimeSupport::clearActiveModelKey)
            initAttempted = false
            reusablePixels = null
            reusableNchwArr = null
            reusableNchw1 = null
            reusableNchw2 = null
            reusableNchw4 = null
            reusableNchwBatch = null
        }
    }

    data class CropRectF(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float
    )

    companion object {
        /** Normalize each pixel once into a heap FloatArray for single-call bulk transfer into direct NCHW buffer. */
        internal fun writeFaceViewsToArray(
            pixels: IntArray, w: Int, h: Int, dst: FloatArray, offset: Int, includeFlip: Boolean,
            bgr: Boolean = false
        ) {
            val plane = w * h
            val plane2 = plane * 2
            val flipBase = offset + 3 * plane
            val invStd = 1f / 127.5f
            val firstChannelShift = if (bgr) 0 else 16
            val lastChannelShift = 16 - firstChannelShift
            for (y in 0 until h) {
                val row = y * w
                val rowOff = offset + row
                val flipRowEnd = flipBase + row + w - 1
                for (x in 0 until w) {
                    val px = pixels[row + x]
                    val first = (((px shr firstChannelShift) and 255) - 127.5f) * invStd
                    val g = (((px shr 8) and 255) - 127.5f) * invStd
                    val last = (((px shr lastChannelShift) and 255) - 127.5f) * invStd
                    val i = rowOff + x
                    dst[i] = first
                    dst[i + plane] = g
                    dst[i + plane2] = last
                    if (includeFlip) {
                        val j = flipRowEnd - x
                        dst[j] = first
                        dst[j + plane] = g
                        dst[j + plane2] = last
                    }
                }
            }
        }

        /** Normalize each pixel once, writing its mirrored position into the next batch slot. */
        internal fun writeFaceViews(
            pixels: IntArray, w: Int, h: Int, dst: FloatBuffer, offset: Int, includeFlip: Boolean,
            bgr: Boolean = false
        ) {
            val plane = w * h
            val count = (if (includeFlip) 6 else 3) * plane
            val tmp = FloatArray(count)
            writeFaceViewsToArray(pixels, w, h, tmp, 0, includeFlip, bgr)
            val prevPos = dst.position()
            dst.position(offset)
            dst.put(tmp, 0, count)
            dst.position(prevPos)
        }

        internal const val ADAFACE_101_ASSET_NAME = "adaface_ir_101_fp16.onnx"
        internal const val FLAGSHIP_R100_QUANT_ASSET_NAME = "glintr100_fp16.onnx"
        internal const val FLAGSHIP_R100_MODEL_ASSET_NAME = "glintr100.onnx"
        internal const val FLAGSHIP_MODEL_ASSET_NAME = "w600k_r50.onnx"
        internal const val MODEL_ASSET_NAME = "w600k_mbf.onnx"
        private val CANDIDATE_MODEL_ASSETS = listOf(
            ADAFACE_101_ASSET_NAME,
            FLAGSHIP_R100_QUANT_ASSET_NAME,
            FLAGSHIP_R100_MODEL_ASSET_NAME,
            FLAGSHIP_MODEL_ASSET_NAME,
            MODEL_ASSET_NAME
        )
        private const val DEFAULT_INPUT_SIZE = 112
        const val DEFAULT_EMBEDDING_DIM = 512
        internal const val MAX_WEBGPU_BATCH_FACES = 8
        const val AVATAR_PADDING_FACTOR = 1.62f
        const val MIN_CENTERED_AVATAR_FACTOR = 1.12f
        const val AVATAR_SIZE_PX = 192

        internal fun avatarFileName(faceId: String): String {
            if (faceId.length <= 80 && faceId.all { it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it == '_' || it == '-' }) {
                return "$faceId.jpg"
            }
            val hash = java.util.UUID.nameUUIDFromBytes(faceId.toByteArray(Charsets.UTF_8))
            val suffix = when {
                faceId.endsWith("_v2") -> "_v2"
                faceId.endsWith("_v3") -> "_v3"
                else -> ""
            }
            return "$hash$suffix.jpg"
        }

        /**
         * Exact 2x2 integer box-filter halving used to eliminate Skia single-tap bilinear
         * downscale aliasing on large portraits before canonical 112x112 ArcFace affine warping.
         */
        internal fun halvePixelsBox2x2(
            pixels: IntArray,
            width: Int,
            height: Int
        ): Triple<IntArray, Int, Int> {
            val outW = (width / 2).coerceAtLeast(1)
            val outH = (height / 2).coerceAtLeast(1)
            val out = IntArray(outW * outH)
            for (y in 0 until outH) {
                val r0 = (y * 2) * width
                val r1 = (y * 2 + 1).coerceAtMost(height - 1) * width
                val dstRow = y * outW
                for (x in 0 until outW) {
                    val c0 = x * 2
                    val c1 = (c0 + 1).coerceAtMost(width - 1)
                    val p00 = pixels[r0 + c0]
                    val p01 = pixels[r0 + c1]
                    val p10 = pixels[r1 + c0]
                    val p11 = pixels[r1 + c1]
                    val a = (((p00 ushr 24) + (p01 ushr 24) + (p10 ushr 24) + (p11 ushr 24) + 2) ushr 2) and 0xFF
                    val r = ((((p00 ushr 16) and 0xFF) + ((p01 ushr 16) and 0xFF) +
                        ((p10 ushr 16) and 0xFF) + ((p11 ushr 16) and 0xFF) + 2) ushr 2) and 0xFF
                    val g = ((((p00 ushr 8) and 0xFF) + ((p01 ushr 8) and 0xFF) +
                        ((p10 ushr 8) and 0xFF) + ((p11 ushr 8) and 0xFF) + 2) ushr 2) and 0xFF
                    val b = (((p00 and 0xFF) + (p01 and 0xFF) + (p10 and 0xFF) + (p11 and 0xFF) + 2) ushr 2) and 0xFF
                    out[dstRow + x] = (a shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            return Triple(out, outW, outH)
        }

        /**
         * Remaps a full-source similarity transform onto a 2^k box-halved ROI rooted at `(x0, y0)`.
         * Exact pixel-center identity: `sx = x0 + factor * u`, `sy = y0 + factor * v`.
         */
        internal fun adjustTransformForBoxHalvedRoi(
            transform: FaceClusteringEngine.SimilarityTransform2D,
            x0: Int,
            y0: Int,
            factor: Int
        ): FaceClusteringEngine.SimilarityTransform2D {
            val f = factor.toFloat()
            val x0f = x0.toFloat()
            val y0f = y0.toFloat()
            return FaceClusteringEngine.SimilarityTransform2D(
                a = transform.a * f,
                b = transform.b * f,
                tx = transform.a * x0f - transform.b * y0f + transform.tx,
                ty = transform.b * x0f + transform.a * y0f + transform.ty
            )
        }

        /**
         * Phase 2: Canonical-Space Bilateral Completion (`u -> outSize - 1 - u`).
         *
         * Warps ONLY real in-bounds source pixels into `[outSize x outSize]` using inverse
         * similarity transform `(adjA, adjB, adjTx, adjTy)` via bilinear sampling, then completes
         * every out-of-bounds pixel from its canonical bilateral mirror `(outSize - 1 - u, v)`
         * with a 3-pixel linear feather ramp across the validity seam (and edge-clamp fallback
         * for non-symmetric clips like a cropped forehead).
         */
        internal fun canonicalBilateralCompletePixels(
            srcPx: IntArray,
            srcW: Int,
            srcH: Int,
            outSize: Int,
            adjA: Float,
            adjB: Float,
            adjTx: Float,
            adjTy: Float,
            adjDet: Float
        ): IntArray {
            val n = outSize * outSize
            val out = IntArray(n)
            val valid = BooleanArray(n)
            if (srcW < 2 || srcH < 2 || adjDet <= 1e-8f) return out
            val maxX = (srcW - 1).toFloat()
            val maxY = (srcH - 1).toFloat()

            for (v in 0 until outSize) {
                val ry = v.toFloat() - adjTy
                val rowOff = v * outSize
                for (u in 0 until outSize) {
                    val rx = u.toFloat() - adjTx
                    val sx = (adjA * rx + adjB * ry) / adjDet
                    val sy = (-adjB * rx + adjA * ry) / adjDet
                    if (sx in 0f..maxX && sy in 0f..maxY) {
                        val ix0 = sx.toInt().coerceIn(0, srcW - 1)
                        val iy0 = sy.toInt().coerceIn(0, srcH - 1)
                        val ix1 = (ix0 + 1).coerceAtMost(srcW - 1)
                        val iy1 = (iy0 + 1).coerceAtMost(srcH - 1)
                        val fx = (sx - ix0).coerceIn(0f, 1f)
                        val fy = (sy - iy0).coerceIn(0f, 1f)
                        val c00 = srcPx[iy0 * srcW + ix0]
                        val c10 = srcPx[iy0 * srcW + ix1]
                        val c01 = srcPx[iy1 * srcW + ix0]
                        val c11 = srcPx[iy1 * srcW + ix1]
                        val w00 = (1f - fx) * (1f - fy)
                        val w10 = fx * (1f - fy)
                        val w01 = (1f - fx) * fy
                        val w11 = fx * fy
                        val r = (w00 * ((c00 ushr 16) and 0xFF) + w10 * ((c10 ushr 16) and 0xFF) +
                            w01 * ((c01 ushr 16) and 0xFF) + w11 * ((c11 ushr 16) and 0xFF)).toInt().coerceIn(0, 255)
                        val g = (w00 * ((c00 ushr 8) and 0xFF) + w10 * ((c10 ushr 8) and 0xFF) +
                            w01 * ((c01 ushr 8) and 0xFF) + w11 * ((c11 ushr 8) and 0xFF)).toInt().coerceIn(0, 255)
                        val b = (w00 * (c00 and 0xFF) + w10 * (c10 and 0xFF) +
                            w01 * (c01 and 0xFF) + w11 * (c11 and 0xFF)).toInt().coerceIn(0, 255)
                        out[rowOff + u] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        valid[rowOff + u] = true
                    }
                }
            }

            // Fill missing horizontal border pixels via canonical bilateral mirror (u -> outSize - 1 - u)
            // with 3-pixel linear feather ramp across the validity seam.
            val origValid = valid.copyOf()
            for (v in 0 until outSize) {
                val rowOff = v * outSize
                for (u in 0 until outSize) {
                    if (origValid[rowOff + u]) continue
                    val mu = (outSize - 1) - u
                    if (origValid[rowOff + mu]) {
                        val mp = out[rowOff + mu]
                        var nearestDist = 999
                        var nearestPx = mp
                        for (d in 1..3) {
                            if (u - d >= 0 && origValid[rowOff + u - d]) {
                                nearestDist = d; nearestPx = out[rowOff + u - d]; break
                            }
                            if (u + d < outSize && origValid[rowOff + u + d]) {
                                nearestDist = d; nearestPx = out[rowOff + u + d]; break
                            }
                        }
                        out[rowOff + u] = if (nearestDist <= 3) {
                            val t = nearestDist / 4f
                            val r = (((nearestPx ushr 16) and 0xFF) * (1f - t) + ((mp ushr 16) and 0xFF) * t).toInt().coerceIn(0, 255)
                            val g = (((nearestPx ushr 8) and 0xFF) * (1f - t) + ((mp ushr 8) and 0xFF) * t).toInt().coerceIn(0, 255)
                            val b = ((nearestPx and 0xFF) * (1f - t) + (mp and 0xFF) * t).toInt().coerceIn(0, 255)
                            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        } else mp
                        valid[rowOff + u] = true
                    }
                }
            }

            // Edge-clamp fallback for any remaining invalid pixels (e.g., top-clipped forehead).
            var firstValidRow = -1
            for (v in 0 until outSize) {
                val rowOff = v * outSize
                var firstValid = -1
                for (u in 0 until outSize) {
                    if (valid[rowOff + u]) { firstValid = u; break }
                }
                if (firstValid >= 0) {
                    if (firstValidRow < 0) firstValidRow = v
                    val fillL = out[rowOff + firstValid]
                    for (u in 0 until firstValid) { out[rowOff + u] = fillL; valid[rowOff + u] = true }
                    var cur = fillL
                    for (u in firstValid until outSize) {
                        if (valid[rowOff + u]) cur = out[rowOff + u] else { out[rowOff + u] = cur; valid[rowOff + u] = true }
                    }
                }
            }
            if (firstValidRow > 0) {
                val srcOff = firstValidRow * outSize
                for (v in 0 until firstValidRow) {
                    System.arraycopy(out, srcOff, out, v * outSize, outSize)
                }
            }
            if (firstValidRow >= 0) {
                var lastValidRow = firstValidRow
                for (v in outSize - 1 downTo firstValidRow) {
                    if (valid[v * outSize]) { lastValidRow = v; break }
                }
                val srcOff = lastValidRow * outSize
                for (v in (lastValidRow + 1) until outSize) {
                    System.arraycopy(out, srcOff, out, v * outSize, outSize)
                }
            }
            return out
        }

        private val DARK_NEON_GAMMA_LUT: IntArray = IntArray(256) { i ->
            (Math.pow(i / 255.0, 0.72) * 255.0).roundToInt().coerceIn(0, 255)
        }

        /**
         * Fuses raw (pre-L2) ArcFace TTA vectors with optional per-scale weights so higher-norm
         * (sharper, better-aligned) views naturally carry more weight per QMagFace/ArcFace theory.
         */
        internal fun fusePreL2NormWeightedEmbeddings(
            weightedRaw: List<Pair<FloatArray, Float>>
        ): FloatArray {
            if (weightedRaw.isEmpty()) return FloatArray(0)
            val dim = weightedRaw.first().first.size
            if (dim <= 0) return FloatArray(0)
            val acc = FloatArray(dim)
            for ((vec, w) in weightedRaw) {
                if (vec.size != dim || w <= 0f) continue
                for (i in 0 until dim) acc[i] += vec[i] * w
            }
            return FaceClusteringEngine.l2Normalize(acc)
        }

        /**
         * Domain-faithful face crop stabilizer for `glintr100` / ArcFace:
         *  - Leaves ALL normal daylight, overcast, warm indoor tungsten, golden-hour, and
         *    melanin-rich skin portraits **100% untouched** (zero domain shift!).
         *  - Neutralizes ONLY genuine non-skin extreme neon/club LED casts (purple/blue/green LED
         *    or near-zero channel collapse `minC / maxC < 0.22`).
         *  - Applies **hue-preserving luminance gain** ONLY on genuinely crushed/underexposed or
         *    severely washed-out/foggy scans (`p95 < 92`, `span < 42`, or `p5 > 125 && span < 85`),
         *    ignoring transparent out-of-bounds border pixels (`alpha == 0`).
         */
        internal fun stabilizeFaceCropPixelsIfNeeded(pixels: IntArray): IntArray {
            if (pixels.isEmpty()) return pixels
            val hist = IntArray(256)
            var sumR = 0L
            var sumG = 0L
            var sumB = 0L
            var validCount = 0
            for (px in pixels) {
                // Skip transparent out-of-bounds pixels created by edge-cropped Canvas warps
                if ((px ushr 24) < 16) continue
                val r = (px shr 16) and 0xFF
                val g = (px shr 8) and 0xFF
                val b = px and 0xFF
                sumR += r
                sumG += g
                sumB += b
                val lum = ((77 * r + 150 * g + 29 * b) shr 8).coerceIn(0, 255)
                hist[lum]++
                validCount++
            }
            if (validCount < 16) return pixels
            val invN = 1f / validCount.toFloat()
            val meanR = sumR * invN
            val meanG = sumG * invN
            val meanB = sumB * invN
            val maxC = max(meanR, max(meanG, meanB)).coerceAtLeast(1f)
            val minC = minOf(meanR, minOf(meanG, meanB))
            val ratio = minC / maxC
            val extremeColorCast = FaceClusteringEngine.isExtremeColorCast(meanR, meanG, meanB)
            if (extremeColorCast) {
                val severity = ((0.45f - ratio) / 0.27f).coerceIn(0.35f, 1.0f)
                val monoBlend = (0.55f + 0.35f * severity).coerceIn(0.55f, 0.90f)
                val mono = FaceClusteringEngine.convertToChannelBalancedMonochrome(pixels)
                var monoSum = 0L
                for (i in pixels.indices) {
                    if ((pixels[i] ushr 24) >= 16) monoSum += ((mono[i] shr 16) and 0xFF)
                }
                val liftDarkNeon = (monoSum * invN) < 95f
                val out = IntArray(pixels.size)
                for (i in pixels.indices) {
                    val px = pixels[i]
                    if ((px ushr 24) < 16) {
                        out[i] = px
                        continue
                    }
                    val a = px and 0xFF000000.toInt()
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    val rawM = (mono[i] shr 16) and 0xFF
                    val m = if (liftDarkNeon) DARK_NEON_GAMMA_LUT[rawM] else rawM
                    val nr = (r + (m - r) * monoBlend).roundToInt().coerceIn(0, 255)
                    val ng = (g + (m - g) * monoBlend).roundToInt().coerceIn(0, 255)
                    val nb = (b + (m - b) * monoBlend).roundToInt().coerceIn(0, 255)
                    out[i] = a or (nr shl 16) or (ng shl 8) or nb
                }
                return out
            }

            val lowTarget = (validCount * 0.05f).toInt()
            val highTarget = (validCount * 0.95f).toInt()
            var acc = 0
            var p5 = 0
            var p95 = 255
            var foundLow = false
            for (i in 0..255) {
                acc += hist[i]
                if (!foundLow && acc >= lowTarget) {
                    p5 = i
                    foundLow = true
                }
                if (acc >= highTarget) {
                    p95 = i
                    break
                }
            }
            val span = (p95 - p5).coerceAtLeast(1)
            val needsStabilization = p95 < 92 || span < 42 || (p5 > 125 && span < 85)
            if (!needsStabilization || span < 10) return pixels

            // Hue-preserving luminance stretch (55% blend toward [18..238]) so severely dim or faded
            // scans recover facial contrast without shifting natural skin hue!
            val blend = 0.55f
            val invSpan = 220f / span.toFloat()
            val out = IntArray(pixels.size)
            for (i in pixels.indices) {
                val px = pixels[i]
                if ((px ushr 24) < 16) {
                    out[i] = px
                    continue
                }
                val a = px and 0xFF000000.toInt()
                val r = (px shr 16) and 0xFF
                val g = (px shr 8) and 0xFF
                val b = px and 0xFF
                val lum = (0.299f * r + 0.587f * g + 0.114f * b).coerceAtLeast(1f)
                val stretchedLum = ((lum - p5) * invSpan + 18f).coerceIn(0f, 255f)
                val targetLum = lum + (stretchedLum - lum) * blend
                val gain = (targetLum / lum).coerceIn(0.35f, 3.2f)
                val nr = (r * gain).roundToInt().coerceIn(0, 255)
                val ng = (g * gain).roundToInt().coerceIn(0, 255)
                val nb = (b * gain).roundToInt().coerceIn(0, 255)
                out[i] = a or (nr shl 16) or (ng shl 8) or nb
            }
            return out
        }

        /**
         * Computes an unrotated, strictly in-bounds square crop centered on the detected face.
         * Never extends outside `[0..imageWidth] x [0..imageHeight]`, eliminating black triangles
         * or black bars in circular People avatars while keeping the face centered in the circle.
         */
        internal fun computeCenteredAvatarCropRect(
            imageWidth: Int,
            imageHeight: Int,
            faceLeft: Float,
            faceTop: Float,
            faceRight: Float,
            faceBottom: Float,
            paddingFactor: Float = AVATAR_PADDING_FACTOR
        ): CropRectF? {
            if (imageWidth <= 0 || imageHeight <= 0) return null
            val imgW = imageWidth.toFloat()
            val imgH = imageHeight.toFloat()
            val fLeft = faceLeft.coerceIn(0f, imgW)
            val fTop = faceTop.coerceIn(0f, imgH)
            val fRight = faceRight.coerceIn(fLeft, imgW)
            val fBottom = faceBottom.coerceIn(fTop, imgH)
            val faceW = (fRight - fLeft).coerceAtLeast(16f)
            val faceH = (fBottom - fTop).coerceAtLeast(16f)
            val baseSize = max(faceW, faceH)

            val cx = (fLeft + fRight) * 0.5f
            // Subtle 6% upward bias centers eyes + hair naturally inside a circular avatar
            val targetCy = ((fTop + fBottom) * 0.5f - baseSize * 0.06f).coerceIn(0f, imgH)

            val maxPossibleSide = min(imgW, imgH)
            val desiredSide = (baseSize * paddingFactor).coerceAtMost(maxPossibleSide)
            val minCenteredSide = (baseSize * MIN_CENTERED_AVATAR_FACTOR).coerceAtMost(maxPossibleSide)

            // Largest symmetric square around (cx, targetCy) that stays 100% inside the photo
            val maxSymmetricHalf = minOf(cx, imgW - cx, targetCy, imgH - targetCy).coerceAtLeast(0f)
            val maxSymmetricSide = maxSymmetricHalf * 2f

            val finalSide = when {
                maxSymmetricSide >= desiredSide -> desiredSide
                maxSymmetricSide >= minCenteredSide -> maxSymmetricSide
                else -> minCenteredSide
            }.coerceIn(1f, maxPossibleSide)

            val half = finalSide * 0.5f
            val left = (cx - half).coerceIn(0f, (imgW - finalSide).coerceAtLeast(0f))
            val top = (targetCy - half).coerceIn(0f, (imgH - finalSide).coerceAtLeast(0f))
            return CropRectF(
                left = left,
                top = top,
                right = (left + finalSide).coerceAtMost(imgW),
                bottom = (top + finalSide).coerceAtMost(imgH)
            )
        }

        private val avatarCropRevisions = java.util.concurrent.ConcurrentHashMap<String, Int>()
        private val globalAvatarRevision = java.util.concurrent.atomic.AtomicInteger(0)

        internal fun bumpAvatarRevision(fileName: String) {
            if (fileName.isBlank()) return
            avatarCropRevisions.compute(fileName) { _, prev -> (prev ?: 0) + 1 }
        }

        internal fun bumpAllAvatarRevisions() {
            avatarCropRevisions.clear()
            globalAvatarRevision.incrementAndGet()
        }

        /** Lock-free, zero-disk-I/O cache-key suffix so overwritten face crops refresh immediately in Coil. */
        fun avatarCacheKeySuffix(fileName: String): String =
            "${globalAvatarRevision.get()}_${avatarCropRevisions[fileName] ?: 0}"
    }
}
