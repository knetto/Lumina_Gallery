package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Lightweight 100% offline **Pet Face Landmark & Alignment Engine** powered by Apache-2.0
 * OpenMMLab `RTMPose-m AP-10K` (`pet_landmarks_rtmpose_m_ap10k_fp16.onnx`, 26.0 MB, ~14 ms CPU):
 *  - Detects exact sub-pixel `(Left Eye, Right Eye, Nose, Neck)` coordinates + visibility scores
 *    across all domestic quadrupeds (cats, dogs, rabbits, guinea pigs, hamsters) in ANY pose
 *    (lying sideways, tilted ±80°, upside-down, close-up face, sitting).
 *  - Computes a canonical similarity transform (`Android Matrix`) that levels both eyes
 *    horizontally and centers the pet's face for `OpenNoodle-B Q4` (`"PHD2"` head embedding),
 *    just like `SCRFD` 5-point alignment prepares human faces for `AdaFace`.
 *  - Cleanly returns `null` on curled-up / back-only / overhead-tail photos where eyes & nose are
 *    occluded, preventing blanket/fur crops from polluting a pet's head prototype bank.
 */
class PetFaceAlignmentEngine(private val context: Context) {

    enum class PetViewpoint(val code: Int) {
        UNKNOWN(0),
        FRONT_FACE(1),
        LEFT_PROFILE(2),
        RIGHT_PROFILE(3),
        DORSAL_CURLED(4);

        companion object {
            fun fromCode(code: Int): PetViewpoint = when (code) {
                1 -> FRONT_FACE
                2 -> LEFT_PROFILE
                3 -> RIGHT_PROFILE
                4 -> DORSAL_CURLED
                else -> UNKNOWN
            }
        }
    }

    data class PetLandmarkPoint(
        val x: Float,
        val y: Float,
        val confidence: Float
    )

    data class PetFaceLandmarks(
        val leftEye: PetLandmarkPoint,
        val rightEye: PetLandmarkPoint,
        val nose: PetLandmarkPoint,
        val neck: PetLandmarkPoint,
        val allKeypoints: List<PetLandmarkPoint> = emptyList()
    )

    data class AlignedPetFaceTransform(
        val centerX: Float,
        val centerY: Float,
        val angleRad: Float,
        val cropSpan: Float,
        val eyeYRatio: Float,
        val confidence: Float,
        val isProfileFallback: Boolean = false,
        val profileLeft: Float = 0f,
        val profileTop: Float = 0f,
        val profileRight: Float = 0f,
        val profileBottom: Float = 0f
    )

    data class AlignedPetFace(
        val bitmap: Bitmap,
        val confidence: Float,
        val angleDegrees: Float,
        val isProfileFallback: Boolean
    )

    data class AlignedPetFaceOutcome(
        val face: AlignedPetFace?,
        val modelRan: Boolean,
        val viewpoint: PetViewpoint = PetViewpoint.UNKNOWN,
        val canonicalBodyRotationDeg: Int = 0
    )

    private val lock = Any()
    private var session: OrtSession? = null
    private var inputName: String = "input"
    private var initAttempted: Boolean = false
    private var inputChannels: FloatBuffer? = null
    private var reusableFloatArr: FloatArray? = null
    private var reusablePixels: IntArray? = null
    private var reusableCanvasBmp: Bitmap? = null
    private var reusableCanvas: Canvas? = null
    private var reusableSimccX: FloatArray? = null
    private var reusableSimccY: FloatArray? = null
    private val filterPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dstRect = Rect()

    val isInstalled: Boolean
        get() = AiModelStorage.hasModel(context, MODEL_ASSET_NAME, minBytes = MIN_MODEL_BYTES)

    fun onModelPackUpdated() {
        synchronized(lock) {
            if (!isInstalled && session != null) {
                runCatching { session?.close() }
                session = null
            }
            if (session == null) {
                initAttempted = false
            }
        }
    }

    private fun ensureSession(): OrtSession? {
        if (!isInstalled) return null
        if (session != null) return session
        if (initAttempted) return null
        initAttempted = true
        val file = AiModelStorage.resolveModelFile(context, MODEL_ASSET_NAME, minBytes = MIN_MODEL_BYTES)
            ?: return null
        val created = runCatching {
            val env = OrtEnvironment.getEnvironment()
            // Keep RTMPose-m AP-10K strictly on deterministic CPU (~14 ms per detected pet crop):
            // its 2-output rank-3 SimCC head (`[batch, 17, 512]`) with symbolic output dim can fail
            // or distort coordinates under WebGPU NHWC / QNN HTP FP16 EP, silently dropping all
            // `"PHD2"` pet head embeddings!
            OnnxRuntimeSupport.createSessionWithFallback(
                env = env,
                modelPath = file.absolutePath,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                enableXnnpack = false,
                enableNnapi = false,
                isQuantizedInt8 = false,
                hasStaticShape = false,
                minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                enableWebGpu = false,
                enableQnnHtp = false,
                context = context,
                modelKey = file.name
            ).also {
                android.util.Log.d(
                    "PetFaceAlign",
                    "Loaded deterministic CPU RTMPose-AP10K session: ${file.name}"
                )
            }
        }.onFailure { err ->
            android.util.Log.w("PetFaceAlign", "RTMPose-AP10K session init failed: ${err.message}", err)
        }.getOrNull() ?: return null
        inputName = created.inputNames.firstOrNull() ?: "input"
        session = created
        return session
    }

    /**
     * Runs `RTMPose-m AP-10K` on [petCrop] (using MMPose's standard `1.25×` margin letterbox)
     * and, when a pet face is clearly visible, renders an upright, eye-leveled `outSize × outSize`
     * aligned face [Bitmap]. Caller owns and must recycle `result.bitmap`.
     *
     * Returns `null` cleanly when the model is unavailable OR when the pet's face is hidden
     * (curled up asleep, back-only, overhead tail view).
     */
    fun detectAndAlignFace(
        petCrop: Bitmap,
        outSize: Int = DEFAULT_OUT_SIZE
    ): AlignedPetFace? = detectAndAlignFaceWithStatus(petCrop, outSize).face

    /**
     * Same as [detectAndAlignFace], additionally reporting whether `RTMPose-AP10K` actually ran
     * (`modelRan = true`) so callers distinguish a confirmed curled-up/headless pet from an
     * unavailable/failed landmark session.
     */
    fun detectAndAlignFaceWithStatus(
        petCrop: Bitmap,
        outSize: Int = DEFAULT_OUT_SIZE
    ): AlignedPetFaceOutcome = synchronized(lock) {
        if (petCrop.width < MIN_CROP_SIDE || petCrop.height < MIN_CROP_SIDE) {
            return@synchronized AlignedPetFaceOutcome(face = null, modelRan = false)
        }
        val ortSession = ensureSession()
            ?: return@synchronized AlignedPetFaceOutcome(face = null, modelRan = false)

        val upright = runSingleOrientationLocked(ortSession, petCrop, outSize)
        if (upright.face != null || !upright.modelRan || minOf(petCrop.width, petCrop.height) < 64) {
            return@synchronized upright
        }

        // Overhead / sideways / upside-down pet head-alignment retry (`180°`, `90°`, `270°`):
        // When `0°` RTMPose returns null on a sizable crop (`>= 64 px`), probe quarter-turns
        // strictly for a high-confidence 2-eye frontal lock (`>= 0.58f`, never profile guesses!)
        // to recover an eye-leveled upright `"PHD2"` head crop (`0 ms` cost on upright pets!).
        var bestOutcome: AlignedPetFaceOutcome? = null
        for (deg in ROTATED_RETRY_ANGLES_DEG) {
            val mat = Matrix().apply { postRotate(deg.toFloat()) }
            val rotated = runCatching {
                Bitmap.createBitmap(petCrop, 0, 0, petCrop.width, petCrop.height, mat, true)
            }.getOrNull() ?: continue
            val candidate = try {
                runSingleOrientationLocked(ortSession, rotated, outSize)
            } finally {
                if (rotated !== petCrop) rotated.recycle()
            }
            val candFace = candidate.face
            if (candFace != null && !candFace.isProfileFallback && candFace.confidence >= ROTATED_RETRY_MIN_CONFIDENCE) {
                val prevFace = bestOutcome?.face
                val candScore = rotatedCandidateRankScore(candFace.confidence, candFace.isProfileFallback)
                val prevScore = if (prevFace != null) {
                    rotatedCandidateRankScore(prevFace.confidence, prevFace.isProfileFallback)
                } else -1f
                if (candScore > prevScore) {
                    prevFace?.bitmap?.let { if (!it.isRecycled) it.recycle() }
                    bestOutcome = candidate.copy(canonicalBodyRotationDeg = deg)
                } else {
                    candFace.bitmap.let { if (!it.isRecycled) it.recycle() }
                }
                if (candFace.confidence >= ROTATED_RETRY_EARLY_STOP_CONFIDENCE) {
                    break
                }
            } else {
                candFace?.bitmap?.let { if (!it.isRecycled) it.recycle() }
            }
        }
        bestOutcome ?: upright
    }

    private fun runSingleOrientationLocked(
        ortSession: OrtSession,
        petCrop: Bitmap,
        outSize: Int
    ): AlignedPetFaceOutcome {
        val sw = petCrop.width
        val sh = petCrop.height
        val sz = INPUT_SIZE
        val eff = sz.toFloat() / MMPOSE_MARGIN_SCALE
        val scale = minOf(eff / sw.toFloat(), eff / sh.toFloat())
        val nw = (sw * scale).roundToInt().coerceIn(8, sz)
        val nh = (sh * scale).roundToInt().coerceIn(8, sz)
        val dx = (sz - nw) / 2
        val dy = (sz - nh) / 2

        val canvasBmp = reusableCanvasBmp?.takeIf { !it.isRecycled && it.width == sz && it.height == sz }
            ?: runCatching { Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888) }.getOrNull()?.also {
                reusableCanvasBmp = it
                reusableCanvas = Canvas(it)
            } ?: return AlignedPetFaceOutcome(face = null, modelRan = false)
        val canvas = reusableCanvas ?: Canvas(canvasBmp).also { reusableCanvas = it }
        var inferenceSucceeded = false
        val landmarks = run {
            canvas.drawColor(Color.rgb(PAD_GRAY, PAD_GRAY, PAD_GRAY))
            dstRect.set(dx, dy, dx + nw, dy + nh)
            canvas.drawBitmap(petCrop, null, dstRect, filterPaint)

            val plane = sz * sz
            val pixels = reusablePixels?.takeIf { it.size == plane }
                ?: IntArray(plane).also { reusablePixels = it }
            canvasBmp.getPixels(pixels, 0, sz, 0, 0, sz, sz)

            val totalFloats = plane * 3
            val arr = reusableFloatArr?.takeIf { it.size == totalFloats }
                ?: FloatArray(totalFloats).also { reusableFloatArr = it }
            val plane2 = plane * 2
            for (i in 0 until plane) {
                val px = pixels[i]
                arr[i] = (((px shr 16) and 0xFF).toFloat() - MEAN_R) * INV_STD_R
                arr[i + plane] = (((px shr 8) and 0xFF).toFloat() - MEAN_G) * INV_STD_G
                arr[i + plane2] = ((px and 0xFF).toFloat() - MEAN_B) * INV_STD_B
            }
            val buf = inputChannels?.takeIf { it.capacity() == totalFloats }
                ?: ByteBuffer.allocateDirect(totalFloats * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer().also { inputChannels = it }
            buf.clear()
            buf.put(arr, 0, totalFloats)
            buf.rewind()

            runCatching {
                val env = OrtEnvironment.getEnvironment()
                OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, sz.toLong(), sz.toLong())).use { tensor ->
                    ortSession.run(mapOf(inputName to tensor)).use { result ->
                        if (result.size() < 2) {
                            android.util.Log.w("PetFaceAlign", "RTMPose-AP10K unexpected output count: ${result.size()}")
                            return@runCatching null
                        }
                        val outX = result[0] as? OnnxTensor ?: return@runCatching null
                        val outY = result[1] as? OnnxTensor ?: return@runCatching null
                        val shapeX = outX.info.shape
                        val shapeY = outY.info.shape
                        if (shapeX.size < 3 || shapeY.size < 3) {
                            android.util.Log.w("PetFaceAlign", "RTMPose-AP10K unexpected output rank: ${shapeX.contentToString()}")
                            return@runCatching null
                        }
                        val numKps = shapeX[1].toInt()
                        val binsX = shapeX[2].toInt()
                        val binsY = shapeY[2].toInt()
                        if (numKps < 4 || binsX < 64 || binsY != binsX) {
                            android.util.Log.w("PetFaceAlign", "RTMPose-AP10K unexpected output shape: ${shapeX.contentToString()} / ${shapeY.contentToString()}")
                            return@runCatching null
                        }
                        // Read all AP-10K keypoints (up to 17) at zero extra neural pass so we get
                        // free viewpoint classification (FRONT / LEFT_FLANK / RIGHT_FLANK / DORSAL_CURLED).
                        val kpsToRead = minOf(numKps, AP10K_KEYPOINT_COUNT)
                        val needed = kpsToRead * binsX
                        val fbX = outX.floatBuffer
                        val fbY = outY.floatBuffer
                        if (fbX.remaining() < needed || fbY.remaining() < needed) return@runCatching null
                        val arrX = reusableSimccX?.takeIf { it.size == needed }
                            ?: FloatArray(needed).also { reusableSimccX = it }
                        val arrY = reusableSimccY?.takeIf { it.size == needed }
                            ?: FloatArray(needed).also { reusableSimccY = it }
                        fbX.get(arrX, 0, needed)
                        fbY.get(arrY, 0, needed)
                        inferenceSucceeded = true
                        decodeSimCcLandmarks(
                            simccX = arrX,
                            simccY = arrY,
                            bins = binsX,
                            scale = scale,
                            dx = dx,
                            dy = dy,
                            keypointCount = kpsToRead
                        )
                    }
                }
            }.onFailure { err ->
                android.util.Log.w("PetFaceAlign", "RTMPose-AP10K inference failed: ${err.message}")
            }.getOrNull()
        } ?: return AlignedPetFaceOutcome(face = null, modelRan = inferenceSucceeded)

        val viewpoint = classifyPetViewpoint(landmarks.allKeypoints)
        val transform = computeAlignedFaceTransform(
            landmarks = landmarks,
            imageWidth = sw,
            imageHeight = sh
        ) ?: return AlignedPetFaceOutcome(face = null, modelRan = true, viewpoint = viewpoint)

        val rendered = renderAlignedPetFace(petCrop, transform, outSize)
            ?: return AlignedPetFaceOutcome(face = null, modelRan = true, viewpoint = viewpoint)
        return AlignedPetFaceOutcome(
            face = AlignedPetFace(
                bitmap = rendered,
                confidence = transform.confidence,
                angleDegrees = Math.toDegrees(transform.angleRad.toDouble()).toFloat(),
                isProfileFallback = transform.isProfileFallback
            ),
            modelRan = true,
            viewpoint = viewpoint
        )
    }

    fun close() {
        synchronized(lock) {
            runCatching { session?.close() }
            session = null
            initAttempted = false
            inputChannels = null
            reusableFloatArr = null
            reusablePixels = null
            runCatching { reusableCanvasBmp?.recycle() }
            reusableCanvasBmp = null
            reusableCanvas = null
            reusableSimccX = null
            reusableSimccY = null
        }
    }

    companion object {
        internal const val MODEL_ASSET_NAME = "pet_landmarks_rtmpose_m_ap10k_fp16.onnx"
        private const val MIN_MODEL_BYTES = 20_000_000L
        internal const val INPUT_SIZE = 256
        internal const val SIMCC_SPLIT_RATIO = 2.0f
        internal const val MMPOSE_MARGIN_SCALE = 1.25f
        internal const val DEFAULT_OUT_SIZE = 224
        private const val MIN_CROP_SIDE = 48
        private const val PAD_GRAY = 128

        internal const val AP10K_KEYPOINT_COUNT = 17
        internal const val DEFAULT_CONF_THRESHOLD = 0.48f
        internal const val DEFAULT_EYE_SPAN_RATIO = 0.32f
        internal const val DEFAULT_EYE_Y_RATIO = 0.45f
        internal val ROTATED_RETRY_ANGLES_DEG = intArrayOf(180, 90, 270)
        internal const val ROTATED_RETRY_MIN_CONFIDENCE = 0.58f
        internal const val ROTATED_RETRY_EARLY_STOP_CONFIDENCE = 0.72f

        /**
         * Ranks rotated RTMPose candidate orientations preferring full 2-eye frontal alignments
         * over single-eye profile fallbacks at comparable confidence.
         */
        internal fun rotatedCandidateRankScore(confidence: Float, isProfileFallback: Boolean): Float =
            confidence - (if (isProfileFallback) 0.08f else 0f)

        private const val MEAN_R = 123.675f
        private const val MEAN_G = 116.28f
        private const val MEAN_B = 103.53f
        private const val INV_STD_R = 1f / 58.395f
        private const val INV_STD_G = 1f / 57.12f
        private const val INV_STD_B = 1f / 57.375f

        /**
         * Pure-Kotlin SimCC argmax decoder for AP-10K keypoints:
         * `0 = Left Eye`, `1 = Right Eye`, `2 = Nose`, `3 = Neck`, `4 = Root of Tail`,
         * `5 = L Shoulder`, `8 = R Shoulder`, `11 = L Hip`, `14 = R Hip`.
         * Maps sub-pixel SimCC coordinates back to original crop pixel space.
         */
        internal fun decodeSimCcLandmarks(
            simccX: FloatArray,
            simccY: FloatArray,
            bins: Int,
            scale: Float,
            dx: Int,
            dy: Int,
            keypointCount: Int = 4
        ): PetFaceLandmarks? {
            val count = keypointCount.coerceAtLeast(4)
            if (bins <= 0 || scale <= 1e-6f || simccX.size < 4 * bins || simccY.size < 4 * bins) {
                return null
            }
            val actualCount = minOf(count, simccX.size / bins, simccY.size / bins)
            fun decodeOne(kpIndex: Int): PetLandmarkPoint {
                val off = kpIndex * bins
                var bestX = 0
                var maxX = Float.NEGATIVE_INFINITY
                var bestY = 0
                var maxY = Float.NEGATIVE_INFINITY
                for (i in 0 until bins) {
                    val vx = simccX[off + i]
                    if (vx > maxX) {
                        maxX = vx
                        bestX = i
                    }
                    val vy = simccY[off + i]
                    if (vy > maxY) {
                        maxY = vy
                        bestY = i
                    }
                }
                val x = ((bestX.toFloat() / SIMCC_SPLIT_RATIO) - dx.toFloat()) / scale
                val y = ((bestY.toFloat() / SIMCC_SPLIT_RATIO) - dy.toFloat()) / scale
                // Both X and Y marginal SimCC peaks must be confident (min prevents 1D-peak false passes).
                val conf = minOf(maxX, maxY)
                return PetLandmarkPoint(x = x, y = y, confidence = conf)
            }
            val all = ArrayList<PetLandmarkPoint>(actualCount)
            for (k in 0 until actualCount) all.add(decodeOne(k))
            return PetFaceLandmarks(
                leftEye = all[0],
                rightEye = all[1],
                nose = all[2],
                neck = all[3],
                allKeypoints = all
            )
        }

        /**
         * Classifies a pet's canonical viewpoint from AP-10K 17-point skeleton predictions
         * (`0 ms` extra neural inference!) so prototype banks never evict rare flank or curled-up
         * poses and frontal asymmetric markings stay preserved.
         */
        internal fun classifyPetViewpoint(
            keypoints: List<PetLandmarkPoint>,
            confThreshold: Float = DEFAULT_CONF_THRESHOLD
        ): PetViewpoint {
            if (keypoints.size < 4) return PetViewpoint.UNKNOWN
            fun isVis(idx: Int): Boolean =
                idx < keypoints.size && keypoints[idx].confidence.isFinite() && keypoints[idx].confidence >= confThreshold
            val hasLe = isVis(0)
            val hasRe = isVis(1)
            val hasNose = isVis(2)
            val hasNeck = isVis(3)

            if (hasLe && hasRe && hasNose) {
                val le = keypoints[0]
                val re = keypoints[1]
                val nose = keypoints[2]
                val iod = hypot((le.x - re.x).toDouble(), (le.y - re.y).toDouble()).toFloat()
                if (iod > 1e-3f) {
                    val eyeCx = 0.5f * (le.x + re.x)
                    val eyeCy = 0.5f * (le.y + re.y)
                    val eyeNose = hypot((nose.x - eyeCx).toDouble(), (nose.y - eyeCy).toDouble()).toFloat()
                    // Strong sideways offset relative to inter-ocular axis indicates 3/4 profile.
                    // In AP-10K, idx 0 = anatomical Left Eye (viewer-right when camera-facing),
                    // so `(ex, ey) = (le - re) / iod` points viewer-right; dot with `(ex, ey)` gives
                    // positive for viewer-right (`RIGHT_PROFILE`), matching the 1-eye side branch!
                    val ex = (le.x - re.x) / iod
                    val ey = (le.y - re.y) / iod
                    val lateral = (nose.x - eyeCx) * ex + (nose.y - eyeCy) * ey
                    if (abs(lateral) > iod * 0.65f && eyeNose > iod * 0.6f) {
                        val refX = if (hasNeck) keypoints[3].x else eyeCx
                        val refY = if (hasNeck) keypoints[3].y else eyeCy
                        val dirAlongEyeAxis = (nose.x - refX) * ex + (nose.y - refY) * ey
                        return if (dirAlongEyeAxis < 0f) PetViewpoint.LEFT_PROFILE else PetViewpoint.RIGHT_PROFILE
                    }
                    if (iod >= eyeNose * 0.48f) return PetViewpoint.FRONT_FACE
                }
            }
            if ((hasLe || hasRe) && hasNose) {
                val eye = if (hasLe) keypoints[0] else keypoints[1]
                val nose = keypoints[2]
                val refPt = when {
                    hasNeck -> keypoints[3]
                    isVis(4) -> keypoints[4] // root of tail
                    isVis(5) && isVis(8) -> PetLandmarkPoint(
                        0.5f * (keypoints[5].x + keypoints[8].x),
                        0.5f * (keypoints[5].y + keypoints[8].y),
                        minOf(keypoints[5].confidence, keypoints[8].confidence)
                    )
                    else -> eye
                }
                // Roll-aware sign when eye->neck establishes head "up" axis; otherwise fall back to X delta.
                val headDx = nose.x - refPt.x
                val headDy = nose.y - refPt.y
                val eyeToRefX = eye.x - refPt.x
                val eyeToRefY = eye.y - refPt.y
                val eyeRefLen = hypot(eyeToRefX.toDouble(), eyeToRefY.toDouble()).toFloat()
                if (refPt !== eye && eyeRefLen > 4f) {
                    // 2D cross product of (ref -> eye) x (ref -> nose) is rotation-invariant!
                    val cross = eyeToRefX * headDy - eyeToRefY * headDx
                    if (abs(cross) > eyeRefLen * 1.5f) {
                        return if (cross < 0f) PetViewpoint.LEFT_PROFILE else PetViewpoint.RIGHT_PROFILE
                    }
                }
                return if (headDx < 0f) PetViewpoint.LEFT_PROFILE else PetViewpoint.RIGHT_PROFILE
            }
            if (!hasLe && !hasRe && !hasNose) {
                val torsoIndices = intArrayOf(3, 4, 5, 8, 11, 14)
                var visTorso = 0
                for (ti in torsoIndices) if (isVis(ti)) visTorso++
                if (visTorso >= 2) return PetViewpoint.DORSAL_CURLED
            }
            return PetViewpoint.UNKNOWN
        }

        /**
         * Pure-Kotlin similarity/crop transform solver from AP-10K eyes + nose + neck landmarks.
         * Returns `null` whenever eyes/nose are occluded or geometrically inconsistent (e.g. curled-up
         * back or overhead tail views) so invalid crops never enter the head prototype bank!
         */
        internal fun computeAlignedFaceTransform(
            landmarks: PetFaceLandmarks,
            imageWidth: Int,
            imageHeight: Int,
            confThreshold: Float = DEFAULT_CONF_THRESHOLD,
            eyeSpanRatio: Float = DEFAULT_EYE_SPAN_RATIO,
            eyeYRatio: Float = DEFAULT_EYE_Y_RATIO
        ): AlignedPetFaceTransform? {
            if (imageWidth < 16 || imageHeight < 16) return null
            val w = imageWidth.toFloat()
            val h = imageHeight.toFloat()
            val maxSide = maxOf(w, h)
            val minSide = minOf(w, h)

            val le = landmarks.leftEye
            val re = landmarks.rightEye
            val nose = landmarks.nose
            val neck = landmarks.neck

            val hasLe = le.confidence.isFinite() && le.confidence >= confThreshold
            val hasRe = re.confidence.isFinite() && re.confidence >= confThreshold
            val hasNose = nose.confidence.isFinite() && nose.confidence >= confThreshold
            if (!(hasLe && hasRe) && !((hasLe || hasRe) && hasNose)) {
                return null
            }

            if (hasLe && hasRe) {
                val dx = le.x - re.x
                val dy = le.y - re.y
                val iod = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                if (!iod.isFinite() || iod < maxSide * 0.03f) return null

                val eyeCx = 0.5f * (le.x + re.x)
                val eyeCy = 0.5f * (le.y + re.y)
                if (eyeCx < -w * 0.15f || eyeCx > w * 1.15f || eyeCy < -h * 0.15f || eyeCy > h * 1.15f) {
                    return null
                }

                var angle = atan2(dy.toDouble(), dx.toDouble()).toFloat()
                val refPt = when {
                    hasNose -> nose
                    neck.confidence.isFinite() && neck.confidence >= confThreshold -> neck
                    else -> null
                }
                if (refPt != null) {
                    val nx = refPt.x - eyeCx
                    val ny = refPt.y - eyeCy
                    // Downward unit normal to (re -> le) in y-down image coords is (-dy/iod, dx/iod).
                    // If nose/neck lies on the opposite side (upside-down cat or swapped L/R eyes),
                    // rotate 180° so the aligned face is always right-side up!
                    val dotDown = (-dy * nx + dx * ny) / iod
                    if (dotDown < -iod * 0.12f) {
                        angle = wrapRadians(angle + Math.PI.toFloat())
                    }
                } else if (abs(angle) > Math.PI.toFloat() * 0.65f) {
                    angle = wrapRadians(angle + Math.PI.toFloat())
                }

                val faceRef = if (hasNose) {
                    val eyeNose = hypot((nose.x - eyeCx).toDouble(), (nose.y - eyeCy).toDouble()).toFloat()
                    if (!eyeNose.isFinite() || eyeNose > maxOf(iod * 3.5f, maxSide * 0.45f)) {
                        return null
                    }
                    maxOf(iod, eyeNose * 1.12f)
                } else {
                    iod
                }

                val cropSpan = (faceRef / eyeSpanRatio.coerceIn(0.15f, 0.60f))
                    .coerceIn(minSide * 0.25f, maxSide * 1.30f)
                val faceConf = if (hasNose) {
                    (le.confidence + re.confidence + nose.confidence) / 3f
                } else {
                    minOf(le.confidence, re.confidence)
                }
                return AlignedPetFaceTransform(
                    centerX = eyeCx,
                    centerY = eyeCy,
                    angleRad = angle,
                    cropSpan = cropSpan,
                    eyeYRatio = eyeYRatio,
                    confidence = faceConf,
                    isProfileFallback = false
                )
            } else {
                // True side-profile view (1 eye + nose): frame tightly around eye+nose upright
                val eye = if (hasLe) le else re
                val dEn = hypot((nose.x - eye.x).toDouble(), (nose.y - eye.y).toDouble()).toFloat()
                if (!dEn.isFinite() || dEn < maxSide * 0.03f || dEn > maxSide * 0.45f) {
                    return null
                }
                val cx = 0.55f * eye.x + 0.45f * nose.x
                val cy = 0.55f * eye.y + 0.45f * nose.y
                if (cx < -w * 0.15f || cx > w * 1.15f || cy < -h * 0.15f || cy > h * 1.15f) {
                    return null
                }
                val half = (dEn * 1.8f).coerceIn(minSide * 0.22f, maxSide * 0.58f)
                val left = (cx - half).coerceIn(0f, w - 8f)
                val top = (cy - half).coerceIn(0f, h - 8f)
                val right = (cx + half).coerceIn(left + 8f, w)
                val bottom = (cy + half).coerceIn(top + 8f, h)
                // Estimate true head tilt on side profiles from (eye, nose) vector relative to
                // canonical horizontal snout axis (clamped gently to +/-35 deg to avoid jitter).
                val profileAngleRad = if (nose.x >= eye.x) {
                    (kotlin.math.atan2((nose.y - eye.y).toDouble(), (nose.x - eye.x).toDouble()).toFloat() - 0.35f)
                        .coerceIn(-0.61f, 0.61f)
                } else {
                    -(kotlin.math.atan2((nose.y - eye.y).toDouble(), (eye.x - nose.x).toDouble()).toFloat() - 0.35f)
                        .coerceIn(-0.61f, 0.61f)
                }
                return AlignedPetFaceTransform(
                    centerX = cx,
                    centerY = cy,
                    angleRad = profileAngleRad,
                    cropSpan = (2f * half).coerceAtLeast(16f),
                    eyeYRatio = eyeYRatio,
                    confidence = minOf(eye.confidence, nose.confidence),
                    isProfileFallback = true,
                    profileLeft = left,
                    profileTop = top,
                    profileRight = right,
                    profileBottom = bottom
                )
            }
        }

        private fun wrapRadians(rad: Float): Float {
            var r = rad
            val twoPi = (2.0 * Math.PI).toFloat()
            val pi = Math.PI.toFloat()
            while (r > pi) r -= twoPi
            while (r < -pi) r += twoPi
            return r
        }

        internal fun renderAlignedPetFace(
            src: Bitmap,
            transform: AlignedPetFaceTransform,
            outSize: Int = DEFAULT_OUT_SIZE
        ): Bitmap? {
            if (outSize < 32) return null
            val out = runCatching { Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888) }.getOrNull()
                ?: return null
            val canvas = Canvas(out)
            canvas.drawColor(Color.rgb(PAD_GRAY, PAD_GRAY, PAD_GRAY))
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
            if (transform.isProfileFallback) {
                if (kotlin.math.abs(transform.angleRad) >= 0.05f) {
                    val scale = outSize.toFloat() / transform.cropSpan.coerceAtLeast(1f)
                    val matrix = Matrix().apply {
                        postTranslate(-transform.centerX, -transform.centerY)
                        postRotate((-Math.toDegrees(transform.angleRad.toDouble())).toFloat())
                        postScale(scale, scale)
                        postTranslate(outSize * 0.5f, outSize * 0.5f)
                    }
                    canvas.drawBitmap(src, matrix, paint)
                } else {
                    val srcRect = Rect(
                        transform.profileLeft.roundToInt().coerceIn(0, src.width - 1),
                        transform.profileTop.roundToInt().coerceIn(0, src.height - 1),
                        transform.profileRight.roundToInt().coerceIn(1, src.width),
                        transform.profileBottom.roundToInt().coerceIn(1, src.height)
                    )
                    val cw = (srcRect.width()).coerceAtLeast(1)
                    val ch = (srcRect.height()).coerceAtLeast(1)
                    val s = outSize.toFloat() / maxOf(cw, ch).toFloat()
                    val dw = cw * s
                    val dh = ch * s
                    val dx = (outSize - dw) * 0.5f
                    val dy = (outSize - dh) * 0.5f
                    canvas.drawBitmap(src, srcRect, RectF(dx, dy, dx + dw, dy + dh), paint)
                }
            } else {
                val scale = outSize.toFloat() / transform.cropSpan.coerceAtLeast(1f)
                val matrix = Matrix().apply {
                    postTranslate(-transform.centerX, -transform.centerY)
                    postRotate((-Math.toDegrees(transform.angleRad.toDouble())).toFloat())
                    postScale(scale, scale)
                    postTranslate(outSize * 0.5f, outSize * transform.eyeYRatio)
                }
                canvas.drawBitmap(src, matrix, paint)
            }
            return out
        }
    }
}
