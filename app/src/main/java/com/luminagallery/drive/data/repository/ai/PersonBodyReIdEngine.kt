package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * Lightweight on-device Person Body / Outfit Re-ID engine powered by `osnet_ain_x1_0_msmt17.onnx`
 * (~8.74 MB, dynamic batch, bundled directly inside `app/src/main/assets/`).
 *
 * Extracts a 512-dim L2-normalized clothing/body descriptor from masked person crops so side
 * profiles, hats, sunglasses, and kids looking away still group accurately within the same outing
 * without polluting the embedding with background clutter.
 */
internal class PersonBodyReIdEngine(private val context: Context) {

    private val inferenceLock = Any()
    private var session: OrtSession? = null
    private var inputName: String = "input"
    private var inputHeight: Int = DEFAULT_INPUT_HEIGHT
    private var inputWidth: Int = DEFAULT_INPUT_WIDTH
    private var initAttempted: Boolean = false
    private var reusablePixels: IntArray? = null
    private var reusableInputBuffer: FloatBuffer? = null
    private var reusableInputArr: FloatArray? = null
    private var reusableScaledBitmap: Bitmap? = null
    private var reusableScaledCanvas: Canvas? = null
    private val reusableScalePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val reusableDstRect = Rect()
    private var supportsBatch2: Boolean? = null

    val isAvailable: Boolean
        get() = AiModelStorage.hasModel(context, ASSET_NAME, minBytes = MIN_MODEL_BYTES)

    val isUsingWebGpu: Boolean
        get() = OnnxRuntimeSupport.isWebGpuActiveFor(ASSET_NAME)

    val isUsingQnnNpu: Boolean
        get() = OnnxRuntimeSupport.isQnnHtpActiveFor(ASSET_NAME)

    private fun ensureSession(): OrtSession? {
        session?.let { return it }
        synchronized(inferenceLock) {
            session?.let { return it }
            if (initAttempted) return null
            initAttempted = true
            runCatching {
                val modelFile = AiModelStorage.resolveModelFile(
                    context = context,
                    fileName = ASSET_NAME,
                    minBytes = MIN_MODEL_BYTES
                ) ?: return@runCatching
                val env = OrtEnvironment.getEnvironment()
                val created = OnnxRuntimeSupport.createSessionWithFallback(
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
                    modelKey = ASSET_NAME,
                    enableQnnHtp = true,
                    qnnSymbolicDims = mapOf("batch" to 2L),
                    qnnVerifier = { qnnSess ->
                        val verifyIn = qnnSess.inputNames.firstOrNull() ?: "crops"
                        val inInfo = qnnSess.inputInfo[verifyIn]?.info as? TensorInfo
                        val shape = inInfo?.shape
                        val vh = shape?.getOrNull(2)?.toInt()?.takeIf { it >= 64 } ?: DEFAULT_INPUT_HEIGHT
                        val vw = shape?.getOrNull(3)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_WIDTH
                        val singleCount = 3 * vh * vw
                        val buf = ByteBuffer.allocateDirect(2 * singleCount * Float.SIZE_BYTES)
                            .order(ByteOrder.nativeOrder()).asFloatBuffer()
                        val probeArr = FloatArray(2 * singleCount) { i -> ((i % 23) - 11) * 0.07f }
                        buf.put(probeArr)
                        buf.rewind()
                        val shape2 = longArrayOf(2L, 3L, vh.toLong(), vw.toLong())
                        OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
                            env = env,
                            modelPath = modelFile.absolutePath,
                            accelSession = qnnSess,
                            isQuantizedInt8 = false,
                            extractVector = { s ->
                                val inN = s.inputNames.firstOrNull() ?: verifyIn
                                buf.rewind()
                                OnnxTensor.createTensor(env, buf, shape2).use { t ->
                                    s.run(mapOf(inN to t)).use { res ->
                                        val rows = extractBatchFloats(res.firstOrNull()?.value, expectedRows = 2)
                                            ?: return@use null
                                        fuseNormalizedPair(rows[0], rows[1])
                                    }
                                }
                            },
                            minCosine = 0.995f,
                            maxNormRelDiff = 0.03f,
                            maxSpeedRatio = 0.90
                        )
                    },
                    gpuVerifier = { sess ->
                        val verifyIn = sess.inputNames.firstOrNull() ?: "crops"
                        val inInfo = sess.inputInfo[verifyIn]?.info as? TensorInfo
                        val shape = inInfo?.shape
                        val vh = shape?.getOrNull(2)?.toInt()?.takeIf { it >= 64 } ?: DEFAULT_INPUT_HEIGHT
                        val vw = shape?.getOrNull(3)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_WIDTH
                        val singleCount = 3 * vh * vw
                        val buf = ByteBuffer.allocateDirect(2 * singleCount * Float.SIZE_BYTES)
                            .order(ByteOrder.nativeOrder()).asFloatBuffer()
                        val probeArr = FloatArray(2 * singleCount) { i -> ((i % 23) - 11) * 0.07f }
                        buf.put(probeArr)
                        buf.rewind()
                        val shape2 = longArrayOf(2L, 3L, vh.toLong(), vw.toLong())
                        OnnxRuntimeSupport.verifySessionParityAgainstCpu(
                            env = env,
                            modelPath = modelFile.absolutePath,
                            gpuSession = sess,
                            extractVector = { s ->
                                val inN = s.inputNames.firstOrNull() ?: verifyIn
                                buf.rewind()
                                OnnxTensor.createTensor(env, buf, shape2).use { t ->
                                    s.run(mapOf(inN to t)).use { res ->
                                        val rows = extractBatchFloats(res.firstOrNull()?.value, expectedRows = 2)
                                            ?: return@use null
                                        fuseNormalizedPair(rows[0], rows[1])
                                    }
                                }
                            },
                            minCosine = 0.995f,
                            maxNormRelDiff = 0.03f
                        )
                    }
                )
                val firstIn = created.inputNames.firstOrNull() ?: "input"
                val info = created.inputInfo[firstIn]?.info as? TensorInfo
                val shape = info?.shape
                val h = shape?.getOrNull(2)?.toInt()?.takeIf { it >= 64 } ?: DEFAULT_INPUT_HEIGHT
                val w = shape?.getOrNull(3)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_WIDTH
                inputName = firstIn
                inputHeight = h
                inputWidth = w
                if (OnnxRuntimeSupport.isQnnHtpActiveFor(ASSET_NAME)) {
                    supportsBatch2 = true
                }
                session = created
            }.onFailure { err ->
                if (err is OutOfMemoryError) initAttempted = false
                Log.w(TAG, "Failed to initialize $ASSET_NAME: ${err.message}")
            }
            return session
        }
    }

    /**
     * Extracts a 512-dim L2-normalized OSNet body/outfit embedding from [bodyCrop] using
     * batch-2 horizontal-flip Test-Time Augmentation (orig + mirrored, with single-batch fallback)
     * so left-facing and right-facing candid shots of the same outfit match reliably.
     * When [personMaskWeights] is provided (`maskWidth * maskHeight`), background pixels outside
     * `< 0.25f` are blended toward the ImageNet mean `(0.485, 0.456, 0.406)` (0 after normalization)
     * so walls/trees/crowds do not contaminate clothing features.
     */
    fun extractBodyEmbedding(
        bodyCrop: Bitmap,
        personMaskWeights: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0
    ): FloatArray? = synchronized(inferenceLock) {
        if (bodyCrop.isRecycled || bodyCrop.width < 16 || bodyCrop.height < 16) return@synchronized null
        val ort = ensureSession() ?: return@synchronized null
        val w = inputWidth
        val h = inputHeight
        val scaled = if (bodyCrop.width == w && bodyCrop.height == h) {
            bodyCrop
        } else {
            val cachedBmp = reusableScaledBitmap?.takeIf { !it.isRecycled && it.width == w && it.height == h }
                ?: run {
                    reusableScaledBitmap?.recycle()
                    Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also {
                        reusableScaledBitmap = it
                        reusableScaledCanvas = Canvas(it)
                    }
                }
            reusableDstRect.set(0, 0, w, h)
            reusableScaledCanvas?.drawBitmap(bodyCrop, null, reusableDstRect, reusableScalePaint)
            cachedBmp
        }
        try {
            val plane = w * h
            val pixels = reusablePixels?.takeIf { it.size == plane }
                ?: IntArray(plane).also { reusablePixels = it }
            scaled.getPixels(pixels, 0, w, 0, 0, w, h)

            val singleSize = 3 * plane
            val qnnActive = isUsingQnnNpu
            val useFlipTta = qnnActive || supportsBatch2 != false
            val batch = if (useFlipTta) 2 else 1
            val bufSize = batch * singleSize
            val inputBuf = reusableInputBuffer?.takeIf { it.capacity() >= bufSize }
                ?: ByteBuffer.allocateDirect(2 * singleSize * 4)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()
                    .also { reusableInputBuffer = it }
            inputBuf.clear()
            inputBuf.limit(bufSize)

            val mask = personMaskWeights
            val hasValidMask = mask != null &&
                maskWidth >= 8 && maskHeight >= 8 &&
                mask.size >= maskWidth * maskHeight
            val inv255 = 1f / 255f
            val arr = reusableInputArr?.takeIf { it.size >= bufSize }
                ?: FloatArray(2 * singleSize).also { reusableInputArr = it }
            for (y in 0 until h) {
                val rowOff = y * w
                val my = if (hasValidMask) ((y * maskHeight) / h).coerceIn(0, maskHeight - 1) else 0
                val mRow = my * maskWidth
                for (x in 0 until w) {
                    val idx = rowOff + x
                    val alpha = if (hasValidMask) {
                        val mx = ((x * maskWidth) / w).coerceIn(0, maskWidth - 1)
                        val mw = mask[mRow + mx]
                        if (mw < 0.25f) 0f else mw.coerceIn(0f, 1f)
                    } else {
                        1f
                    }
                    val argb = pixels[idx]
                    val r = (((argb shr 16) and 0xFF) * inv255 - MEAN_R) * INV_STD_R * alpha
                    val g = (((argb shr 8) and 0xFF) * inv255 - MEAN_G) * INV_STD_G * alpha
                    val b = ((argb and 0xFF) * inv255 - MEAN_B) * INV_STD_B * alpha
                    arr[idx] = r
                    arr[idx + plane] = g
                    arr[idx + plane * 2] = b
                    if (useFlipTta) {
                        val flipIdx = rowOff + (w - 1 - x)
                        arr[singleSize + flipIdx] = r
                        arr[singleSize + flipIdx + plane] = g
                        arr[singleSize + flipIdx + plane * 2] = b
                    }
                }
            }
            inputBuf.put(arr, 0, bufSize)
            inputBuf.rewind()

            val env = OrtEnvironment.getEnvironment()
            if (useFlipTta) {
                val ttaResult = runCatching {
                    val shape2 = longArrayOf(2L, 3L, h.toLong(), w.toLong())
                    OnnxTensor.createTensor(env, inputBuf, shape2).use { tensor ->
                        ort.run(mapOf(inputName to tensor)).use { results ->
                            val rows = extractBatchFloats(results.firstOrNull()?.value, expectedRows = 2)
                                ?: return@use null
                            fuseNormalizedPair(rows[0], rows[1])
                        }
                    }
                }.getOrNull()
                if (ttaResult != null) {
                    supportsBatch2 = true
                    return@synchronized ttaResult
                }
                if (qnnActive) return@synchronized null
                supportsBatch2 = false
                inputBuf.clear()
                inputBuf.limit(singleSize)
                inputBuf.put(arr, 0, singleSize)
                inputBuf.rewind()
            }

            val tensorShape = longArrayOf(1L, 3L, h.toLong(), w.toLong())
            OnnxTensor.createTensor(env, inputBuf, tensorShape).use { tensor ->
                ort.run(mapOf(inputName to tensor)).use { results ->
                    val raw = extractFlatFloats(results.firstOrNull()?.value) ?: return@synchronized null
                    normalizeFiniteVector(raw)
                }
            }
        } catch (err: Exception) {
            Log.w(TAG, "OSNet inference failed: ${err.message}")
            null
        }
    }

    private fun normalizeFiniteVector(raw: FloatArray): FloatArray? {
        if (raw.size != OSNET_DIM) return null
        var sumSq = 0.0
        for (v in raw) {
            if (!v.isFinite()) return null
            sumSq += v.toDouble() * v.toDouble()
        }
        if (sumSq <= 1e-8) return null
        val invNorm = (1.0 / sqrt(sumSq)).toFloat()
        for (i in raw.indices) raw[i] *= invNorm
        return raw
    }

    private fun fuseNormalizedPair(a: FloatArray, b: FloatArray): FloatArray? {
        val na = normalizeFiniteVector(a) ?: return null
        val nb = normalizeFiniteVector(b) ?: return null
        val fused = FloatArray(OSNET_DIM) { i -> na[i] + nb[i] }
        return normalizeFiniteVector(fused)
    }

    private fun extractBatchFloats(value: Any?, expectedRows: Int): Array<FloatArray>? = when (value) {
        is Array<*> -> {
            if (value.size < expectedRows) null
            else {
                Array(expectedRows) { idx ->
                    value[idx] as? FloatArray ?: return null
                }
            }
        }
        is FloatArray -> {
            if (value.size < expectedRows * OSNET_DIM) null
            else Array(expectedRows) { r ->
                value.copyOfRange(r * OSNET_DIM, (r + 1) * OSNET_DIM)
            }
        }
        else -> null
    }

    private fun extractFlatFloats(value: Any?): FloatArray? = when (value) {
        is FloatArray -> value
        is Array<*> -> value.firstOrNull() as? FloatArray
        else -> null
    }

    fun releaseSession() {
        close()
    }

    fun close() {
        synchronized(inferenceLock) {
            runCatching { session?.close() }
            session = null
            OnnxRuntimeSupport.clearActiveModelKey(ASSET_NAME)
            reusablePixels = null
            reusableInputBuffer = null
            reusableInputArr = null
            reusableScaledBitmap?.recycle()
            reusableScaledBitmap = null
            reusableScaledCanvas = null
            supportsBatch2 = null
            initAttempted = false
        }
    }

    companion object {
        private const val TAG = "PersonBodyReIdEngine"
        internal const val ASSET_NAME = "osnet_ain_x1_0_msmt17.onnx"
        private const val MIN_MODEL_BYTES = 4_000_000L
        const val OSNET_DIM = 512
        const val DEFAULT_INPUT_HEIGHT = 256
        const val DEFAULT_INPUT_WIDTH = 128

        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f

        data class PixelRect(val left: Int, val top: Int, val right: Int, val bottom: Int) {
            val width: Int get() = right - left
            val height: Int get() = bottom - top
        }

        /**
         * Computes the optimal pixel crop for OSNet-AIN (`256x128` full-body MSMT17 framing):
         * prefers the YOLO11-seg [personBox] (with mild padding and a `2.65:1` height/width cap
         * anchored at the top so standing full-body shots keep crisp upper-body & leg detail),
         * falling back to the face-relative torso patch only when no person box is available.
         */
        internal fun computeFullBodyCropRect(
            imgW: Int,
            imgH: Int,
            personBox: PersonMemoryEngine.FaceBox? = null,
            faceLeftPx: Float = Float.NaN,
            faceTopPx: Float = Float.NaN,
            faceRightPx: Float = Float.NaN,
            faceBottomPx: Float = Float.NaN
        ): PixelRect? {
            if (imgW < 48 || imgH < 48) return null
            val faceW = if (faceLeftPx.isFinite() && faceRightPx.isFinite()) (faceRightPx - faceLeftPx).coerceAtLeast(0f) else 0f
            val faceH = if (faceTopPx.isFinite() && faceBottomPx.isFinite()) (faceBottomPx - faceTopPx).coerceAtLeast(0f) else 0f
            if (personBox != null && personBox.isValidBox) {
                val px0 = personBox.left * imgW
                val py0 = personBox.top * imgH
                val px1 = personBox.right * imgW
                val py1 = personBox.bottom * imgH
                val pw = px1 - px0
                val ph = py1 - py0
                val validAgainstFace = faceH <= 0f || (ph >= faceH * 1.75f && pw >= faceW * 1.10f)
                if (validAgainstFace && pw >= 32f && ph >= 44f) {
                    val padX = pw * 0.04f
                    val padY = ph * 0.02f
                    val x0 = (px0 - padX).toInt().coerceIn(0, imgW - 1)
                    val x1 = (px1 + padX).toInt().coerceIn(x0 + 1, imgW)
                    val y0 = (py0 - padY).toInt().coerceIn(0, imgH - 1)
                    val maxH = ((x1 - x0) * 2.65f).toInt().coerceAtLeast(48)
                    val y1 = (py1 + padY).toInt().coerceAtMost(y0 + maxH).coerceIn(y0 + 1, imgH)
                    if (x1 - x0 >= 32 && y1 - y0 >= 44) {
                        return PixelRect(x0, y0, x1, y1)
                    }
                }
            }
            if (faceW <= 0f || faceH <= 0f) return null
            val x0 = (faceLeftPx - faceW * 0.40f).toInt().coerceIn(0, imgW - 1)
            val x1 = (faceRightPx + faceW * 0.40f).toInt().coerceIn(x0 + 1, imgW)
            val y0 = (faceBottomPx + faceH * 0.12f).toInt().coerceIn(0, imgH - 1)
            val y1 = (faceBottomPx + faceH * 2.00f).toInt().coerceIn(y0 + 1, imgH)
            if (x1 - x0 < 32 || y1 - y0 < 40) return null
            if ((y1 - y0) < faceH * 0.70f || (x1 - x0) < faceW * 0.90f) return null
            return PixelRect(x0, y0, x1, y1)
        }

        /**
         * Computes a `~1.8x` head-and-shoulders pixel crop (hair, ears, glasses frame, beard
         * silhouette, and collar) for multi-day/vacation appearance corroboration when shirts change.
         */
        internal fun computeHeadAndShouldersCropRect(
            imgW: Int,
            imgH: Int,
            faceLeftPx: Float,
            faceTopPx: Float,
            faceRightPx: Float,
            faceBottomPx: Float
        ): PixelRect? {
            if (imgW < 64 || imgH < 64) return null
            val fw = faceRightPx - faceLeftPx
            val fh = faceBottomPx - faceTopPx
            if (fw < 20f || fh < 20f) return null
            val x0 = (faceLeftPx - fw * 0.45f).toInt().coerceIn(0, imgW - 1)
            val x1 = (faceRightPx + fw * 0.45f).toInt().coerceIn(x0 + 1, imgW)
            val y0 = (faceTopPx - fh * 0.50f).toInt().coerceIn(0, imgH - 1)
            val y1 = (faceBottomPx + fh * 0.45f).toInt().coerceIn(y0 + 1, imgH)
            if (x1 - x0 < 36 || y1 - y0 < 36) return null
            return PixelRect(x0, y0, x1, y1)
        }
    }
}
