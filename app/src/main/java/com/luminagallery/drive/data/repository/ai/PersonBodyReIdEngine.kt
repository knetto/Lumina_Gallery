package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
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

    val isAvailable: Boolean
        get() = AiModelStorage.hasModel(context, ASSET_NAME, minBytes = MIN_MODEL_BYTES)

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
                    minimizeMemory = true,
                    enableWebGpu = true,
                    context = context,
                    modelKey = ASSET_NAME,
                    gpuVerifier = { sess ->
                        val verifyIn = sess.inputNames.firstOrNull() ?: "crops"
                        val inInfo = sess.inputInfo[verifyIn]?.info as? TensorInfo
                        val shape = inInfo?.shape
                        val vh = shape?.getOrNull(2)?.toInt()?.takeIf { it >= 64 } ?: DEFAULT_INPUT_HEIGHT
                        val vw = shape?.getOrNull(3)?.toInt()?.takeIf { it >= 32 } ?: DEFAULT_INPUT_WIDTH
                        val count = 3 * vh * vw
                        val buf = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                            .order(ByteOrder.nativeOrder()).asFloatBuffer()
                        for (i in 0 until count) buf.put((i % 23 - 11) * 0.07f)
                        buf.rewind()
                        OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, vh.toLong(), vw.toLong())).use { t ->
                            sess.run(mapOf(verifyIn to t)).use { res ->
                                val raw = extractFlatFloats(res.firstOrNull()?.value) ?: return@use false
                                if (raw.size != OSNET_DIM) return@use false
                                var sumSq = 0.0
                                for (v in raw) {
                                    if (!v.isFinite()) return@use false
                                    sumSq += v.toDouble() * v.toDouble()
                                }
                                sqrt(sumSq) > 0.5
                            }
                        }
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
                session = created
            }.onFailure { err ->
                Log.w(TAG, "Failed to initialize $ASSET_NAME: ${err.message}")
            }
            return session
        }
    }

    /**
     * Extracts a 512-dim L2-normalized OSNet body/outfit embedding from [bodyCrop].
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
            runCatching { Bitmap.createScaledBitmap(bodyCrop, w, h, true) }.getOrNull()
                ?: return@synchronized null
        }
        try {
            val plane = w * h
            val pixels = reusablePixels?.takeIf { it.size == plane }
                ?: IntArray(plane).also { reusablePixels = it }
            scaled.getPixels(pixels, 0, w, 0, 0, w, h)

            val bufSize = 3 * plane
            val inputBuf = reusableInputBuffer?.takeIf { it.capacity() == bufSize }
                ?: ByteBuffer.allocateDirect(bufSize * 4)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()
                    .also { reusableInputBuffer = it }
            inputBuf.clear()

            val mask = personMaskWeights
            val hasValidMask = mask != null &&
                maskWidth >= 8 && maskHeight >= 8 &&
                mask.size >= maskWidth * maskHeight
            val inv255 = 1f / 255f
            val arr = reusableInputArr?.takeIf { it.size == bufSize }
                ?: FloatArray(bufSize).also { reusableInputArr = it }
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
                    val r = ((argb shr 16) and 0xFF) * inv255
                    val g = ((argb shr 8) and 0xFF) * inv255
                    val b = (argb and 0xFF) * inv255
                    arr[idx] = ((r - MEAN_R) * INV_STD_R) * alpha
                    arr[idx + plane] = ((g - MEAN_G) * INV_STD_G) * alpha
                    arr[idx + plane * 2] = ((b - MEAN_B) * INV_STD_B) * alpha
                }
            }
            inputBuf.put(arr)
            inputBuf.rewind()

            val env = OrtEnvironment.getEnvironment()
            val tensorShape = longArrayOf(1L, 3L, h.toLong(), w.toLong())
            OnnxTensor.createTensor(env, inputBuf, tensorShape).use { tensor ->
                ort.run(mapOf(inputName to tensor)).use { results ->
                    val raw = extractFlatFloats(results.firstOrNull()?.value) ?: return@synchronized null
                    if (raw.size != OSNET_DIM) return@synchronized null
                    var sumSq = 0.0
                    for (v in raw) {
                        if (!v.isFinite()) return@synchronized null
                        sumSq += v.toDouble() * v.toDouble()
                    }
                    if (sumSq <= 1e-8) return@synchronized null
                    val invNorm = (1.0 / sqrt(sumSq)).toFloat()
                    for (i in raw.indices) raw[i] *= invNorm
                    raw
                }
            }
        } catch (err: Exception) {
            Log.w(TAG, "OSNet inference failed: ${err.message}")
            null
        } finally {
            if (scaled !== bodyCrop) scaled.recycle()
        }
    }

    private fun extractFlatFloats(value: Any?): FloatArray? = when (value) {
        is FloatArray -> value.copyOf()
        is Array<*> -> {
            val first = value.firstOrNull()
            if (first is FloatArray) first.copyOf() else null
        }
        else -> null
    }

    fun releaseSession() {
        close()
    }

    fun close() {
        synchronized(inferenceLock) {
            runCatching { session?.close() }
            session = null
            reusablePixels = null
            reusableInputBuffer = null
            reusableInputArr = null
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
    }
}
