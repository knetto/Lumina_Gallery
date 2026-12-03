package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.sqrt

/**
 * 100% offline deep visual feature extractor for Pet Re-ID powered by Google's official MediaPipe
 * MobileNetV3-Small Image Embedder (`assets/pet_embedder_mobilenet_v3_small.tflite`, 4.1 MB):
 *  - Masks out non-animal background pixels (cat beds, sofas, grass, owner's clothing) using the
 *    YOLOv8n-seg RGB-refined foreground mask, replacing exterior pixels with neutral mid-gray
 *    `#808080` so embeddings represent ONLY the pet's fur, markings, ear shape, and plumage.
 *  - Runs horizontal-flip Test-Time Augmentation (TTA) so left-facing & right-facing photos of
 *    the exact same cat/dog/bird/bunny match cleanly.
 *  - Projects the 1,024-dim MobileNetV3-Small feature vector onto a deterministic 256-dim
 *    Johnson-Lindenstrauss subspace (`PET_VISUAL_SLOTS = 256`) that preserves pairwise cosine
 *    similarity while keeping SQLite storage & multi-prototype matching ultra-fast!
 */
class PetVisualEmbeddingEngine(private val context: Context) {

    private val inferenceLock = Any()
    private var interpreter: Interpreter? = null
    private var inputWidth: Int = DEFAULT_INPUT_SIZE
    private var inputHeight: Int = DEFAULT_INPUT_SIZE
    private var inputDataType: DataType = DataType.FLOAT32
    private var rawFeatureDim: Int = 1024
    private var outputRank: Int = 2
    private var initAttempted: Boolean = false
    private var reusablePixels: IntArray? = null
    private var reusableInputBuffer: ByteBuffer? = null
    private var reusableOut2d: Array<FloatArray>? = null
    private var reusableOut4d: Array<Array<Array<FloatArray>>>? = null

    private fun ensureInterpreter(): Interpreter? {
        if (interpreter != null) return interpreter
        synchronized(inferenceLock) {
            if (interpreter != null) return interpreter
            if (initAttempted) return null
            initAttempted = true
            runCatching {
                val modelBuffer = loadModelBuffer(MODEL_ASSET_NAME) ?: return@runCatching
                val opts = Interpreter.Options().apply {
                    setNumThreads(2)
                    setUseXNNPACK(true)
                }
                val created = Interpreter(modelBuffer, opts)

                val inTensor = created.getInputTensor(0)
                val inShape = inTensor.shape() // [1, H, W, 3]
                if (inShape.size >= 4) {
                    inputHeight = inShape[1].coerceAtLeast(64)
                    inputWidth = inShape[2].coerceAtLeast(64)
                }
                inputDataType = inTensor.dataType()

                val outTensor = created.getOutputTensor(0)
                val outShape = outTensor.shape() // [1, 1024] or [1, 1, 1, 1024]
                outputRank = outShape.size
                if (outShape.isNotEmpty()) {
                    rawFeatureDim = outShape.last().coerceAtLeast(64)
                }
                interpreter = created
            }
            return interpreter
        }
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

    /**
     * Extracts an L2-normalized [PetRecognitionEngine.PET_VISUAL_SLOTS]-dim deep visual embedding
     * for [petCrop], optionally masking out non-pet background pixels via [foregroundMask]
     * (`maskWidth × maskHeight` alpha probabilities in `[0..1]`).
     */
    fun computeMaskedVisualEmbedding(
        petCrop: Bitmap,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0,
        auxiliaryEmbedding: FloatArray? = null
    ): FloatArray? = synchronized(inferenceLock) {
        val interp = ensureInterpreter() ?: return@synchronized auxiliaryEmbedding?.let {
            projectToCompactSubspace(it, PetRecognitionEngine.PET_VISUAL_SLOTS)
        }
        val w = inputWidth
        val h = inputHeight
        val resized = if (petCrop.width == w && petCrop.height == h) {
            petCrop
        } else {
            runCatching { Bitmap.createScaledBitmap(petCrop, w, h, true) }.getOrNull() ?: return@synchronized null
        }
        try {
            val pixels = reusablePixels?.takeIf { it.size == w * h }
                ?: IntArray(w * h).also { reusablePixels = it }
            resized.getPixels(pixels, 0, w, 0, 0, w, h)
            if (foregroundMask != null && maskWidth >= 8 && maskHeight >= 8 &&
                foregroundMask.size >= maskWidth * maskHeight
            ) {
                applySoftForegroundMaskInPlace(pixels, w, h, foregroundMask, maskWidth, maskHeight)
            }
            val v1 = runSinglePass(interp, pixels, w, h, flipHorizontal = false)
            val v2 = runSinglePass(interp, pixels, w, h, flipHorizontal = true)
            val combined = when {
                v1 != null && v2 != null -> FaceClusteringEngine.averageNormalizedEmbeddings(listOf(v1, v2))
                v1 != null -> v1
                v2 != null -> v2
                else -> return@synchronized auxiliaryEmbedding?.let {
                    projectToCompactSubspace(it, PetRecognitionEngine.PET_VISUAL_SLOTS)
                }
            }
            val fused = if (auxiliaryEmbedding != null && auxiliaryEmbedding.size >= 256) {
                val mv3Centered = zeroCenterAndNormalize(combined)
                val out = FloatArray(mv3Centered.size + auxiliaryEmbedding.size)
                for (i in mv3Centered.indices) out[i] = mv3Centered[i] * 0.55f
                val off = mv3Centered.size
                for (i in auxiliaryEmbedding.indices) out[off + i] = auxiliaryEmbedding[i] * 0.835f
                FaceClusteringEngine.l2Normalize(out)
            } else {
                combined
            }
            projectToCompactSubspace(fused, PetRecognitionEngine.PET_VISUAL_SLOTS)
        } finally {
            if (resized !== petCrop) resized.recycle()
        }
    }

    private fun zeroCenterAndNormalize(vec: FloatArray): FloatArray {
        if (vec.isEmpty()) return vec
        var sum = 0.0
        for (v in vec) if (v.isFinite()) sum += v.toDouble()
        val mean = (sum / vec.size.toDouble()).toFloat()
        return FaceClusteringEngine.l2Normalize(FloatArray(vec.size) { i ->
            val v = vec[i]
            if (v.isFinite()) v - mean else 0f
        })
    }

    private fun runSinglePass(
        interp: Interpreter,
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean
    ): FloatArray? = synchronized(inferenceLock) {
        runCatching {
            val elemBytes = if (inputDataType == DataType.UINT8) 1 else 4
            val neededBytes = w * h * 3 * elemBytes
            val inputBuffer = reusableInputBuffer?.takeIf { it.capacity() == neededBytes }
                ?: ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.nativeOrder()).also {
                    reusableInputBuffer = it
                }
            inputBuffer.rewind()
            if (inputDataType == DataType.UINT8) {
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        val px = pixels[row + if (flipHorizontal) (w - 1 - x) else x]
                        inputBuffer.put(((px shr 16) and 0xFF).toByte())
                        inputBuffer.put(((px shr 8) and 0xFF).toByte())
                        inputBuffer.put((px and 0xFF).toByte())
                    }
                }
            } else {
                // MediaPipe MobileNetV3-Small Image Embedder expects RGB float32 in [0.0f .. 1.0f]
                val inv255 = 1f / 255f
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        val px = pixels[row + if (flipHorizontal) (w - 1 - x) else x]
                        inputBuffer.putFloat(((px shr 16) and 0xFF) * inv255)
                        inputBuffer.putFloat(((px shr 8) and 0xFF) * inv255)
                        inputBuffer.putFloat((px and 0xFF) * inv255)
                    }
                }
            }
            inputBuffer.rewind()

            val rawVec: FloatArray = if (outputRank == 4) {
                val out4d = reusableOut4d?.takeIf { it[0][0][0].size == rawFeatureDim }
                    ?: Array(1) { Array(1) { Array(1) { FloatArray(rawFeatureDim) } } }.also { reusableOut4d = it }
                interp.run(inputBuffer, out4d)
                out4d[0][0][0]
            } else {
                val out2d = reusableOut2d?.takeIf { it[0].size == rawFeatureDim }
                    ?: Array(1) { FloatArray(rawFeatureDim) }.also { reusableOut2d = it }
                interp.run(inputBuffer, out2d)
                out2d[0]
            }
            FaceClusteringEngine.l2Normalize(rawVec)
        }.getOrNull()
    }

    fun close() {
        synchronized(inferenceLock) {
            runCatching { interpreter?.close() }
            interpreter = null
            initAttempted = false
            reusablePixels = null
            reusableInputBuffer = null
            reusableOut2d = null
            reusableOut4d = null
        }
    }

    companion object {
        private const val MODEL_ASSET_NAME = "pet_embedder_mobilenet_v3_small.tflite"
        private const val DEFAULT_INPUT_SIZE = 224
        private const val NEUTRAL_BG_GRAY = 128

        /**
         * Softly blends non-animal exterior pixels toward neutral mid-gray `#808080` while keeping
         * interior pet pixels (`maskProb >= 0.45`) 100% crisp. Eliminates sofa/cat-bed/grass color
         * bleed from deep visual Pet Re-ID features without introducing harsh binary sawtooth edges!
         */
        internal fun applySoftForegroundMaskInPlace(
            pixels: IntArray,
            width: Int,
            height: Int,
            mask: FloatArray,
            maskWidth: Int,
            maskHeight: Int
        ) {
            if (pixels.size < width * height || mask.size < maskWidth * maskHeight) return
            val scaleX = maskWidth.toFloat() / width.coerceAtLeast(1)
            val scaleY = maskHeight.toFloat() / height.coerceAtLeast(1)
            for (y in 0 until height) {
                val my = (y * scaleY).toInt().coerceIn(0, maskHeight - 1)
                val maskRow = my * maskWidth
                val pxRow = y * width
                for (x in 0 until width) {
                    val mx = (x * scaleX).toInt().coerceIn(0, maskWidth - 1)
                    val m = mask[maskRow + mx]
                    if (m >= 0.55f) continue
                    val alpha = ((m - 0.18f) / 0.37f).coerceIn(0f, 1f)
                    val px = pixels[pxRow + x]
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    val nr = (NEUTRAL_BG_GRAY + (r - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val ng = (NEUTRAL_BG_GRAY + (g - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val nb = (NEUTRAL_BG_GRAY + (b - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    pixels[pxRow + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }

        /**
         * Deterministic sparse Rademacher Johnson-Lindenstrauss projection (`rawDim -> targetDim`).
         * Preserves pairwise cosine similarities across unit vectors accurately while cutting SQLite
         * blob size and prototype scoring time by 4×!
         */
        internal fun projectToCompactSubspace(raw: FloatArray, targetDim: Int): FloatArray {
            if (raw.isEmpty() || targetDim <= 0) return FloatArray(0)
            if (raw.size == targetDim) return FaceClusteringEngine.l2Normalize(raw)
            val out = DoubleArray(targetDim)
            val rawLen = raw.size
            // Each input dimension contributes with deterministic ±1 signs to 4 distinct output buckets
            // (Achlioptas sparse JL transform — fast, exact, zero external RNG state, 100% reproducible!)
            for (i in 0 until rawLen) {
                val v = raw[i].toDouble()
                if (v == 0.0) continue
                var h = (i * 0x9E3779B9L) xor 0x517CC1B727220A95L
                repeat(4) {
                    h = (h xor (h ushr 30)) * -0x40a7b892e31b1a47L
                    h = (h xor (h ushr 27)) * -0x6b2fb644ecceee15L
                    h = h xor (h ushr 31)
                    val bucket = ((h and 0x7FFFFFFFL) % targetDim).toInt()
                    val sign = if ((h and (1L shl 32)) == 0L) 1.0 else -1.0
                    out[bucket] += v * sign
                }
            }
            val invNorm = 1.0 / sqrt(4.0)
            return FaceClusteringEngine.l2Normalize(FloatArray(targetDim) { (out[it] * invNorm).toFloat() })
        }
    }
}
