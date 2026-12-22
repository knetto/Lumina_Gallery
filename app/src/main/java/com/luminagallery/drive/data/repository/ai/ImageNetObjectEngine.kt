package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import com.qualcomm.qti.QnnDelegate
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * 100% offline 1,000-class ImageNet object & species classifier powered by Google's
 * EfficientNet-Lite2 (`int8`, 6.8 MB) on LiteRT:
 *  - Recognizes specific animals & objects that ML Kit's 400-class base model misses
 *    (macaw / African grey / cockatoo / lorikeet -> Parrot, 120 dog breeds, owls, flamingos,
 *    pizza, espresso, sports cars, guitars, laptops, sunglasses, etc.).
 *  - Doubles as an ultra-accurate non-human verifier on candidate face crops so parrots, dogs,
 *    cats, plush toys, and statues never leak into the People section!
 */
class ImageNetObjectEngine(private val context: Context) {

    private val inferenceLock = Any()
    private var interpreter: Interpreter? = null
    private var qnnDelegate: QnnDelegate? = null
    private var labels: List<String> = emptyList()

    val isUsingQnnNpu: Boolean
        get() = qnnDelegate != null
    private var inputWidth: Int = DEFAULT_INPUT_SIZE
    private var inputHeight: Int = DEFAULT_INPUT_SIZE
    private var inputDataType: DataType = DataType.UINT8
    private var inputScale: Float = 1f / 128f
    private var inputZeroPoint: Int = 128
    private var outputDataType: DataType = DataType.UINT8
    private var outputCount: Int = 1000
    private var outputScale: Float = 1f / 256f
    private var outputZeroPoint: Int = 0
    private var featureOutputIndex: Int = -1
    private var featureOutputDataType: DataType = DataType.INT8
    private var featureOutputCount: Int = 0
    private var featureOutputScale: Float = 1f
    private var featureOutputZeroPoint: Int = 0
    private var initAttempted: Boolean = false
    private var inputInt8Lut: ByteArray? = null
    private var reusablePixels: IntArray? = null
    private var reusableInputByteArr: ByteArray? = null
    private var reusableInputFloatArr: FloatArray? = null
    private var reusableInputBuffer: ByteBuffer? = null
    private var reusablePrepBitmap: Bitmap? = null
    private var reusablePrepCanvas: Canvas? = null
    private val reusablePrepPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val reusablePrepMatrix = Matrix()
    private val reusablePrepDstRect = android.graphics.Rect()
    private var reusableProbU8: Array<ByteArray>? = null
    private var reusableProbF32: Array<FloatArray>? = null
    private var reusableFeatI8: Array<ByteArray>? = null
    private var reusableFeatF32: Array<FloatArray>? = null

    private fun ensureInitialized(): Boolean {
        if (interpreter != null && labels.isNotEmpty()) return true
        synchronized(inferenceLock) {
            if (interpreter != null && labels.isNotEmpty()) return true
            if (initAttempted) return false
            initAttempted = true
            runCatching {
                labels = context.assets.open(LABELS_ASSET_NAME)
                    .bufferedReader(Charsets.UTF_8)
                    .useLines { seq -> seq.map { it.trim() }.filter { it.isNotEmpty() }.toList() }
                if (labels.isEmpty()) return@runCatching

                val modelBuffer = loadModelBuffer(MODEL_ASSET_NAME) ?: return@runCatching
                val verified = QnnLiteRtSupport.createInterpreterWithQnnFallback(
                    context = context,
                    modelBuffer = modelBuffer,
                    modelKey = MODEL_ASSET_NAME,
                    modelSizeBytes = modelBuffer.capacity().toLong(),
                    quantizedInt8 = true,
                    cpuFallbackThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                    probeOutputVector = { interp -> probeEfficientNetOutput(interp) }
                )
                val created = verified.interpreter
                qnnDelegate = verified.qnnDelegate

                val inTensor = created.getInputTensor(0)
                val inShape = inTensor.shape() // [1, H, W, 3]
                if (inShape.size >= 4) {
                    inputHeight = inShape[1].coerceAtLeast(64)
                    inputWidth = inShape[2].coerceAtLeast(64)
                }
                inputDataType = inTensor.dataType()
                val inQ = inTensor.quantizationParams()
                if (inQ.scale > 0f) {
                    inputScale = inQ.scale
                    inputZeroPoint = inQ.zeroPoint
                }
                if (inputDataType == DataType.INT8) {
                    val invScale = if (inputScale > 0f) 1f / inputScale else 128f
                    inputInt8Lut = ByteArray(256) { ch ->
                        val norm = (ch - 127.5f) / 128.0f
                        (norm * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte()
                    }
                } else {
                    inputInt8Lut = null
                }

                val outTensor = created.getOutputTensor(0)
                val outShape = outTensor.shape()
                if (outShape.isNotEmpty()) {
                    outputCount = outShape.last().coerceAtLeast(1)
                }
                outputDataType = outTensor.dataType()
                val outQ = outTensor.quantizationParams()
                if (outQ.scale > 0f) {
                    outputScale = outQ.scale
                    outputZeroPoint = outQ.zeroPoint
                }
                featureOutputIndex = -1
                featureOutputCount = 0
                if (created.outputTensorCount >= 2) {
                    val featTensor = created.getOutputTensor(1)
                    val fShape = featTensor.shape()
                    val fDim = fShape.lastOrNull() ?: 0
                    if (fDim >= 256) {
                        featureOutputIndex = 1
                        featureOutputCount = fDim
                        featureOutputDataType = featTensor.dataType()
                        val fQ = featTensor.quantizationParams()
                        featureOutputScale = if (fQ.scale > 0f) fQ.scale else 1f
                        featureOutputZeroPoint = fQ.zeroPoint
                    }
                }
                interpreter = created
            }
            return interpreter != null && labels.isNotEmpty()
        }
    }

    private fun probeEfficientNetOutput(interp: Interpreter): FloatArray? {
        val inT = interp.getInputTensor(0)
        val inBytes = inT.numBytes()
        if (inBytes <= 0) return null
        val inBuf = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder())
        when (inT.dataType()) {
            DataType.INT8, DataType.UINT8 -> {
                for (i in 0 until inBytes) inBuf.put((((i * 29) % 200) - 100).toByte())
            }
            DataType.FLOAT32 -> {
                val n = inBytes / 4
                for (i in 0 until n) inBuf.putFloat(((i % 23) - 11) * 0.05f)
            }
            else -> return null
        }
        inBuf.rewind()
        val outT = interp.getOutputTensor(0)
        val outBuf = ByteBuffer.allocateDirect(outT.numBytes()).order(ByteOrder.nativeOrder())
        interp.run(inBuf, outBuf)
        outBuf.rewind()
        val q = outT.quantizationParams()
        val sc = if (q.scale > 0f) q.scale else 1f
        val zp = q.zeroPoint
        return when (outT.dataType()) {
            DataType.UINT8 -> FloatArray(outT.numBytes()) { i -> ((outBuf.get(i).toInt() and 0xFF) - zp) * sc }
            DataType.INT8 -> FloatArray(outT.numBytes()) { i -> (outBuf.get(i).toInt() - zp) * sc }
            DataType.FLOAT32 -> FloatArray(outT.numBytes() / 4) { i -> outBuf.getFloat(i * 4) }
            else -> null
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
     * Full 1000-class softmax for [bitmap], or null if the model is unavailable.
     * Pass [preserveFullFrame] = `true` for localized pet crops so rectangular lying cats & dogs
     * use aspect-preserving neutral padding instead of center-cropping off heads & tails!
     */
    fun classifyProbabilities(bitmap: Bitmap, preserveFullFrame: Boolean = false): FloatArray? {
        return synchronized(inferenceLock) {
            if (!ensureInitialized()) return@synchronized null
            val interp = interpreter ?: return@synchronized null
            runCatching {
                val w = inputWidth
                val h = inputHeight
                val prepared = if (preserveFullFrame) {
                    letterboxScale(bitmap, w, h)
                } else {
                    centerCropScale(bitmap, w, h)
                }
                val total = w * h
                val pixels = reusablePixels?.takeIf { it.size == total }
                    ?: IntArray(total).also { reusablePixels = it }
                prepared.getPixels(pixels, 0, w, 0, 0, w, h)
                runAndDequantize(interp, buildInputBuffer(pixels, w, h))
            }.getOrNull()
        }
    }

    /**
     * Top [topK] `(label, probability)` pairs from a softmax produced by [classifyProbabilities].
     * With [excludeAnimals] every animal class is skipped (animals are labelled through
     * [AnimalTaxonomy] group masses instead of single, easily-confused breed names).
     */
    fun topLabels(
        probs: FloatArray,
        topK: Int = 5,
        minConfidence: Float = 0.22f,
        excludeAnimals: Boolean = false
    ): List<Pair<String, Float>> {
        if (labels.isEmpty()) return emptyList()
        val limit = minOf(probs.size, labels.size)
        val scored = ArrayList<Pair<String, Float>>(topK * 2)
        for (i in 0 until limit) {
            val p = probs[i]
            if (p < minConfidence) continue
            if (excludeAnimals && AnimalTaxonomy.groupOf(i) != null) continue
            scored.add(labels[i] to p)
        }
        scored.sortByDescending { it.second }
        return if (scored.size > topK) scored.subList(0, topK).toList() else scored
    }

    /** Raw ImageNet label for a class index (e.g. `"macaque"`), or null. */
    fun labelAt(index: Int): String? = labels.getOrNull(index)

    /**
     * Classifies [bitmap] using center-crop scaling (zero aspect distortion) and returns the top
     * [topK] `(rawImageNetLabel, probability)` pairs meeting [minConfidence].
     */
    fun classify(
        bitmap: Bitmap,
        topK: Int = 5,
        minConfidence: Float = 0.22f
    ): List<Pair<String, Float>> {
        return synchronized(inferenceLock) {
            if (!ensureInitialized()) return@synchronized emptyList()
            val interp = interpreter ?: return@synchronized emptyList()
            runCatching {
                val w = inputWidth
                val h = inputHeight
                val prepared = centerCropScale(bitmap, w, h)
                val total = w * h
                val pixels = reusablePixels?.takeIf { it.size == total }
                    ?: IntArray(total).also { reusablePixels = it }
                prepared.getPixels(pixels, 0, w, 0, 0, w, h)

                val inputBuffer = buildInputBuffer(pixels, w, h)
                val probs = runAndDequantize(interp, inputBuffer)

                val limit = minOf(probs.size, labels.size)
                val scored = ArrayList<Pair<String, Float>>(topK * 2)
                for (i in 0 until limit) {
                    val p = probs[i]
                    if (p >= minConfidence) {
                        scored.add(labels[i] to p)
                    }
                }
                scored.sortByDescending { it.second }
                if (scored.size > topK) scored.subList(0, topK).toList() else scored
            }.getOrDefault(emptyList())
        }
    }

    private fun obtainReusablePrepBitmap(targetW: Int, targetH: Int): Pair<Bitmap, Canvas> {
        val existing = reusablePrepBitmap
        val canvas = reusablePrepCanvas
        if (existing != null && !existing.isRecycled && existing.width == targetW && existing.height == targetH && canvas != null) {
            return existing to canvas
        }
        existing?.recycle()
        val bmp = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        reusablePrepBitmap = bmp
        reusablePrepCanvas = c
        return bmp to c
    }

    private fun centerCropScale(src: Bitmap, targetW: Int, targetH: Int): Bitmap {
        if (src.width == targetW && src.height == targetH) return src
        val (out, canvas) = obtainReusablePrepBitmap(targetW, targetH)
        val scale = max(targetW.toFloat() / src.width.coerceAtLeast(1), targetH.toFloat() / src.height.coerceAtLeast(1))
        val dx = (targetW - src.width * scale) * 0.5f
        val dy = (targetH - src.height * scale) * 0.5f
        reusablePrepMatrix.reset()
        reusablePrepMatrix.setScale(scale, scale)
        reusablePrepMatrix.postTranslate(dx, dy)
        canvas.drawBitmap(src, reusablePrepMatrix, reusablePrepPaint)
        return out
    }

    private fun letterboxScale(src: Bitmap, targetW: Int, targetH: Int): Bitmap {
        if (src.width == targetW && src.height == targetH) return src
        val sw = src.width.coerceAtLeast(1).toFloat()
        val sh = src.height.coerceAtLeast(1).toFloat()
        val (out, canvas) = obtainReusablePrepBitmap(targetW, targetH)
        if (max(sw / sh, sh / sw) <= 1.15f) {
            reusablePrepDstRect.set(0, 0, targetW, targetH)
            canvas.drawBitmap(src, null, reusablePrepDstRect, reusablePrepPaint)
            return out
        }
        canvas.drawColor(android.graphics.Color.rgb(128, 128, 128))
        val scale = minOf(targetW.toFloat() / sw, targetH.toFloat() / sh)
        val dw = sw * scale
        val dh = sh * scale
        val dx = (targetW - dw) * 0.5f
        val dy = (targetH - dh) * 0.5f
        reusablePrepMatrix.reset()
        reusablePrepMatrix.setScale(scale, scale)
        reusablePrepMatrix.postTranslate(dx, dy)
        canvas.drawBitmap(src, reusablePrepMatrix, reusablePrepPaint)
        return out
    }

    /**
     * Extracts a background-free, horizontal-flip TTA normalized 1,280-dim visual embedding from
     * EfficientNet-Lite2's penultimate pooled representation (`Squeeze1`), using signed square-root
     * power normalization + zero-centering to eliminate ReLU6 positive bias for fine-grained Pet Re-ID.
     */
    fun computeMaskedVisualEmbedding(
        petCrop: Bitmap,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0
    ): FloatArray? = synchronized(inferenceLock) {
        if (!ensureInitialized() || featureOutputIndex < 0 || featureOutputCount < 256) return@synchronized null
        val interp = interpreter ?: return@synchronized null
        val w = inputWidth
        val h = inputHeight
        val resized = if (petCrop.width == w && petCrop.height == h) {
            petCrop
        } else {
            val (out, canvas) = obtainReusablePrepBitmap(w, h)
            reusablePrepDstRect.set(0, 0, w, h)
            canvas.drawBitmap(petCrop, null, reusablePrepDstRect, reusablePrepPaint)
            out
        }
        val total = w * h
        val pixels = reusablePixels?.takeIf { it.size == total }
            ?: IntArray(total).also { reusablePixels = it }
        resized.getPixels(pixels, 0, w, 0, 0, w, h)
        if (foregroundMask != null && maskWidth >= 8 && maskHeight >= 8 &&
            foregroundMask.size >= maskWidth * maskHeight
        ) {
            PetVisualEmbeddingEngine.applySoftForegroundMaskInPlace(
                pixels, w, h, foregroundMask, maskWidth, maskHeight
            )
        }
        val v1 = runFeaturePass(interp, pixels, w, h, flipHorizontal = false) ?: return@synchronized null
        val v2 = runFeaturePass(interp, pixels, w, h, flipHorizontal = true)
        val avg = if (v2 != null && v2.size == v1.size) {
            FloatArray(v1.size) { i -> 0.5f * (v1[i] + v2[i]) }
        } else {
            v1
        }
        normalizePenultimateEmbedding(avg)
    }

    private fun runFeaturePass(
        interp: Interpreter,
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean
    ): FloatArray? = runCatching {
        val inputBuf = buildInputBuffer(pixels, w, h, flipHorizontal)
        runRawOutputs(interp, inputBuf, includeFeatures = true).second
    }.getOrNull()

    private fun buildInputBuffer(
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean = false
    ): ByteBuffer {
        val elemBytes = if (inputDataType == DataType.FLOAT32) 4 else 1
        val numElems = w * h * 3
        val neededBytes = numElems * elemBytes
        val buf = reusableInputBuffer?.takeIf { it.capacity() == neededBytes }
            ?: ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.nativeOrder()).also {
                reusableInputBuffer = it
            }
        buf.clear()
        when (inputDataType) {
            DataType.UINT8 -> {
                val arr = reusableInputByteArr?.takeIf { it.size == numElems }
                    ?: ByteArray(numElems).also { reusableInputByteArr = it }
                var outIdx = 0
                for (y in 0 until h) {
                    val row = y * w
                    if (flipHorizontal) {
                        for (x in w - 1 downTo 0) {
                            val px = pixels[row + x]
                            arr[outIdx++] = ((px shr 16) and 0xFF).toByte()
                            arr[outIdx++] = ((px shr 8) and 0xFF).toByte()
                            arr[outIdx++] = (px and 0xFF).toByte()
                        }
                    } else {
                        for (x in 0 until w) {
                            val px = pixels[row + x]
                            arr[outIdx++] = ((px shr 16) and 0xFF).toByte()
                            arr[outIdx++] = ((px shr 8) and 0xFF).toByte()
                            arr[outIdx++] = (px and 0xFF).toByte()
                        }
                    }
                }
                buf.put(arr, 0, numElems)
            }
            DataType.INT8 -> {
                val arr = reusableInputByteArr?.takeIf { it.size == numElems }
                    ?: ByteArray(numElems).also { reusableInputByteArr = it }
                val lut = inputInt8Lut ?: run {
                    val invScale = if (inputScale > 0f) 1f / inputScale else 128f
                    ByteArray(256) { ch ->
                        val norm = (ch - 127.5f) / 128.0f
                        (norm * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte()
                    }.also { inputInt8Lut = it }
                }
                var outIdx = 0
                for (y in 0 until h) {
                    val row = y * w
                    if (flipHorizontal) {
                        for (x in w - 1 downTo 0) {
                            val px = pixels[row + x]
                            arr[outIdx++] = lut[(px ushr 16) and 0xFF]
                            arr[outIdx++] = lut[(px ushr 8) and 0xFF]
                            arr[outIdx++] = lut[px and 0xFF]
                        }
                    } else {
                        for (x in 0 until w) {
                            val px = pixels[row + x]
                            arr[outIdx++] = lut[(px ushr 16) and 0xFF]
                            arr[outIdx++] = lut[(px ushr 8) and 0xFF]
                            arr[outIdx++] = lut[px and 0xFF]
                        }
                    }
                }
                buf.put(arr, 0, numElems)
            }
            else -> {
                val arr = reusableInputFloatArr?.takeIf { it.size == numElems }
                    ?: FloatArray(numElems).also { reusableInputFloatArr = it }
                val inv128 = 1f / 128.0f
                var outIdx = 0
                for (y in 0 until h) {
                    val row = y * w
                    if (flipHorizontal) {
                        for (x in w - 1 downTo 0) {
                            val px = pixels[row + x]
                            arr[outIdx++] = (((px shr 16) and 0xFF) - 127.5f) * inv128
                            arr[outIdx++] = (((px shr 8) and 0xFF) - 127.5f) * inv128
                            arr[outIdx++] = ((px and 0xFF) - 127.5f) * inv128
                        }
                    } else {
                        for (x in 0 until w) {
                            val px = pixels[row + x]
                            arr[outIdx++] = (((px shr 16) and 0xFF) - 127.5f) * inv128
                            arr[outIdx++] = (((px shr 8) and 0xFF) - 127.5f) * inv128
                            arr[outIdx++] = ((px and 0xFF) - 127.5f) * inv128
                        }
                    }
                }
                buf.asFloatBuffer().put(arr, 0, numElems)
            }
        }
        buf.rewind()
        return buf
    }

    private fun runRawOutputs(
        interp: Interpreter,
        inputBuffer: ByteBuffer,
        includeFeatures: Boolean = false
    ): Pair<FloatArray, FloatArray?> {
        val probObj: Any = when (outputDataType) {
            DataType.UINT8, DataType.INT8 -> reusableProbU8?.takeIf { it[0].size == outputCount }
                ?: Array(1) { ByteArray(outputCount) }.also { reusableProbU8 = it }
            else -> reusableProbF32?.takeIf { it[0].size == outputCount }
                ?: Array(1) { FloatArray(outputCount) }.also { reusableProbF32 = it }
        }
        val featObj: Any? = if (includeFeatures && featureOutputIndex >= 0 && featureOutputCount > 0) {
            when (featureOutputDataType) {
                DataType.UINT8, DataType.INT8 -> reusableFeatI8?.takeIf { it[0].size == featureOutputCount }
                    ?: Array(1) { ByteArray(featureOutputCount) }.also { reusableFeatI8 = it }
                else -> reusableFeatF32?.takeIf { it[0].size == featureOutputCount }
                    ?: Array(1) { FloatArray(featureOutputCount) }.also { reusableFeatF32 = it }
            }
        } else null

        if (featObj != null) {
            interp.runForMultipleInputsOutputs(
                arrayOf<Any>(inputBuffer),
                mapOf(0 to probObj, featureOutputIndex to featObj)
            )
        } else {
            interp.run(inputBuffer, probObj)
        }

        val rawProbs = when (outputDataType) {
            DataType.UINT8 -> {
                val row = (probObj as Array<ByteArray>)[0]
                FloatArray(outputCount) { i -> ((row[i].toInt() and 0xFF) - outputZeroPoint) * outputScale }
            }
            DataType.INT8 -> {
                val row = (probObj as Array<ByteArray>)[0]
                FloatArray(outputCount) { i -> (row[i].toInt() - outputZeroPoint) * outputScale }
            }
            else -> (probObj as Array<FloatArray>)[0].copyOf()
        }

        val rawFeat = featObj?.let { obj ->
            when (featureOutputDataType) {
                DataType.UINT8 -> {
                    val row = (obj as Array<ByteArray>)[0]
                    FloatArray(featureOutputCount) { i -> ((row[i].toInt() and 0xFF) - featureOutputZeroPoint) * featureOutputScale }
                }
                DataType.INT8 -> {
                    val row = (obj as Array<ByteArray>)[0]
                    FloatArray(featureOutputCount) { i -> (row[i].toInt() - featureOutputZeroPoint) * featureOutputScale }
                }
                else -> (obj as Array<FloatArray>)[0].copyOf()
            }
        }
        return rawProbs to rawFeat
    }

    private fun runAndDequantize(interp: Interpreter, inputBuffer: ByteBuffer): FloatArray {
        val rawFloat = runRawOutputs(interp, inputBuffer, includeFeatures = false).first
        return normalizeOutputToProbabilities(rawFloat)
    }

    fun close() {
        synchronized(inferenceLock) {
            runCatching { interpreter?.close() }
            runCatching { qnnDelegate?.close() }
            interpreter = null
            qnnDelegate = null
            initAttempted = false
            featureOutputIndex = -1
            featureOutputCount = 0
            inputInt8Lut = null
            reusablePixels = null
            reusableInputByteArr = null
            reusableInputFloatArr = null
            reusableInputBuffer = null
            reusablePrepBitmap?.recycle()
            reusablePrepBitmap = null
            reusablePrepCanvas = null
            reusableProbU8 = null
            reusableProbF32 = null
            reusableFeatI8 = null
            reusableFeatF32 = null
        }
    }

    companion object {
        private const val MODEL_ASSET_NAME = "efficientnet_lite2.tflite"
        private const val LABELS_ASSET_NAME = "imagenet_1000_labels.txt"
        private const val DEFAULT_INPUT_SIZE = 260

        /**
         * Signed square-root power normalization + zero-centering + L2 normalization for ReLU6
         * penultimate features, removing positive-cone bias so different pets center cleanly near 0.2.
         */
        internal fun normalizePenultimateEmbedding(raw: FloatArray): FloatArray {
            if (raw.isEmpty()) return raw
            val transformed = FloatArray(raw.size)
            var sum = 0.0
            for (i in raw.indices) {
                val v = raw[i]
                val s = if (!v.isFinite()) 0f else if (v >= 0f) kotlin.math.sqrt(v) else -kotlin.math.sqrt(-v)
                transformed[i] = s
                sum += s.toDouble()
            }
            val mean = (sum / raw.size.toDouble()).toFloat()
            for (i in transformed.indices) {
                transformed[i] -= mean
            }
            return FaceClusteringEngine.l2Normalize(transformed)
        }

        /**
         * Converts raw dequantized model outputs into a probability vector.
         *
         * IMPORTANT: 8-bit quantized 1,000-class Softmax models (like EfficientNet-Lite2 int8/uint8)
         * truncate hundreds of small tail probabilities (< 0.002) down to 0, so the sum of valid
         * probabilities is routinely 0.15–0.88 (< 0.90). Applying a second softmax to an already
         * non-negative `[0, 1]` vector would flatten every class to ~0.001 (collapsing all object
         * detections AND inflating the 398-class ImageNet animal sum to ~0.398, vetoing all human
         * faces!). Therefore softmax is ONLY applied when outputs are actual unnormalized logits
         * (contain negative values, exceed 1.05, or sum well above 1.25).
         */
        internal fun normalizeOutputToProbabilities(rawFloat: FloatArray): FloatArray {
            if (rawFloat.isEmpty()) return rawFloat
            var hasNeg = false
            var maxVal = Float.NEGATIVE_INFINITY
            var sum = 0.0
            for (v in rawFloat) {
                if (!v.isFinite()) continue
                if (v < -0.01f) hasNeg = true
                if (v > maxVal) maxVal = v
                sum += v.toDouble()
            }
            if (!maxVal.isFinite()) return FloatArray(rawFloat.size)

            // Already a probability vector (including quantized softmax outputs with truncated tails or all-zeros)
            if (!hasNeg && maxVal <= 1.05f && sum <= 1.25) {
                return FloatArray(rawFloat.size) { i ->
                    val v = rawFloat[i]
                    if (v.isFinite() && v > 0f) v.coerceAtMost(1f) else 0f
                }
            }

            // Unnormalized logits -> numerically stable softmax
            var expSum = 0.0
            val exps = DoubleArray(rawFloat.size) { i ->
                val v = rawFloat[i]
                val e = if (v.isFinite()) exp((v - maxVal).toDouble()) else 0.0
                expSum += e
                e
            }
            if (expSum <= 1e-12) return FloatArray(rawFloat.size)
            return FloatArray(rawFloat.size) { i -> (exps[i] / expSum).toFloat() }
        }
    }
}
