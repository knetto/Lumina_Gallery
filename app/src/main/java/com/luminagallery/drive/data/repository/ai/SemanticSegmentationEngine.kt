package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import com.qualcomm.qti.QnnDelegate
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * 100% offline, pure-CPU LiteRT/XNNPACK instance segmentation engine powered by YOLOv8n-seg
 * (`yolov8n-seg-int8.tflite`, 3.55 MB, 80 COCO classes, 640×640 input, 160×160 instance masks):
 *  - Detects & segments **individual animal instances** (`bird=14, cat=15, dog=16, horse=17,
 *    sheep=18, cow=19, elephant=20, bear=21, zebra=22, giraffe=23`) separately from **people**
 *    (`person=0`) and **background**!
 *  - Even when a person kneels with their hand on a dog's collar or two pets sit side-by-side,
 *    each animal gets its own pixel-tight bounding box AND razor-sharp 160×160 instance silhouette!
 *  - Zero Google Play Services download delays on sideloaded APKs and zero OpenGL/MTE native crashes
 *    on Android 16+.
 */
class SemanticSegmentationEngine(private val context: Context) {

    internal data class SocialContactMetrics(
        val physicalContactDegree: Int = 0,
        val inDominantContactComponent: Boolean = false,
        val depthDisjointOccluderOverlap: Boolean = false,
        val touchingKnownAnchor: Boolean = false
    )

    data class ScenePerson(
        val box: PersonMemoryEngine.FaceBox,
        val score: Float,
        val mask: FloatArray? = null,
        val maskWidth: Int = 0,
        val maskHeight: Int = 0
    ) {
        /** Mean YOLO person pixel probability inside [queryBox] (`-1f` when mask unavailable). */
        fun maskCoverageInBox(queryBox: PersonMemoryEngine.FaceBox): Float {
            val m = mask ?: return -1f
            if (maskWidth < 4 || maskHeight < 4 || m.size < maskWidth * maskHeight || !box.isValidBox || !queryBox.isValidBox) {
                return -1f
            }
            val bw = box.width.coerceAtLeast(1e-4f)
            val bh = box.height.coerceAtLeast(1e-4f)
            val u0 = ((queryBox.left - box.left) / bw).coerceIn(0f, 1f)
            val v0 = ((queryBox.top - box.top) / bh).coerceIn(0f, 1f)
            val u1 = ((queryBox.right - box.left) / bw).coerceIn(0f, 1f)
            val v1 = ((queryBox.bottom - box.top) / bh).coerceIn(0f, 1f)
            if (u1 <= u0 || v1 <= v0) return 0f
            val x0 = (u0 * maskWidth).toInt().coerceIn(0, maskWidth - 1)
            val y0 = (v0 * maskHeight).toInt().coerceIn(0, maskHeight - 1)
            val x1 = kotlin.math.ceil((u1 * maskWidth).toDouble()).toInt().coerceIn(x0 + 1, maskWidth)
            val y1 = kotlin.math.ceil((v1 * maskHeight).toDouble()).toInt().coerceIn(y0 + 1, maskHeight)
            var sum = 0f
            var count = 0
            for (y in y0 until y1) {
                val row = y * maskWidth
                for (x in x0 until x1) {
                    sum += m[row + x]
                    count++
                }
            }
            return if (count > 0) (sum / count).coerceIn(0f, 1f) else 0f
        }
    }

    data class SceneAnimal(
        val box: PersonMemoryEngine.FaceBox,
        val score: Float,
        val cocoClassId: Int
    )

    data class SceneForegroundObject(
        val classId: Int,
        val label: String,
        val score: Float,
        val box: PersonMemoryEngine.FaceBox,
        val mask: FloatArray? = null,
        val maskW: Int = 0,
        val maskH: Int = 0
    )

    /**
     * Unified single-pass YOLOv8n-seg scene understanding returned by [analyzeScene]:
     * powers missed-face head rescue, animal-face hard vetoes, figurine/plush vetoes,
     * foreground body-height salience, dominant non-person exhibit/vehicle awareness,
     * and multi-pet localization without redundant inference!
     */
    data class AffordanceObject(
        val cocoClassId: Int,
        val label: String,
        val score: Float,
        val box: PersonMemoryEngine.FaceBox
    )

    data class PersonAffordanceMetrics(
        val holdingPhoneDisengaged: Boolean = false,
        val sharedSocialAnchorGroup: Boolean = false,
        val interactingWithPetOrProp: Boolean = false,
        val holdingPhoneAtEar: Boolean = false
    )

    data class SceneOverview(
        val persons: List<ScenePerson>,
        val animals: List<SceneAnimal>,
        val teddyBears: List<ScenePerson> = emptyList(),
        val petHeads: List<SceneAnimal> = emptyList(),
        val foregroundObjects: List<SceneForegroundObject> = emptyList(),
        val affordanceObjects: List<AffordanceObject> = emptyList()
    )

    data class SemanticAnimalRegion(
        val box: PersonMemoryEngine.FaceBox,
        val areaFraction: Float,
        val meanAnimalProb: Float,
        val seedNormX: Float,
        val seedNormY: Float,
        val cocoClassId: Int = COCO_CLASS_DOG,
        val foregroundMask: FloatArray? = null,
        val maskWidth: Int = 0,
        val maskHeight: Int = 0,
        val rawProtoMaxDimPx: Float = 0f
    )

    data class TracedAnimalResult(
        val contourNormalized: List<FaceClusteringEngine.Point2D>,
        val tightBox: PersonMemoryEngine.FaceBox,
        val meanAnimalProb: Float,
        val foregroundMask: FloatArray? = null,
        val maskWidth: Int = 0,
        val maskHeight: Int = 0,
        val cocoClassId: Int? = null
    )

    /**
     * Any of the 80 COCO object instances detected by YOLOv8n-seg whose pixel instance mask
     * covers the user's Lift Subject long-press coordinate, plus adjacent/overlapping neighbor
     * instances so Grounded-EdgeSAM can place negative prompts cleanly!
     */
    data class DetectedTapObject(
        val box: PersonMemoryEngine.FaceBox,
        val cocoClassId: Int,
        val score: Float,
        val isPerson: Boolean,
        val isAnimal: Boolean,
        val neighborBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        val corePositivePoints: List<Pair<Float, Float>> = emptyList(),
        val instanceMask: FloatArray? = null,
        val maskWidth: Int = 0,
        val maskHeight: Int = 0
    )

    private data class TensorSpec(
        val index: Int,
        val dataType: DataType,
        val scale: Float,
        val zeroPoint: Int,
        val shape: IntArray,
        val byteCount: Int
    )

    private data class RawInstance(
        val anchorIndex: Int,
        val classId: Int,
        val score: Float,
        val letterboxBox: PersonMemoryEngine.FaceBox,
        val origBox: PersonMemoryEngine.FaceBox,
        val maskCoefs: FloatArray
    )

    private data class InferenceSnapshot(
        val padX: Int,
        val padY: Int,
        val drawW: Int,
        val drawH: Int,
        val inputSize: Int,
        val protoW: Int,
        val protoH: Int,
        val protoChannels: Int,
        val protosSpec: TensorSpec,
        val protosBuf: ByteBuffer,
        val animals: List<RawInstance>,
        val persons: List<RawInstance>,
        val teddyBears: List<RawInstance> = emptyList(),
        val printSurfaces: List<RawInstance> = emptyList(),
        val petHeads: List<RawInstance> = emptyList(),
        val foregroundObjects: List<RawInstance> = emptyList(),
        val affordanceObjects: List<RawInstance> = emptyList()
    )

    private val inferenceLock = Any()
    private var interpreter: Interpreter? = null
    private var qnnDelegate: QnnDelegate? = null
    private var initAttempted: Boolean = false
    private var loadedModelName: String? = null

    val isUsingQnnNpu: Boolean
        get() = qnnDelegate != null

    private var inputWidth: Int = DEFAULT_INPUT_SIZE
    private var inputHeight: Int = DEFAULT_INPUT_SIZE
    private var inputDataType: DataType = DataType.UINT8
    private var inputScale: Float = 1f / 255f
    private var inputZeroPoint: Int = 0

    private var boxesSpec: TensorSpec? = null
    private var scoresSpec: TensorSpec? = null
    private var maskCoefsSpec: TensorSpec? = null
    private var protosSpec: TensorSpec? = null

    private class CachedSnapshotSlot(
        var bitmapRef: java.lang.ref.WeakReference<Bitmap>? = null,
        var genId: Int = -1,
        var w: Int = -1,
        var h: Int = -1,
        var minAnimalScore: Float = 1f,
        var minPersonScore: Float = 1f,
        var minTeddyScore: Float = 1f,
        var snapshot: InferenceSnapshot? = null
    )

    private var inputInt8Lut: ByteArray? = null
    private var reusablePixels: IntArray? = null
    private var reusableInputByteArr: ByteArray? = null
    private var reusableInputFloatArr: FloatArray? = null
    private var reusableInputBuffer: ByteBuffer? = null
    private var reusableLetterboxBitmap: Bitmap? = null
    private var reusableLetterboxCanvas: Canvas? = null
    private val reusableLetterboxPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val reusableLetterboxDst = RectF()
    private var reusableOutputBuffers: HashMap<Int, ByteBuffer> = HashMap()
    private val reusableProtosBuffers: Array<ByteBuffer?> = arrayOfNulls(2)
    private val cachedSlots: Array<CachedSnapshotSlot> = Array(2) { CachedSnapshotSlot() }
    private var nextCacheSlot: Int = 0

    val activeModelAssetName: String
        get() = CANDIDATE_MODEL_ASSETS.firstOrNull { hasAsset(it) } ?: MODEL_ASSET_NAME

    private fun hasAsset(assetName: String): Boolean =
        AiModelStorage.hasModel(context, assetName, minBytes = 5_000_000L)

    fun onModelPackUpdated() {
        synchronized(inferenceLock) {
            val desired = activeModelAssetName
            if (interpreter != null && loadedModelName != desired) {
                runCatching { interpreter?.close() }
                runCatching { qnnDelegate?.close() }
                interpreter = null
                qnnDelegate = null
                loadedModelName = null
                boxesSpec = null
                scoresSpec = null
                maskCoefsSpec = null
                protosSpec = null
                reusableOutputBuffers.clear()
                reusableProtosBuffers[0] = null
                reusableProtosBuffers[1] = null
                for (slot in cachedSlots) {
                    slot.snapshot = null
                    slot.bitmapRef = null
                }
            }
            if (interpreter == null) {
                initAttempted = false
            }
        }
    }

    private fun ensureInitialized(): Boolean {
        if (interpreter != null) return true
        synchronized(inferenceLock) {
            if (interpreter != null) return true
            if (initAttempted) return false
            initAttempted = true
            runCatching {
                val chosenName = CANDIDATE_MODEL_ASSETS.firstOrNull { hasAsset(it) } ?: return@runCatching
                val modelBuffer = loadModelBuffer(chosenName)
                    ?: return@runCatching
                val verified = QnnLiteRtSupport.createInterpreterWithQnnFallback(
                    context = context,
                    modelBuffer = modelBuffer,
                    modelKey = chosenName,
                    modelSizeBytes = modelBuffer.capacity().toLong(),
                    quantizedInt8 = chosenName.contains("int8", ignoreCase = true),
                    cpuFallbackThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                    probeOutputVector = { interp -> probeYoloInterpreterOutput(interp) }
                )
                val created = verified.interpreter
                val createdDelegate = verified.qnnDelegate

                val inTensor = created.getInputTensor(0)
                val inShape = inTensor.shape() // [1, 640, 640, 3]
                if (inShape.size >= 4) {
                    inputHeight = inShape[1].coerceAtLeast(128)
                    inputWidth = inShape[2].coerceAtLeast(128)
                }
                inputDataType = inTensor.dataType()
                val inQ = inTensor.quantizationParams()
                if (inQ.scale > 0f) {
                    inputScale = inQ.scale
                    inputZeroPoint = inQ.zeroPoint
                }
                if (inputDataType == DataType.INT8) {
                    val invScale = 1f / (255f * inputScale.coerceAtLeast(1e-6f))
                    inputInt8Lut = ByteArray(256) { ch ->
                        (ch * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte()
                    }
                } else {
                    inputInt8Lut = null
                }

                val outCount = created.outputTensorCount
                for (i in 0 until outCount) {
                    val t = created.getOutputTensor(i)
                    val shape = t.shape()
                    val q = t.quantizationParams()
                    val spec = TensorSpec(
                        index = i,
                        dataType = t.dataType(),
                        scale = if (q.scale > 0f) q.scale else 1f,
                        zeroPoint = q.zeroPoint,
                        shape = shape,
                        byteCount = t.numBytes()
                    )
                    when {
                        shape.size == 4 && shape[3] == MASK_PROTO_CHANNELS -> protosSpec = spec
                        shape.size == 3 && shape[1] == 4 -> boxesSpec = spec
                        shape.size == 3 && shape[1] >= COCO_CLASS_COUNT && shape[1] <= MAX_YOLOE_CLASS_COUNT -> scoresSpec = spec
                        shape.size == 3 && shape[1] == MASK_PROTO_CHANNELS -> maskCoefsSpec = spec
                    }
                }
                if (boxesSpec != null && scoresSpec != null && maskCoefsSpec != null && protosSpec != null) {
                    interpreter = created
                    qnnDelegate = createdDelegate
                    loadedModelName = chosenName
                } else {
                    created.close()
                    runCatching { createdDelegate?.close() }
                }
            }
            return interpreter != null
        }
    }

    private fun probeYoloInterpreterOutput(interp: Interpreter): FloatArray? {
        val inT = interp.getInputTensor(0)
        val inBytes = inT.numBytes()
        if (inBytes <= 0) return null
        val inBuf = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder())
        when (inT.dataType()) {
            DataType.INT8, DataType.UINT8 -> {
                for (i in 0 until inBytes) inBuf.put((((i * 31) % 200) - 100).toByte())
            }
            DataType.FLOAT32 -> {
                val n = inBytes / 4
                for (i in 0 until n) inBuf.putFloat(((i % 29) - 14) * 0.03f)
            }
            else -> return null
        }
        inBuf.rewind()
        val outCount = interp.outputTensorCount
        val outMap = HashMap<Int, Any>(outCount * 2)
        val outBufs = ArrayList<Pair<org.tensorflow.lite.Tensor, ByteBuffer>>(outCount)
        for (i in 0 until outCount) {
            val t = interp.getOutputTensor(i)
            val b = ByteBuffer.allocateDirect(t.numBytes()).order(ByteOrder.nativeOrder())
            outMap[i] = b
            outBufs.add(t to b)
        }
        interp.runForMultipleInputsOutputs(arrayOf(inBuf), outMap)
        val samples = ArrayList<Float>(1024)
        for ((t, b) in outBufs) {
            b.rewind()
            val q = t.quantizationParams()
            val sc = if (q.scale > 0f) q.scale else 1f
            val zp = q.zeroPoint
            val dt = t.dataType()
            val elems = when (dt) {
                DataType.FLOAT32 -> t.numBytes() / 4
                DataType.INT8, DataType.UINT8 -> t.numBytes()
                else -> 0
            }
            if (elems <= 0) continue
            val step = (elems / 256).coerceAtLeast(1)
            var idx = 0
            while (idx < elems) {
                val v = when (dt) {
                    DataType.INT8 -> (b.get(idx).toInt() - zp) * sc
                    DataType.UINT8 -> ((b.get(idx).toInt() and 0xFF) - zp) * sc
                    DataType.FLOAT32 -> b.getFloat(idx * 4)
                    else -> 0f
                }
                samples.add(v)
                idx += step
            }
        }
        if (samples.isEmpty()) return null
        return FloatArray(samples.size) { samples[it] }
    }

    private fun loadModelBuffer(assetName: String): ByteBuffer? =
        AiModelStorage.loadMappedByteBuffer(context, assetName, minBytes = 5_000_000L)

    private fun readDequantized(buf: ByteBuffer, spec: TensorSpec, elemIndex: Int): Float = when (spec.dataType) {
        DataType.INT8 -> (buf.get(elemIndex).toInt() - spec.zeroPoint) * spec.scale
        DataType.UINT8 -> ((buf.get(elemIndex).toInt() and 0xFF) - spec.zeroPoint) * spec.scale
        DataType.FLOAT32 -> buf.getFloat(elemIndex * 4)
        else -> 0f
    }

    private fun runInferenceLocked(
        bitmap: Bitmap,
        minAnimalScore: Float,
        minPersonScore: Float,
        minTeddyScore: Float = 0.22f
    ): InferenceSnapshot? {
        for (slot in cachedSlots) {
            val prevSnap = slot.snapshot ?: continue
            if (slot.bitmapRef?.get() === bitmap &&
                slot.genId == bitmap.generationId &&
                slot.w == bitmap.width &&
                slot.h == bitmap.height &&
                slot.minAnimalScore <= minAnimalScore &&
                slot.minPersonScore <= minPersonScore &&
                slot.minTeddyScore <= minTeddyScore
            ) {
                return prevSnap.copy(
                    animals = prevSnap.animals.filter { it.score >= minAnimalScore }.take(16),
                    persons = prevSnap.persons.filter { it.score >= minPersonScore }.take(24),
                    teddyBears = prevSnap.teddyBears.filter { it.score >= minTeddyScore }.take(4)
                )
            }
        }
        val storeMinAnimal = min(minAnimalScore, 0.14f)
        val storeMinPerson = min(minPersonScore, 0.24f)
        val storeMinTeddy = min(minTeddyScore, 0.20f)

        val activeInterpreter = interpreter ?: return null
        val bSpec = boxesSpec ?: return null
        val sSpec = scoresSpec ?: return null
        val mSpec = maskCoefsSpec ?: return null
        val pSpec = protosSpec ?: return null

        val inW = inputWidth
        val inH = inputHeight
        val sw = bitmap.width.toFloat().coerceAtLeast(1f)
        val sh = bitmap.height.toFloat().coerceAtLeast(1f)
        val scale = min(inW.toFloat() / sw, inH.toFloat() / sh)
        val drawW = (sw * scale).roundToInt().coerceIn(16, inW)
        val drawH = (sh * scale).roundToInt().coerceIn(16, inH)
        val padX = (inW - drawW) / 2
        val padY = (inH - drawH) / 2

        val letterboxed = reusableLetterboxBitmap?.takeIf {
            !it.isRecycled && it.width == inW && it.height == inH
        } ?: runCatching {
            reusableLetterboxBitmap?.recycle()
            Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888).also {
                reusableLetterboxBitmap = it
                reusableLetterboxCanvas = Canvas(it)
            }
        }.getOrNull() ?: return null
        val canvas = reusableLetterboxCanvas ?: Canvas(letterboxed).also { reusableLetterboxCanvas = it }
        val totalPx = inW * inH
        val pixels = reusablePixels?.takeIf { it.size == totalPx }
            ?: IntArray(totalPx).also { reusablePixels = it }
        canvas.drawColor(Color.rgb(114, 114, 114))
        reusableLetterboxDst.set(padX.toFloat(), padY.toFloat(), (padX + drawW).toFloat(), (padY + drawH).toFloat())
        canvas.drawBitmap(bitmap, null, reusableLetterboxDst, reusableLetterboxPaint)
        letterboxed.getPixels(pixels, 0, inW, 0, 0, inW, inH)

        val inElemBytes = if (inputDataType == DataType.FLOAT32) 4 else 1
        val numElems = inW * inH * 3
        val neededInBytes = numElems * inElemBytes
        val inBuf = reusableInputBuffer?.takeIf { it.capacity() == neededInBytes }
            ?: ByteBuffer.allocateDirect(neededInBytes).order(ByteOrder.nativeOrder()).also {
                reusableInputBuffer = it
            }
        inBuf.clear()
        when (inputDataType) {
            DataType.UINT8 -> {
                val arr = reusableInputByteArr?.takeIf { it.size == numElems }
                    ?: ByteArray(numElems).also { reusableInputByteArr = it }
                var outIdx = 0
                for (px in pixels) {
                    arr[outIdx++] = ((px ushr 16) and 0xFF).toByte()
                    arr[outIdx++] = ((px ushr 8) and 0xFF).toByte()
                    arr[outIdx++] = (px and 0xFF).toByte()
                }
                inBuf.put(arr, 0, numElems)
            }
            DataType.INT8 -> {
                val arr = reusableInputByteArr?.takeIf { it.size == numElems }
                    ?: ByteArray(numElems).also { reusableInputByteArr = it }
                val lut = inputInt8Lut ?: run {
                    val invScale = 1f / (255f * inputScale.coerceAtLeast(1e-6f))
                    ByteArray(256) { ch ->
                        (ch * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte()
                    }.also { inputInt8Lut = it }
                }
                var outIdx = 0
                for (px in pixels) {
                    arr[outIdx++] = lut[(px ushr 16) and 0xFF]
                    arr[outIdx++] = lut[(px ushr 8) and 0xFF]
                    arr[outIdx++] = lut[px and 0xFF]
                }
                inBuf.put(arr, 0, numElems)
            }
            else -> {
                val arr = reusableInputFloatArr?.takeIf { it.size == numElems }
                    ?: FloatArray(numElems).also { reusableInputFloatArr = it }
                val inv255 = 1f / 255f
                var outIdx = 0
                for (px in pixels) {
                    arr[outIdx++] = ((px ushr 16) and 0xFF) * inv255
                    arr[outIdx++] = ((px ushr 8) and 0xFF) * inv255
                    arr[outIdx++] = (px and 0xFF) * inv255
                }
                inBuf.asFloatBuffer().put(arr, 0, numElems)
            }
        }
        inBuf.rewind()

        // Pin slot 0 to the full-frame (largest) photo bitmap so zoomed crop inferences rotate into
        // slot 1 and NEVER evict the full-frame YOLO snapshot across Stage 0B / Step 4 passes!
        val slot0 = cachedSlots[0]
        val slot0Alive = slot0.snapshot != null && slot0.bitmapRef?.get() != null
        val bitmapPixels = bitmap.width.toLong() * bitmap.height.toLong()
        val slot0Pixels = slot0.w.toLong() * slot0.h.toLong()
        val writeSlotIdx = when {
            !slot0Alive -> 0
            slot0.bitmapRef?.get() === bitmap && slot0.genId == bitmap.generationId -> 0
            bitmapPixels >= slot0Pixels -> 0
            else -> 1
        }
        nextCacheSlot = 1 - writeSlotIdx
        val outMap = HashMap<Int, Any>(4)
        for (spec in listOf(bSpec, sSpec, mSpec)) {
            val buf = reusableOutputBuffers[spec.index]?.takeIf { it.capacity() == spec.byteCount }
                ?: ByteBuffer.allocateDirect(spec.byteCount).order(ByteOrder.nativeOrder()).also {
                    reusableOutputBuffers[spec.index] = it
                }
            buf.rewind()
            outMap[spec.index] = buf
        }
        val protosBuf = reusableProtosBuffers[writeSlotIdx]?.takeIf { it.capacity() == pSpec.byteCount }
            ?: ByteBuffer.allocateDirect(pSpec.byteCount).order(ByteOrder.nativeOrder()).also {
                reusableProtosBuffers[writeSlotIdx] = it
            }
        protosBuf.rewind()
        outMap[pSpec.index] = protosBuf

        // Invalidate ONLY the target slot being overwritten, preserving the other cached slot's
        // independent prototype buffer (e.g. full-photo kept warm across zoomed crop scans!).
        cachedSlots[writeSlotIdx].snapshot = null
        val ok = runCatching {
            activeInterpreter.runForMultipleInputsOutputs(arrayOf<Any>(inBuf), outMap)
        }.isSuccess
        if (!ok) return null

        val boxesBuf = reusableOutputBuffers[bSpec.index] ?: return null
        val scoresBuf = reusableOutputBuffers[sSpec.index] ?: return null
        val maskCoefsBuf = reusableOutputBuffers[mSpec.index] ?: return null

        val numAnchors = sSpec.shape[2]
        val rawAnimals = ArrayList<RawInstance>(16)
        val rawPersons = ArrayList<RawInstance>(16)
        val rawTeddys = ArrayList<RawInstance>(4)
        val rawSurfaces = ArrayList<RawInstance>(8)
        val rawPetHeads = ArrayList<RawInstance>(8)
        val totalClassCount = sSpec.shape[1]

        val invDrawW = 1f / drawW.toFloat().coerceAtLeast(1f)
        val invDrawH = 1f / drawH.toFloat().coerceAtLeast(1f)

        fun decodeAnchor(anchor: Int, classId: Int, score: Float): RawInstance? {
            // Ultralytics YOLOv8 logical_boxes:0 outputs normalized [cx, cy, w, h] in letterbox space!
            var cx = readDequantized(boxesBuf, bSpec, anchor)
            var cy = readDequantized(boxesBuf, bSpec, numAnchors + anchor)
            var bw = readDequantized(boxesBuf, bSpec, 2 * numAnchors + anchor)
            var bh = readDequantized(boxesBuf, bSpec, 3 * numAnchors + anchor)
            // Support both normalized [0..1] and pixel [0..640] xywh exports automatically
            if (max(max(cx, bw), max(cy, bh)) > 2f) {
                cx /= inW.toFloat()
                bw /= inW.toFloat()
                cy /= inH.toFloat()
                bh /= inH.toFloat()
            }
            if (bw < 0.02f || bh < 0.02f) return null
            val l = (cx - bw * 0.5f).coerceIn(0f, 1f)
            val t = (cy - bh * 0.5f).coerceIn(0f, 1f)
            val r = (cx + bw * 0.5f).coerceIn(0f, 1f)
            val b = (cy + bh * 0.5f).coerceIn(0f, 1f)
            val lb = PersonMemoryEngine.FaceBox(left = l, top = t, right = r, bottom = b)
            if (!lb.isValidBox || lb.width < 0.02f || lb.height < 0.02f) return null

            val origBox = PersonMemoryEngine.FaceBox(
                left = ((lb.left * inW - padX) * invDrawW).coerceIn(0f, 1f),
                top = ((lb.top * inH - padY) * invDrawH).coerceIn(0f, 1f),
                right = ((lb.right * inW - padX) * invDrawW).coerceIn(0f, 1f),
                bottom = ((lb.bottom * inH - padY) * invDrawH).coerceIn(0f, 1f)
            )
            if (!origBox.isValidBox || origBox.width < 0.03f || origBox.height < 0.03f) return null

            val coefs = FloatArray(MASK_PROTO_CHANNELS) { c ->
                readDequantized(maskCoefsBuf, mSpec, c * numAnchors + anchor)
            }
            return RawInstance(
                anchorIndex = anchor,
                classId = classId,
                score = score,
                letterboxBox = lb,
                origBox = origBox,
                maskCoefs = coefs
            )
        }

        // Fast quantized scan over person (0), animal classes (14..23), and teddy bear/plush (77)
        val isInt8Scores = sSpec.dataType == DataType.INT8
        val animalRawFloor = if (isInt8Scores) {
            kotlin.math.floor(storeMinAnimal / sSpec.scale + sSpec.zeroPoint).toInt()
        } else Int.MIN_VALUE
        val personRawFloor = if (isInt8Scores) {
            kotlin.math.floor(storeMinPerson / sSpec.scale + sSpec.zeroPoint).toInt()
        } else Int.MIN_VALUE
        val teddyRawFloor = if (isInt8Scores) {
            kotlin.math.floor(storeMinTeddy / sSpec.scale + sSpec.zeroPoint).toInt()
        } else Int.MIN_VALUE

        for (a in 0 until numAnchors) {
            // Check person class 0
            val pPass = if (isInt8Scores) {
                scoresBuf.get(a).toInt() >= personRawFloor
            } else true
            if (pPass) {
                val ps = readDequantized(scoresBuf, sSpec, a)
                if (ps >= storeMinPerson) {
                    decodeAnchor(a, COCO_CLASS_PERSON, ps)?.let(rawPersons::add)
                }
            }
            // Check animal classes (14..23)
            var bestCls = -1
            var bestScore = storeMinAnimal
            for (cls in COCO_ANIMAL_CLASSES) {
                val off = cls * numAnchors + a
                if (isInt8Scores && scoresBuf.get(off).toInt() < animalRawFloor) continue
                val sc = readDequantized(scoresBuf, sSpec, off)
                if (sc >= bestScore) {
                    bestScore = sc
                    bestCls = cls
                }
            }
            if (bestCls >= 0) {
                decodeAnchor(a, bestCls, bestScore)?.let(rawAnimals::add)
            }
            // Check teddy bear / plush class 77
            val teddyOff = COCO_CLASS_TEDDY_BEAR * numAnchors + a
            val tPass = if (isInt8Scores) {
                scoresBuf.get(teddyOff).toInt() >= teddyRawFloor
            } else true
            if (tPass) {
                val ts = readDequantized(scoresBuf, sSpec, teddyOff)
                if (ts >= storeMinTeddy) {
                    decodeAnchor(a, COCO_CLASS_TEDDY_BEAR, ts)?.let(rawTeddys::add)
                }
            }
            // Forward-compatible YOLOE-11m-seg extended offline-baked classes (80..85):
            // rabbit, guinea pig, hamster, pet_head, plush_toy, statue.
            if (totalClassCount > COCO_CLASS_COUNT) {
                val extLimit = min(totalClassCount, YOLOE_CLASS_STATUE + 1)
                for (cls in COCO_CLASS_COUNT until extLimit) {
                    val off = cls * numAnchors + a
                    val minFloor = when {
                        isExtendedAnimalClass(cls) -> animalRawFloor
                        isExtendedFakeOrToyClass(cls) -> teddyRawFloor
                        else -> animalRawFloor
                    }
                    if (isInt8Scores && scoresBuf.get(off).toInt() < minFloor) continue
                    val sc = readDequantized(scoresBuf, sSpec, off)
                    when {
                        cls == YOLOE_CLASS_PET_HEAD && sc >= storeMinAnimal ->
                            decodeAnchor(a, cls, sc)?.let(rawPetHeads::add)
                        isExtendedAnimalClass(cls) && sc >= storeMinAnimal ->
                            decodeAnchor(a, cls, sc)?.let(rawAnimals::add)
                        isExtendedFakeOrToyClass(cls) && sc >= storeMinTeddy ->
                            decodeAnchor(a, cls, sc)?.let(rawTeddys::add)
                    }
                }
            }
        }
        for (cls in PRINT_SURFACE_CLASSES) {
            val base = cls * numAnchors
            val minSurfaceScore = if (cls == COCO_CLASS_BUS) 0.55f else 0.45f
            val surfaceRawFloor = if (isInt8Scores) {
                kotlin.math.floor(minSurfaceScore / sSpec.scale + sSpec.zeroPoint).toInt()
            } else Int.MIN_VALUE
            for (a in 0 until numAnchors) {
                if (isInt8Scores && scoresBuf.get(base + a).toInt() < surfaceRawFloor) continue
                val score = readDequantized(scoresBuf, sSpec, base + a)
                if (score >= minSurfaceScore) decodeAnchor(a, cls, score)?.let(rawSurfaces::add)
            }
        }

        val rawForegroundObjects = ArrayList<RawInstance>()
        for (cls in FOREGROUND_OBJECT_CLASSES) {
            if (cls >= totalClassCount) continue
            val base = cls * numAnchors
            val fgRawFloor = if (isInt8Scores) {
                kotlin.math.floor(FOREGROUND_OBJECT_MIN_SCORE / sSpec.scale + sSpec.zeroPoint).toInt()
            } else Int.MIN_VALUE
            for (a in 0 until numAnchors) {
                if (isInt8Scores && scoresBuf.get(base + a).toInt() < fgRawFloor) continue
                val score = readDequantized(scoresBuf, sSpec, base + a)
                if (score >= FOREGROUND_OBJECT_MIN_SCORE) {
                    val inst = decodeAnchor(a, cls, score)
                    if (inst != null && inst.origBox.area >= FOREGROUND_OBJECT_MIN_AREA) {
                        rawForegroundObjects.add(inst)
                    }
                }
            }
        }

        val rawAffordanceObjects = ArrayList<RawInstance>()
        for (cls in AFFORDANCE_OBJECT_CLASSES) {
            if (cls >= totalClassCount) continue
            val base = cls * numAnchors
            val minArea = if (cls == 67) 0.0015f else 0.02f
            val affRawFloor = if (isInt8Scores) {
                kotlin.math.floor(AFFORDANCE_OBJECT_MIN_SCORE / sSpec.scale + sSpec.zeroPoint).toInt()
            } else Int.MIN_VALUE
            for (a in 0 until numAnchors) {
                if (isInt8Scores && scoresBuf.get(base + a).toInt() < affRawFloor) continue
                val score = readDequantized(scoresBuf, sSpec, base + a)
                if (score >= AFFORDANCE_OBJECT_MIN_SCORE) {
                    val inst = decodeAnchor(a, cls, score)
                    if (inst != null && inst.origBox.area >= minArea) {
                        rawAffordanceObjects.add(inst)
                    }
                }
            }
        }
        val keptAffordanceObjects = nmsInstances(rawAffordanceObjects, iouThreshold = 0.50f, maxKeep = 12)

        val keptAnimals = nmsAnimalInstancesWithMaskIoU(
            instances = rawAnimals,
            pSpec = pSpec,
            pBuf = protosBuf,
            inSize = inW,
            maxKeep = 16
        )
        val keptPersons = nmsInstances(rawPersons, iouThreshold = 0.50f, maxKeep = 32)
        val keptTeddys = nmsInstances(rawTeddys, iouThreshold = 0.48f, maxKeep = 8)
        val keptPetHeads = nmsInstances(rawPetHeads, iouThreshold = 0.45f, maxKeep = 12)
        val keptForegroundObjects = nmsInstances(rawForegroundObjects, iouThreshold = 0.50f, maxKeep = 6)

        val snap = InferenceSnapshot(
            padX = padX,
            padY = padY,
            drawW = drawW,
            drawH = drawH,
            inputSize = inW,
            protoH = pSpec.shape[1],
            protoW = pSpec.shape[2],
            protoChannels = pSpec.shape[3],
            protosSpec = pSpec,
            protosBuf = protosBuf,
            animals = keptAnimals,
            persons = keptPersons,
            teddyBears = keptTeddys,
            printSurfaces = nmsInstances(rawSurfaces, iouThreshold = 0.50f, maxKeep = 8),
            petHeads = keptPetHeads,
            foregroundObjects = keptForegroundObjects,
            affordanceObjects = keptAffordanceObjects
        )
        val slot = cachedSlots[writeSlotIdx]
        slot.bitmapRef = java.lang.ref.WeakReference(bitmap)
        slot.genId = bitmap.generationId
        slot.w = bitmap.width
        slot.h = bitmap.height
        slot.minAnimalScore = storeMinAnimal
        slot.minPersonScore = storeMinPerson
        slot.minTeddyScore = storeMinTeddy
        slot.snapshot = snap
        return snap.copy(
            animals = snap.animals.filter { it.score >= minAnimalScore }.take(16),
            persons = snap.persons.filter { it.score >= minPersonScore }.take(24),
            teddyBears = snap.teddyBears.filter { it.score >= minTeddyScore }.take(4)
        )
    }

    /**
     * Mask-IoU-aware animal NMS: keeps two cuddling or overlapping pets (e.g. a tabby cat sitting
     * directly in front of a black tuxedo cat with `boxIoU = 0.55`, `maskIoU = 0.12`) BOTH alive,
     * while cleanly deduplicating duplicate anchor boxes on the exact same animal (`maskIoU >= 0.48`
     * or extreme `boxIoU >= 0.72`).
     */
    private fun nmsAnimalInstancesWithMaskIoU(
        instances: List<RawInstance>,
        pSpec: TensorSpec,
        pBuf: ByteBuffer,
        inSize: Int,
        maxKeep: Int
    ): List<RawInstance> {
        if (instances.size <= 1) return instances
        val pH = pSpec.shape[1]
        val pW = pSpec.shape[2]
        val pC = pSpec.shape[3]
        val sorted = instances.sortedByDescending { it.score }
        val kept = ArrayList<RawInstance>(min(sorted.size, maxKeep))

        fun quickProtoMaskOverlap(a: RawInstance, b: RawInstance): Pair<Float, Float> {
            val l = min(a.letterboxBox.left, b.letterboxBox.left)
            val t = min(a.letterboxBox.top, b.letterboxBox.top)
            val r = max(a.letterboxBox.right, b.letterboxBox.right)
            val bt = max(a.letterboxBox.bottom, b.letterboxBox.bottom)
            if (r <= l || bt <= t) return 0f to 0f
            val grid = 16
            var inter = 0
            var union = 0
            var fgACount = 0
            var fgBCount = 0
            // `letterboxBox` is already normalized in `[0..1]`, so scale directly by `pW`/`pH`!
            for (gy in 0 until grid) {
                val ly = t + ((gy + 0.5f) / grid) * (bt - t)
                val py = (ly * pH).toInt().coerceIn(0, pH - 1)
                val inAy = ly in a.letterboxBox.top..a.letterboxBox.bottom
                val inBy = ly in b.letterboxBox.top..b.letterboxBox.bottom
                for (gx in 0 until grid) {
                    val lx = l + ((gx + 0.5f) / grid) * (r - l)
                    val px = (lx * pW).toInt().coerceIn(0, pW - 1)
                    val inA = inAy && lx in a.letterboxBox.left..a.letterboxBox.right
                    val inB = inBy && lx in b.letterboxBox.left..b.letterboxBox.right
                    if (!inA && !inB) continue
                    val base = (py * pW + px) * pC
                    var fgA = false
                    var fgB = false
                    if (inA) {
                        var sum = 0f
                        for (c in 0 until pC) sum += a.maskCoefs[c] * readDequantized(pBuf, pSpec, base + c)
                        fgA = sum > 0f // sigmoid(sum) > 0.5
                    }
                    if (inB) {
                        var sum = 0f
                        for (c in 0 until pC) sum += b.maskCoefs[c] * readDequantized(pBuf, pSpec, base + c)
                        fgB = sum > 0f
                    }
                    if (fgA) fgACount++
                    if (fgB) fgBCount++
                    if (fgA && fgB) inter++
                    if (fgA || fgB) union++
                }
            }
            val maskIou = if (union > 0) inter.toFloat() / union.toFloat() else 0f
            val minFg = min(fgACount, fgBCount)
            val maskContainment = if (minFg >= 4) inter.toFloat() / minFg.toFloat() else 0f
            return maskIou to maskContainment
        }

        for (cand in sorted) {
            val candArea = cand.origBox.area.coerceAtLeast(1e-6f)
            val suppressed = kept.any { ex ->
                val boxIou = PersonMemoryEngine.computeIoU(cand.origBox, ex.origBox)
                val sameClass = cand.classId == ex.classId
                if ((sameClass && boxIou >= 0.72f) || (!sameClass && boxIou >= 0.80f)) {
                    return@any true
                }
                val boxContainment = boxIntersectionArea(cand.origBox, ex.origBox) /
                    min(candArea, ex.origBox.area.coerceAtLeast(1e-6f))
                if (boxIou < 0.25f && !(sameClass && boxContainment >= 0.65f)) {
                    return@any false
                }
                val (maskIou, maskContainment) = quickProtoMaskOverlap(cand, ex)
                shouldSuppressDuplicateAnimalInstance(
                    sameClass = sameClass,
                    boxIou = boxIou,
                    boxContainment = boxContainment,
                    maskIou = maskIou,
                    maskContainment = maskContainment
                )
            }
            if (!suppressed) {
                kept.add(cand)
                if (kept.size >= maxKeep) break
            }
        }
        return kept
    }

    private fun nmsInstances(
        instances: List<RawInstance>,
        iouThreshold: Float,
        maxKeep: Int
    ): List<RawInstance> {
        if (instances.size <= 1) return instances
        val sorted = instances.sortedByDescending { it.score }
        val kept = ArrayList<RawInstance>(min(sorted.size, maxKeep))
        for (cand in sorted) {
            if (kept.none { PersonMemoryEngine.computeIoU(cand.origBox, it.origBox) >= iouThreshold }) {
                kept.add(cand)
                if (kept.size >= maxKeep) break
            }
        }
        return kept
    }

    /**
     * Decodes a single winning animal instance's `160×160` mask, strongly subtracts overlapping
     * `person` hands/arms/faces & peer animal instances, applies **color-guided RGB edge-snapping**
     * (trimming high-contrast bleed onto cyan cat-bed rims or human skin while preserving crisp
     * fur/feathers!), and traces a razor-sharp 64-vertex outer contour in normalized `[0..1]` space!
     */
    private fun decodeAndTraceInstanceLocked(
        snap: InferenceSnapshot,
        sourceBitmap: Bitmap,
        animal: RawInstance,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox>
    ): TracedAnimalResult? {
        val pW = snap.protoW
        val pH = snap.protoH
        val pC = snap.protoChannels
        val pSpec = snap.protosSpec
        val pBuf = snap.protosBuf

        // Active un-letterboxed region inside 160×160 proto grid
        val gx0 = (snap.padX * pW / snap.inputSize.toFloat()).roundToInt().coerceIn(0, pW - 1)
        val gy0 = (snap.padY * pH / snap.inputSize.toFloat()).roundToInt().coerceIn(0, pH - 1)
        val gx1 = ((snap.padX + snap.drawW) * pW / snap.inputSize.toFloat()).roundToInt().coerceIn(gx0 + 1, pW)
        val gy1 = ((snap.padY + snap.drawH) * pH / snap.inputSize.toFloat()).roundToInt().coerceIn(gy0 + 1, pH)
        val gw = gx1 - gx0
        val gh = gy1 - gy0
        if (gw < 12 || gh < 12) return null

        // Local ROI around this animal in normalized [0..1] image coordinates (+14% context ring so
        // color-guided refinement sees the true exterior background, bed rim, and nearby human skin!)
        val boxW = animal.origBox.width.coerceAtLeast(0.04f)
        val boxH = animal.origBox.height.coerceAtLeast(0.04f)
        val ctxPadX = (boxW * 0.16f).coerceIn(0.025f, 0.10f)
        val ctxPadY = (boxH * 0.16f).coerceIn(0.025f, 0.10f)
        val roiL = (animal.origBox.left - ctxPadX).coerceIn(0f, 1f)
        val roiT = (animal.origBox.top - ctxPadY).coerceIn(0f, 1f)
        val roiR = (animal.origBox.right + ctxPadX).coerceIn(roiL + 0.04f, 1f).coerceAtMost(1f)
        val roiB = (animal.origBox.bottom + ctxPadY).coerceIn(roiT + 0.04f, 1f).coerceAtMost(1f)
        val roiNormW = (roiR - roiL).coerceAtLeast(0.02f)
        val roiNormH = (roiB - roiT).coerceAtLeast(0.02f)

        // Crisp working grid up to 112px along longest ROI side (with 2px empty border for Moore tracing)
        val roiAspect = (roiNormW * sourceBitmap.width) / (roiNormH * sourceBitmap.height).coerceAtLeast(1f)
        val innerW: Int
        val innerH: Int
        if (roiAspect >= 1f) {
            innerW = 108
            innerH = (108f / roiAspect).roundToInt().coerceIn(36, 108)
        } else {
            innerH = 108
            innerW = (108f * roiAspect).roundToInt().coerceIn(36, 108)
        }

        // Pad human faces slightly (+10% X, +14% top forehead, +10% bottom chin) so perched birds /
        // held pets never shoot spikes onto cheeks, noses, or foreheads!
        val paddedHumanFaces = humanFaceBoxes.map { hf ->
            val px = hf.width * 0.10f
            val pt = hf.height * 0.14f
            val pb = hf.height * 0.10f
            PersonMemoryEngine.FaceBox(
                left = (hf.left - px).coerceIn(0f, 1f),
                top = (hf.top - pt).coerceIn(0f, 1f),
                right = (hf.right + px).coerceIn(0f, 1f),
                bottom = (hf.bottom + pb).coerceIn(0f, 1f)
            )
        }

        // Identify overlapping person instances AND peer animal instances (e.g. two parrots sitting together!)
        val overlappingPersons = snap.persons.filter { p ->
            p.origBox.right > roiL && p.origBox.left < roiR &&
                p.origBox.bottom > roiT && p.origBox.top < roiB
        }
        val overlappingOtherAnimals = snap.animals.filter { other ->
            other !== animal &&
                other.origBox.right > roiL && other.origBox.left < roiR &&
                other.origBox.bottom > roiT && other.origBox.top < roiB
        }

        // Sample source RGB pixels cleanly onto the exact (innerW × innerH) ROI grid
        val rgbPixels = IntArray(innerW * innerH)
        val imgW = sourceBitmap.width
        val imgH = sourceBitmap.height
        val srcRect = android.graphics.Rect(
            (roiL * imgW).toInt().coerceIn(0, (imgW - 1).coerceAtLeast(0)),
            (roiT * imgH).toInt().coerceIn(0, (imgH - 1).coerceAtLeast(0)),
            kotlin.math.ceil((roiR * imgW).toDouble()).toInt().coerceIn(1, imgW),
            kotlin.math.ceil((roiB * imgH).toDouble()).toInt().coerceIn(1, imgH)
        )
        val roiBmp = runCatching { Bitmap.createBitmap(innerW, innerH, Bitmap.Config.ARGB_8888) }.getOrNull()
            ?: return null
        try {
            Canvas(roiBmp).drawBitmap(
                sourceBitmap,
                srcRect,
                RectF(0f, 0f, innerW.toFloat(), innerH.toFloat()),
                Paint(Paint.FILTER_BITMAP_FLAG)
            )
            roiBmp.getPixels(rgbPixels, 0, innerW, 0, 0, innerW, innerH)
        } finally {
            roiBmp.recycle()
        }

        val protoScale = pSpec.scale
        val protoZp = pSpec.zeroPoint
        val isInt8Proto = pSpec.dataType == DataType.INT8
        val invInputSize = 1f / snap.inputSize.toFloat().coerceAtLeast(1f)

        fun evalProtoDotAt(px: Int, py: Int, coefs: FloatArray): Float {
            val baseOff = (py * pW + px) * pC
            var dot = 0f
            if (isInt8Proto) {
                for (c in 0 until pC) {
                    val pv = (pBuf.get(baseOff + c).toInt() - protoZp) * protoScale
                    dot += pv * coefs[c]
                }
            } else {
                for (c in 0 until pC) {
                    dot += readDequantized(pBuf, pSpec, baseOff + c) * coefs[c]
                }
            }
            return dot
        }

        fun bilinearProb(fx: Float, fy: Float, coefs: FloatArray): Float {
            val x0 = fx.toInt().coerceIn(0, pW - 1)
            val y0 = fy.toInt().coerceIn(0, pH - 1)
            val x1 = (x0 + 1).coerceAtMost(pW - 1)
            val y1 = (y0 + 1).coerceAtMost(pH - 1)
            val wx = (fx - x0).coerceIn(0f, 1f)
            val wy = (fy - y0).coerceIn(0f, 1f)
            val d00 = evalProtoDotAt(x0, y0, coefs)
            val d10 = if (x1 != x0) evalProtoDotAt(x1, y0, coefs) else d00
            val d01 = if (y1 != y0) evalProtoDotAt(x0, y1, coefs) else d00
            val d11 = if (x1 != x0 && y1 != y0) evalProtoDotAt(x1, y1, coefs) else if (x1 != x0) d10 else d01
            val top = d00 + (d10 - d00) * wx
            val bot = d01 + (d11 - d01) * wx
            return sigmoid(top + (bot - top) * wy)
        }

        val animalProbs = FloatArray(innerW * innerH)
        val personProbs = FloatArray(innerW * innerH)
        val otherAnimalProbs = FloatArray(innerW * innerH)

        // Tight box margin (+2.5% of animal box) prevents distant unrelated pixels from lighting up
        val bMarginX = boxW * 0.04f
        val bMarginY = boxH * 0.04f
        val aL = (animal.origBox.left - bMarginX).coerceIn(0f, 1f)
        val aT = (animal.origBox.top - bMarginY).coerceIn(0f, 1f)
        val aR = (animal.origBox.right + bMarginX).coerceIn(0f, 1f)
        val aB = (animal.origBox.bottom + bMarginY).coerceIn(0f, 1f)

        val animalCoefs = animal.maskCoefs
        for (ry in 0 until innerH) {
            val normY = roiT + ((ry + 0.5f) / innerH.toFloat()) * roiNormH
            val letterY = (snap.padY + normY * snap.drawH) * invInputSize
            val protoFy = (letterY * pH - 0.5f).coerceIn(0f, (pH - 1).toFloat())
            val inAnimalY = normY in aT..aB
            val rowOff = ry * innerW
            for (rx in 0 until innerW) {
                val normX = roiL + ((rx + 0.5f) / innerW.toFloat()) * roiNormW
                val letterX = (snap.padX + normX * snap.drawW) * invInputSize
                val protoFx = (letterX * pW - 0.5f).coerceIn(0f, (pW - 1).toFloat())
                val idx = rowOff + rx

                if (paddedHumanFaces.any { PersonMemoryEngine.containsPoint(it, normX, normY) }) {
                    personProbs[idx] = 1f
                    continue
                }

                // Evaluate overlapping person probabilities across the full ROI (including exterior ring
                // so the color refiner accurately learns human skin / sleeve colors as background!)
                var maxP = 0f
                for (person in overlappingPersons) {
                    val plb = person.letterboxBox
                    if (letterX < plb.left || letterX > plb.right || letterY < plb.top || letterY > plb.bottom) continue
                    val pp = bilinearProb(protoFx, protoFy, person.maskCoefs)
                    if (pp > maxP) maxP = pp
                }
                personProbs[idx] = maxP

                if (!inAnimalY || normX !in aL..aR) continue

                val ap = bilinearProb(protoFx, protoFy, animalCoefs)
                animalProbs[idx] = ap

                if (ap >= 0.22f && overlappingOtherAnimals.isNotEmpty()) {
                    var maxOther = 0f
                    for (other in overlappingOtherAnimals) {
                        val olb = other.letterboxBox
                        if (letterX < olb.left || letterX > olb.right || letterY < olb.top || letterY > olb.bottom) continue
                        val op = bilinearProb(protoFx, protoFy, other.maskCoefs)
                        if (op > maxOther) maxOther = op
                    }
                    otherAnimalProbs[idx] = maxOther
                }
            }
        }

        // A two-tone coat can share a color with bedding. Keep the instance mask for cats and dogs,
        // while strongly suppressing contested overlap pixels where a neighbor pet or person competes
        // (`rival >= 0.32 && a - rival < 0.22`) so adjacent pet fur NEVER leaks into DINOv2 or LAB coat!
        val refined = if (animal.classId == COCO_CLASS_CAT || animal.classId == COCO_CLASS_DOG) {
            FloatArray(animalProbs.size) { i ->
                val a = animalProbs[i]
                val rival = max(personProbs[i], otherAnimalProbs[i])
                when {
                    rival >= a -> 0f
                    rival >= 0.32f && (a - rival) < 0.22f -> 0f
                    rival >= 0.20f -> (a - rival * 0.65f).coerceAtLeast(0f)
                    else -> a
                }
            }
        } else refineAnimalMaskWithRgbColors(
            animalProbs = animalProbs,
            personProbs = personProbs,
            otherAnimalProbs = otherAnimalProbs,
            rgbPixels = rgbPixels,
            width = innerW,
            height = innerH
        )

        val pad = 2
        val pw = innerW + pad * 2
        val ph = innerH + pad * 2
        val paddedMask = FloatArray(pw * ph)
        var sumX = 0L
        var sumY = 0L
        var fgCount = 0
        var probSum = 0f
        var bestProb = -1f
        var bestX = pw / 2
        var bestY = ph / 2

        for (ry in 0 until innerH) {
            val srcRow = ry * innerW
            val dstRow = (ry + pad) * pw + pad
            for (rx in 0 until innerW) {
                val v = refined[srcRow + rx]
                paddedMask[dstRow + rx] = v
                if (v >= 0.48f) {
                    sumX += (rx + pad)
                    sumY += (ry + pad)
                    fgCount++
                    probSum += v
                    if (v > bestProb) {
                        bestProb = v
                        bestX = rx + pad
                        bestY = ry + pad
                    }
                }
            }
        }
        if (fgCount < 24) return null

        val avgX = (sumX / fgCount).toInt().coerceIn(pad, pw - pad - 1)
        val avgY = (sumY / fgCount).toInt().coerceIn(pad, ph - pad - 1)
        val seedX = if (paddedMask[avgY * pw + avgX] >= 0.48f) avgX else bestX
        val seedY = if (paddedMask[avgY * pw + avgX] >= 0.48f) avgY else bestY

        val traced = FaceClusteringEngine.traceMaskOuterContour(
            mask = paddedMask,
            width = pw,
            height = ph,
            threshold = 0.48f,
            seedX = seedX,
            seedY = seedY,
            targetVertexCount = 64
        )
        if (traced.size < 12) return null

        val normPts = traced.map { pt ->
            FaceClusteringEngine.Point2D(
                x = (roiL + ((pt.x - pad) / innerW.toFloat()) * roiNormW).coerceIn(0f, 1f),
                y = (roiT + ((pt.y - pad) / innerH.toFloat()) * roiNormH).coerceIn(0f, 1f)
            )
        }
        val minX = normPts.minOf { it.x }
        val minY = normPts.minOf { it.y }
        val maxX = normPts.maxOf { it.x }
        val maxY = normPts.maxOf { it.y }
        val tightBox = PersonMemoryEngine.FaceBox(minX, minY, maxX, maxY)
        if (!tightBox.isValidBox || tightBox.width < 0.04f || tightBox.height < 0.04f) return null

        // Sanity guard: ensure the traced silhouette still substantially overlaps the original neural
        // animal detection rather than collapsing into a hollowed background sliver!
        val boxIou = PersonMemoryEngine.computeIoU(tightBox, animal.origBox)
        if (boxIou < 0.16f && tightBox.area < animal.origBox.area * 0.15f) return null

        // Flood-fill the single connected foreground component containing `(seedX, seedY)` so
        // disconnected fragments of a neighboring cat/dog in the corner of `tightBox` are zeroed out!
        val componentMask = extractConnectedComponentMask(
            mask = refined,
            width = innerW,
            height = innerH,
            seedX = (seedX - pad).coerceIn(0, innerW - 1),
            seedY = (seedY - pad).coerceIn(0, innerH - 1),
            threshold = 0.32f
        )

        // Extract tight pixel-aligned foreground probability mask matching `tightBox` 1:1 so
        // downstream PetVisualEmbeddingEngine & masked LAB coat descriptors ignore background completely!
        val mL = (((tightBox.left - roiL) / roiNormW) * innerW).toInt().coerceIn(0, innerW - 1)
        val mT = (((tightBox.top - roiT) / roiNormH) * innerH).toInt().coerceIn(0, innerH - 1)
        val mR = kotlin.math.ceil(((tightBox.right - roiL) / roiNormW) * innerW).toInt().coerceIn(mL + 1, innerW)
        val mB = kotlin.math.ceil(((tightBox.bottom - roiT) / roiNormH) * innerH).toInt().coerceIn(mT + 1, innerH)
        val mW = (mR - mL).coerceAtLeast(1)
        val mH = (mB - mT).coerceAtLeast(1)
        val tightMask = FloatArray(mW * mH)
        for (my in 0 until mH) {
            val srcRow = (mT + my) * innerW + mL
            val dstRow = my * mW
            for (mx in 0 until mW) {
                tightMask[dstRow + mx] = if (componentMask[srcRow + mx]) refined[srcRow + mx] else 0f
            }
        }

        return TracedAnimalResult(
            contourNormalized = normPts,
            tightBox = tightBox,
            meanAnimalProb = (probSum / fgCount).coerceIn(0f, 1f),
            foregroundMask = tightMask,
            maskWidth = mW,
            maskHeight = mH,
            cocoClassId = animal.classId
        )
    }

    /**
     * Grounded 80-class YOLOv8n-seg lookup for Samsung/iOS-style Lift Subject:
     * scans ALL 80 COCO classes (person, pets, cups, bottles, bowls, cars, bags, laptops, chairs,
     * food, plants, etc.) and checks each candidate's actual `160×160` pixel instance mask right
     * at `([tapNormX], [tapNormY])`!
     *
     * Returns the most specific (smallest mask-covering) high-confidence object under the user's
     * finger plus nearby neighbor boxes so Grounded-EdgeSAM lifts the EXACT whole object (e.g. a
     * held cup instead of the person, or the whole person instead of just their shirt!).
     */
    fun detectTargetObjectAtPoint(
        bitmap: Bitmap,
        tapNormX: Float,
        tapNormY: Float,
        minScore: Float = 0.28f
    ): DetectedTapObject? {
        if (bitmap.width < 16 || bitmap.height < 16) return null
        if (!ensureInitialized()) return null
        synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.24f,
                minPersonScore = 0.26f,
                minTeddyScore = 0.26f
            ) ?: return null
            val bSpec = boxesSpec ?: return null
            val sSpec = scoresSpec ?: return null
            val mSpec = maskCoefsSpec ?: return null
            val boxesBuf = reusableOutputBuffers[bSpec.index] ?: return null
            val scoresBuf = reusableOutputBuffers[sSpec.index] ?: return null
            val maskCoefsBuf = reusableOutputBuffers[mSpec.index] ?: return null

            val nx = tapNormX.coerceIn(0f, 1f)
            val ny = tapNormY.coerceIn(0f, 1f)
            val inW = snap.inputSize
            val inH = snap.inputSize
            val invDrawW = 1f / snap.drawW.toFloat().coerceAtLeast(1f)
            val invDrawH = 1f / snap.drawH.toFloat().coerceAtLeast(1f)
            val numAnchors = sSpec.shape[2]
            val numClasses = sSpec.shape[1].coerceAtMost(COCO_CLASS_COUNT)
            val isInt8Scores = sSpec.dataType == DataType.INT8
            val rawFloor = if (isInt8Scores) {
                kotlin.math.floor(minScore / sSpec.scale + sSpec.zeroPoint).toInt()
            } else Int.MIN_VALUE

            val rawAll = ArrayList<RawInstance>(24)
            for (a in 0 until numAnchors) {
                var bestCls = -1
                var bestSc = minScore
                for (cls in 0 until numClasses) {
                    val off = cls * numAnchors + a
                    if (isInt8Scores && scoresBuf.get(off).toInt() < rawFloor) continue
                    val sc = readDequantized(scoresBuf, sSpec, off)
                    if (sc >= bestSc) {
                        bestSc = sc
                        bestCls = cls
                    }
                }
                if (bestCls < 0) continue

                var cx = readDequantized(boxesBuf, bSpec, a)
                var cy = readDequantized(boxesBuf, bSpec, numAnchors + a)
                var bw = readDequantized(boxesBuf, bSpec, 2 * numAnchors + a)
                var bh = readDequantized(boxesBuf, bSpec, 3 * numAnchors + a)
                if (max(max(cx, bw), max(cy, bh)) > 2f) {
                    cx /= inW.toFloat()
                    bw /= inW.toFloat()
                    cy /= inH.toFloat()
                    bh /= inH.toFloat()
                }
                if (bw < 0.02f || bh < 0.02f) continue
                val lb = PersonMemoryEngine.FaceBox(
                    left = (cx - bw * 0.5f).coerceIn(0f, 1f),
                    top = (cy - bh * 0.5f).coerceIn(0f, 1f),
                    right = (cx + bw * 0.5f).coerceIn(0f, 1f),
                    bottom = (cy + bh * 0.5f).coerceIn(0f, 1f)
                )
                if (!lb.isValidBox) continue
                val origBox = PersonMemoryEngine.FaceBox(
                    left = ((lb.left * inW - snap.padX) * invDrawW).coerceIn(0f, 1f),
                    top = ((lb.top * inH - snap.padY) * invDrawH).coerceIn(0f, 1f),
                    right = ((lb.right * inW - snap.padX) * invDrawW).coerceIn(0f, 1f),
                    bottom = ((lb.bottom * inH - snap.padY) * invDrawH).coerceIn(0f, 1f)
                )
                if (!origBox.isValidBox || origBox.width < 0.025f || origBox.height < 0.025f) continue
                val coefs = FloatArray(MASK_PROTO_CHANNELS) { c ->
                    readDequantized(maskCoefsBuf, mSpec, c * numAnchors + a)
                }
                rawAll.add(RawInstance(a, bestCls, bestSc, lb, origBox, coefs))
            }

            if (rawAll.isEmpty()) return null
            // Per-class NMS so a cup held in front of a person BOTH survive!
            val keptAll = ArrayList<RawInstance>(20)
            for (group in rawAll.groupBy { it.classId }.values) {
                keptAll.addAll(nmsInstances(group, iouThreshold = 0.50f, maxKeep = 8))
            }

            // Evaluate actual 160x160 pixel mask right at (nx, ny) for every box containing the tap
            val pW = snap.protoW
            val pH = snap.protoH
            val pC = snap.protoChannels
            val pSpec = snap.protosSpec
            val pBuf = snap.protosBuf
            val isInt8Proto = pSpec.dataType == DataType.INT8
            val protoScale = pSpec.scale
            val protoZp = pSpec.zeroPoint
            val invIn = 1f / inW.toFloat().coerceAtLeast(1f)
            val tapProtoX = (((snap.padX + nx * snap.drawW) * invIn) * pW - 0.5f).roundToInt().coerceIn(0, pW - 1)
            val tapProtoY = (((snap.padY + ny * snap.drawH) * invIn) * pH - 0.5f).roundToInt().coerceIn(0, pH - 1)

            fun tapMaskProb(inst: RawInstance): Float {
                var bestP = 0f
                val y0 = (tapProtoY - 1).coerceAtLeast(0)
                val y1 = (tapProtoY + 1).coerceAtMost(pH - 1)
                val x0 = (tapProtoX - 1).coerceAtLeast(0)
                val x1 = (tapProtoX + 1).coerceAtMost(pW - 1)
                for (py in y0..y1) {
                    for (px in x0..x1) {
                        val baseOff = (py * pW + px) * pC
                        var dot = 0f
                        if (isInt8Proto) {
                            for (c in 0 until pC) {
                                dot += ((pBuf.get(baseOff + c).toInt() - protoZp) * protoScale) * inst.maskCoefs[c]
                            }
                        } else {
                            for (c in 0 until pC) {
                                dot += readDequantized(pBuf, pSpec, baseOff + c) * inst.maskCoefs[c]
                            }
                        }
                        val p = sigmoid(dot)
                        if (p > bestP) bestP = p
                    }
                }
                return bestP
            }

            // Pick the most specific (smallest foreground) high-confidence instance whose mask hits the tap
            val covering = keptAll.mapNotNull { inst ->
                val b = inst.origBox
                if (nx !in (b.left - 0.015f)..(b.right + 0.015f) || ny !in (b.top - 0.015f)..(b.bottom + 0.015f)) {
                    return@mapNotNull null
                }
                if (b.area > 0.90f) return@mapNotNull null
                val maskP = tapMaskProb(inst)
                if (maskP < 0.34f) return@mapNotNull null
                // Slight penalty for giant background furniture (bed=59, dining table=60, couch=57) when
                // a distinct person/pet/object sits right on top of them
                val bgFurniturePenalty = if (inst.classId in setOf(57, 59, 60) && b.area > 0.32f) 0.28f else 0f
                val specificity = (1f - b.area.coerceIn(0f, 0.9f)) * 0.45f +
                    inst.score * 0.35f +
                    maskP * 0.25f -
                    bgFurniturePenalty
                inst to specificity
            }
            val winner = covering.maxByOrNull { it.second }?.first ?: return null

            // Collect nearby distinct neighbor boxes (other people/pets/separate objects) for
            // negative prompt separation. Crucially, when lifting a PERSON, do NOT treat handheld
            // props/accessories sitting inside their body/hands (laptop, phone, cup, backpack, bag,
            // book, tie, etc.) as negative exclusions — otherwise lifting a person holding a laptop
            // punches a rectangular hole right through their chest and fingers!
            val pad = 0.08f
            val winnerIsPerson = winner.classId == COCO_CLASS_PERSON
            val neighborInstances = keptAll
                .asSequence()
                .filter { other ->
                    if (other === winner) return@filter false
                    val ob = other.origBox
                    val wb = winner.origBox
                    if (PersonMemoryEngine.computeIoU(ob, wb) >= 0.52f) return@filter false
                    val near = ob.right >= wb.left - pad &&
                        ob.left <= wb.right + pad &&
                        ob.bottom >= wb.top - pad &&
                        ob.top <= wb.bottom + pad
                    if (!near) return@filter false
                    if (winnerIsPerson && other.classId != COCO_CLASS_PERSON && other.classId !in COCO_ANIMAL_CLASSES) {
                        val ix0 = max(ob.left, wb.left)
                        val iy0 = max(ob.top, wb.top)
                        val ix1 = min(ob.right, wb.right)
                        val iy1 = min(ob.bottom, wb.bottom)
                        val interArea = (ix1 - ix0).coerceAtLeast(0f) * (iy1 - iy0).coerceAtLeast(0f)
                        val containment = interArea / ob.area.coerceAtLeast(1e-5f)
                        if (containment >= 0.40f) return@filter false
                    }
                    true
                }
                .sortedByDescending { it.score }
                .take(4)
                .toList()
            val neighbors = neighborInstances.map { it.origBox }

            fun maskProbForInstanceAtNorm(inst: RawInstance, gx: Float, gy: Float): Float {
                val px = (((snap.padX + gx.coerceIn(0f, 1f) * snap.drawW) * invIn) * pW - 0.5f)
                    .roundToInt().coerceIn(0, pW - 1)
                val py = (((snap.padY + gy.coerceIn(0f, 1f) * snap.drawH) * invIn) * pH - 0.5f)
                    .roundToInt().coerceIn(0, pH - 1)
                val baseOff = (py * pW + px) * pC
                var dot = 0f
                if (isInt8Proto) {
                    for (c in 0 until pC) {
                        dot += ((pBuf.get(baseOff + c).toInt() - protoZp) * protoScale) * inst.maskCoefs[c]
                    }
                } else {
                    for (c in 0 until pC) {
                        dot += readDequantized(pBuf, pSpec, baseOff + c) * inst.maskCoefs[c]
                    }
                }
                return sigmoid(dot)
            }

            // Reconstruct full-frame 128x128 YOLO11m-seg instance mask (carved against overlapping
            // neighbors at pixel level) so EdgeSAM & RMBG-1.4 fusion preserve outstretched arms, hands,
            // cat ears, paws, and tails without leaking onto touching people!
            val wb = winner.origBox
            val maskW = 128
            val maskH = 128
            val winnerMask = FloatArray(maskW * maskH)
            val gxMin = (wb.left - 0.02f).coerceIn(0f, 1f)
            val gxMax = (wb.right + 0.02f).coerceIn(0f, 1f)
            val gyMin = (wb.top - 0.02f).coerceIn(0f, 1f)
            val gyMax = (wb.bottom + 0.02f).coerceIn(0f, 1f)
            val mx0 = (gxMin * (maskW - 1)).toInt().coerceIn(0, maskW - 1)
            val mx1 = kotlin.math.ceil(gxMax * (maskW - 1)).toInt().coerceIn(mx0, maskW - 1)
            val my0 = (gyMin * (maskH - 1)).toInt().coerceIn(0, maskH - 1)
            val my1 = kotlin.math.ceil(gyMax * (maskH - 1)).toInt().coerceIn(my0, maskH - 1)
            val invMaskW = 1f / (maskW - 1).toFloat()
            val invMaskH = 1f / (maskH - 1).toFloat()
            for (my in my0..my1) {
                val gy = my * invMaskH
                val row = my * maskW
                for (mx in mx0..mx1) {
                    val gx = mx * invMaskW
                    var wProb = maskProbForInstanceAtNorm(winner, gx, gy)
                    if (wProb >= 0.15f && neighborInstances.isNotEmpty()) {
                        for (nbInst in neighborInstances) {
                            val nb = nbInst.origBox
                            if (gx in (nb.left - 0.01f)..(nb.right + 0.01f) &&
                                gy in (nb.top - 0.01f)..(nb.bottom + 0.01f)
                            ) {
                                val nbProb = maskProbForInstanceAtNorm(nbInst, gx, gy)
                                if (nbProb > wProb + 0.08f) {
                                    wProb = 0f
                                    break
                                }
                            }
                        }
                    }
                    winnerMask[row + mx] = wProb
                }
            }

            // Context-aware extremity & torso point scanner over winnerMask: places EdgeSAM prompts
            // right on actual upper-left/right ears/crown, outstretched arms/tail, torso, and paws!
            val winnerIsAnimal = winner.classId in COCO_ANIMAL_CLASSES
            val bw = wb.width.coerceAtLeast(1e-4f)
            val bh = wb.height.coerceAtLeast(1e-4f)
            fun findBestMaskPointInZone(
                u0: Float,
                v0: Float,
                u1: Float,
                v1: Float,
                preferExtreme: Int
            ): Pair<Float, Float>? {
                val x0F = (wb.left + bw * u0).coerceIn(0f, 1f)
                val x1F = (wb.left + bw * u1).coerceIn(x0F, 1f)
                val y0F = (wb.top + bh * v0).coerceIn(0f, 1f)
                val y1F = (wb.top + bh * v1).coerceIn(y0F, 1f)
                val zx0 = (x0F * (maskW - 1)).roundToInt().coerceIn(0, maskW - 1)
                val zx1 = (x1F * (maskW - 1)).roundToInt().coerceIn(zx0, maskW - 1)
                val zy0 = (y0F * (maskH - 1)).roundToInt().coerceIn(0, maskH - 1)
                val zy1 = (y1F * (maskH - 1)).roundToInt().coerceIn(zy0, maskH - 1)
                val targetCx = (x0F + x1F) * 0.5f
                val targetCy = (y0F + y1F) * 0.5f
                var bestScore = Float.NEGATIVE_INFINITY
                var bestPt: Pair<Float, Float>? = null
                for (my in zy0..zy1) {
                    val gy = my * invMaskH
                    val row = my * maskW
                    for (mx in zx0..zx1) {
                        val prob = winnerMask[row + mx]
                        val minProb = when (preferExtreme) {
                            1 -> if (winnerIsAnimal) 0.46f else 0.56f
                            2, 3 -> 0.74f
                            else -> 0.70f
                        }
                        if (prob < minProb) continue
                        val gx = mx * invMaskW
                        val inNeighbor = neighbors.any { nb ->
                            gx in (nb.left + 0.01f)..(nb.right - 0.01f) &&
                                gy in (nb.top + 0.01f)..(nb.bottom - 0.01f)
                        }
                        if (inNeighbor) continue
                        val score = when (preferExtreme) {
                            1 -> (1f - (gy - y0F) / bh.coerceAtLeast(1e-3f)) * 0.65f + prob * 0.35f
                            2 -> (1f - (gx - x0F) / bw.coerceAtLeast(1e-3f)) * 0.65f + prob * 0.35f
                            3 -> ((gx - x0F) / bw.coerceAtLeast(1e-3f)) * 0.65f + prob * 0.35f
                            else -> prob - hypot((gx - targetCx).toDouble(), (gy - targetCy).toDouble()).toFloat() * 0.35f
                        }
                        if (score > bestScore) {
                            bestScore = score
                            bestPt = gx to gy
                        }
                    }
                }
                return bestPt
            }

            val maxCorePoints = if (winnerIsAnimal) 6 else 5
            val corePoints = ArrayList<Pair<Float, Float>>(maxCorePoints)
            val zoneCandidates = listOfNotNull(
                findBestMaskPointInZone(0.05f, 0.02f, 0.50f, 0.30f, preferExtreme = 1),
                findBestMaskPointInZone(0.50f, 0.02f, 0.95f, 0.30f, preferExtreme = 1),
                findBestMaskPointInZone(0.02f, 0.15f, 0.34f, 0.85f, preferExtreme = 2),
                findBestMaskPointInZone(0.66f, 0.15f, 0.98f, 0.85f, preferExtreme = 3),
                findBestMaskPointInZone(0.25f, 0.36f, 0.75f, 0.64f, preferExtreme = 0),
                findBestMaskPointInZone(0.20f, 0.66f, 0.80f, 0.94f, preferExtreme = 0)
            )
            val minSep = max(0.04f, minOf(bw, bh) * 0.18f)
            for ((px, py) in zoneCandidates) {
                if (corePoints.size >= maxCorePoints) break
                if (hypot((px - nx).toDouble(), (py - ny).toDouble()).toFloat() < minSep) continue
                if (corePoints.any { hypot((it.first - px).toDouble(), (it.second - py).toDouble()).toFloat() < minSep }) {
                    continue
                }
                corePoints.add(px to py)
            }

            return DetectedTapObject(
                box = winner.origBox,
                cocoClassId = winner.classId,
                score = winner.score,
                isPerson = winner.classId == COCO_CLASS_PERSON,
                isAnimal = winnerIsAnimal,
                neighborBoxes = neighbors,
                corePositivePoints = corePoints,
                instanceMask = winnerMask,
                maskWidth = maskW,
                maskHeight = maskH
            )
        }
    }

    private fun decodeCompactPersonMaskLocked(
        snap: InferenceSnapshot,
        inst: RawInstance,
        gridSize: Int = PERSON_COMPACT_MASK_GRID
    ): FloatArray? {
        val b = inst.origBox
        if (!b.isValidBox || gridSize < 4) return null
        val out = FloatArray(gridSize * gridSize)
        val pW = snap.protoW
        val pH = snap.protoH
        val pC = snap.protoChannels
        val invIn = 1f / snap.inputSize.toFloat().coerceAtLeast(1f)
        for (gy in 0 until gridSize) {
            val ny = b.top + ((gy + 0.5f) / gridSize) * b.height
            val py = (((snap.padY + ny * snap.drawH) * invIn) * pH).toInt().coerceIn(0, pH - 1)
            val rowOff = gy * gridSize
            for (gx in 0 until gridSize) {
                val nx = b.left + ((gx + 0.5f) / gridSize) * b.width
                val px = (((snap.padX + nx * snap.drawW) * invIn) * pW).toInt().coerceIn(0, pW - 1)
                val base = (py * pW + px) * pC
                var logit = 0f
                for (c in 0 until pC) {
                    logit += inst.maskCoefs[c] * readDequantized(snap.protosBuf, snap.protosSpec, base + c)
                }
                out[rowOff + gx] = (1f / (1f + exp(-logit.coerceIn(-12f, 12f))))
            }
        }
        return out
    }

    /**
     * Runs a single fast YOLO11-seg scene pass returning all detected `person` (with lightweight
     * `24×24` pixel instance masks decoded in `< 0.04 ms/person` from the already-computed proto
     * tensor), `animal`, and `teddy bear / plush` instances. Cached weakly on [bitmap]!
     */
    fun analyzeScene(bitmap: Bitmap): SceneOverview? {
        if (bitmap.width < 48 || bitmap.height < 48) return null
        if (!ensureInitialized()) return null
        synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.22f,
                minPersonScore = 0.24f,
                minTeddyScore = 0.35f
            ) ?: return null
            return SceneOverview(
                persons = snap.persons.map { inst ->
                    val pMask = decodeCompactPersonMaskLocked(snap, inst)
                    ScenePerson(
                        box = inst.origBox,
                        score = inst.score,
                        mask = pMask,
                        maskWidth = if (pMask != null) PERSON_COMPACT_MASK_GRID else 0,
                        maskHeight = if (pMask != null) PERSON_COMPACT_MASK_GRID else 0
                    )
                },
                animals = snap.animals.map { SceneAnimal(it.origBox, it.score, it.classId) },
                teddyBears = snap.teddyBears.map { ScenePerson(it.origBox, it.score) },
                petHeads = snap.petHeads.map { SceneAnimal(it.origBox, it.score, it.classId) },
                foregroundObjects = snap.foregroundObjects.map { inst ->
                    val oMask = decodeCompactPersonMaskLocked(snap, inst, gridSize = FOREGROUND_OBJECT_MASK_GRID)
                    SceneForegroundObject(
                        classId = inst.classId,
                        label = FOREGROUND_OBJECT_LABELS[inst.classId] ?: "object",
                        score = inst.score,
                        box = inst.origBox,
                        mask = oMask,
                        maskW = if (oMask != null) FOREGROUND_OBJECT_MASK_GRID else 0,
                        maskH = if (oMask != null) FOREGROUND_OBJECT_MASK_GRID else 0
                    )
                },
                affordanceObjects = snap.affordanceObjects.map { inst ->
                    AffordanceObject(
                        cocoClassId = inst.classId,
                        label = AFFORDANCE_OBJECT_LABELS[inst.classId] ?: "object",
                        score = inst.score,
                        box = inst.origBox
                    )
                }
            )
        }
    }

    /** A face printed on an object can satisfy both face detectors and the landmark model. */
    internal fun findFacesOnObjects(
        bitmap: Bitmap,
        faces: List<PersonMemoryEngine.FaceBox>,
        hasToyCue: Boolean
    ): Set<PersonMemoryEngine.FaceBox> = synchronized(inferenceLock) {
        if (faces.isEmpty() || !ensureInitialized()) return@synchronized emptySet()
        val snap = runInferenceLocked(bitmap, 0.22f, 0.30f, if (hasToyCue) 0.22f else 0.28f)
            ?: return@synchronized emptySet()
        val persons = snap.persons.map { ScenePerson(it.origBox, it.score) }
        val found = mutableSetOf<PersonMemoryEngine.FaceBox>()
        val allowTeddySurfaceVeto = hasToyCue && !(persons.size >= 2 && faces.size >= 3)
        val objects = if (allowTeddySurfaceVeto) snap.printSurfaces + snap.teddyBears else snap.printSurfaces
        for (surface in objects) {
            val box = surface.origBox
            val isScreenOrBookSurface = surface.classId == COCO_CLASS_TV ||
                surface.classId == COCO_CLASS_LAPTOP ||
                surface.classId == COCO_CLASS_CELL_PHONE ||
                surface.classId == COCO_CLASS_BOOK
            val covered = faces.filter { face ->
                if (!face.isValidBox || boxIntersectionArea(face, box) < face.area * 0.95f) return@filter false
                // A living person standing IN FRONT of a TV/book extends well outside the screen bezel,
                // whereas a TV actor or book-cover portrait's YOLO person box sits inside the surface!
                val matchingLivingOutsideSurface = persons.any { p ->
                    p.score >= 0.45f &&
                        faceMatchesPersonHeadZone(face, p.box) &&
                        (!isScreenOrBookSurface ||
                            (boxIntersectionArea(p.box, box) / p.box.area.coerceAtLeast(1e-6f)) < 0.82f)
                }
                if (matchingLivingOutsideSurface) return@filter false
                // Sample foreground pixels across the face. The enclosing rectangle can
                // also contain people standing beside the object or crossing in front of it.
                var logitSum = 0f
                var centerLogit = 0f
                var positiveSamples = 0
                var sampleCount = 0
                for (u in SURFACE_SAMPLES) for (v in SURFACE_SAMPLES) {
                    val x = face.left + u * face.width
                    val y = face.top + v * face.height
                    val px = ((snap.padX + x * snap.drawW) * snap.protoW / snap.inputSize).toInt().coerceIn(0, snap.protoW - 1)
                    val py = ((snap.padY + y * snap.drawH) * snap.protoH / snap.inputSize).toInt().coerceIn(0, snap.protoH - 1)
                    val base = (py * snap.protoW + px) * snap.protoChannels
                    var logit = 0f
                    for (c in surface.maskCoefs.indices) {
                        logit += surface.maskCoefs[c] * readDequantized(snap.protosBuf, snap.protosSpec, base + c)
                    }
                    if (logit >= 0.0f) positiveSamples++
                    if (u == 0.50f && v == 0.50f) centerLogit = logit
                    logitSum += logit
                    sampleCount++
                }
                positiveSamples >= sampleCount - 1 &&
                    centerLogit >= 0.85f &&
                    (logitSum / sampleCount.coerceAtLeast(1)) >= 0.85f
            }
            if (surface.classId == COCO_CLASS_BUS) {
                found += covered.filter { isFaceInVehicleAdRow(it, covered, box) }
            } else {
                found += covered
            }
        }
        found
    }

    /**
     * Reuses the cached YOLO11-seg snapshot (`0 ms` neural cost) to flag pets depicted inside a
     * TV, laptop, phone screen, or printed book/poster surface so screen/calendar animals never
     * pollute the user's real Pets clusters.
     */
    internal fun findPetsOnPrintSurfaces(
        bitmap: Bitmap,
        petBoxes: List<PersonMemoryEngine.FaceBox>
    ): Set<PersonMemoryEngine.FaceBox> = synchronized(inferenceLock) {
        if (petBoxes.isEmpty() || !ensureInitialized()) return@synchronized emptySet()
        val snap = runInferenceLocked(bitmap, 0.22f, 0.30f, 0.28f) ?: return@synchronized emptySet()
        val surfaces = snap.printSurfaces.filter {
            it.classId == COCO_CLASS_TV ||
                it.classId == COCO_CLASS_LAPTOP ||
                it.classId == COCO_CLASS_CELL_PHONE ||
                it.classId == COCO_CLASS_BOOK ||
                it.classId == COCO_CLASS_CUP
        }
        if (surfaces.isEmpty()) return@synchronized emptySet()
        val found = mutableSetOf<PersonMemoryEngine.FaceBox>()
        for (surface in surfaces) {
            val sBox = surface.origBox
            for (pet in petBoxes) {
                if (!pet.isValidBox) continue
                val containment = boxIntersectionArea(pet, sBox) / pet.area.coerceAtLeast(1e-6f)
                if (containment < 0.86f) continue
                var logitSum = 0f
                var positive = 0
                var total = 0
                for (u in SURFACE_SAMPLES) for (v in SURFACE_SAMPLES) {
                    val x = pet.left + u * pet.width
                    val y = pet.top + v * pet.height
                    val px = ((snap.padX + x * snap.drawW) * snap.protoW / snap.inputSize).toInt().coerceIn(0, snap.protoW - 1)
                    val py = ((snap.padY + y * snap.drawH) * snap.protoH / snap.inputSize).toInt().coerceIn(0, snap.protoH - 1)
                    val base = (py * snap.protoW + px) * snap.protoChannels
                    var logit = 0f
                    for (c in surface.maskCoefs.indices) {
                        logit += surface.maskCoefs[c] * readDequantized(snap.protosBuf, snap.protosSpec, base + c)
                    }
                    if (logit >= 0f) positive++
                    logitSum += logit
                    total++
                }
                if (positive >= total - 1 && (logitSum / total.coerceAtLeast(1)) >= 0.85f) {
                    found.add(pet)
                }
            }
        }
        found
    }

    /**
     * Locates pixel-tight individual animal bounding boxes on [bitmap], cleanly separated from
     * any human owners (`COCO person=0`), peer pets, and high-contrast background rims!
     */
    fun detectAnimalRegions(
        bitmap: Bitmap,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        allowedCocoClasses: IntArray? = null
    ): List<SemanticAnimalRegion> {
        if (bitmap.width < 32 || bitmap.height < 32) return emptyList()
        if (!ensureInitialized()) return emptyList()

        synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.22f,
                minPersonScore = 0.30f
            ) ?: return emptyList()
            if (snap.animals.isEmpty()) return emptyList()

            val out = ArrayList<SemanticAnimalRegion>(snap.animals.size)
            for (inst in snap.animals) {
                if (allowedCocoClasses != null && inst.classId !in allowedCocoClasses) continue
                val traced = decodeAndTraceInstanceLocked(snap, bitmap, inst, humanFaceBoxes)
                val box = traced?.tightBox ?: inst.origBox
                if (!box.isValidBox || box.width < 0.045f || box.height < 0.045f) continue
                val rawProtoMax = max(
                    box.width * snap.drawW * snap.protoW / snap.inputSize.toFloat().coerceAtLeast(1f),
                    box.height * snap.drawH * snap.protoH / snap.inputSize.toFloat().coerceAtLeast(1f)
                )
                out.add(
                    SemanticAnimalRegion(
                        box = box,
                        areaFraction = box.area,
                        meanAnimalProb = inst.score,
                        seedNormX = box.centerX,
                        seedNormY = box.centerY,
                        cocoClassId = inst.classId,
                        foregroundMask = traced?.foregroundMask,
                        maskWidth = traced?.maskWidth ?: 0,
                        maskHeight = traced?.maskHeight ?: 0,
                        rawProtoMaxDimPx = rawProtoMax
                    )
                )
            }
            return out.sortedByDescending { it.meanAnimalProb * (0.4f + it.areaFraction) }
        }
    }

    /**
     * Runs zoomed YOLOv8n-seg inside [cropBox] (normalized `[0..1]`) to recover small or
     * camouflaged pets (such as green parrots perched on a shoulder against green palm leaves, or
     * two birds sitting side-by-side on a hand/arm!) that scored below threshold at full-frame
     * 640×640 resolution, mapping all detected animal boxes & masks cleanly back into full-photo
     * coordinates with human hands/arms/hair (`person=0`) subtracted.
     */
    fun detectAnimalRegionsInCrop(
        bitmap: Bitmap,
        cropBox: PersonMemoryEngine.FaceBox,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        minAnimalScore: Float = 0.14f,
        allowedCocoClasses: IntArray? = null
    ): List<SemanticAnimalRegion> {
        val imgW = bitmap.width
        val imgH = bitmap.height
        if (imgW < 64 || imgH < 64 || !cropBox.isValidBox) return emptyList()
        if (!ensureInitialized()) return emptyList()

        val cL = (cropBox.left * imgW).toInt().coerceIn(0, (imgW - 48).coerceAtLeast(0))
        val cT = (cropBox.top * imgH).toInt().coerceIn(0, (imgH - 48).coerceAtLeast(0))
        val cR = (cropBox.right * imgW).toInt().coerceIn(cL + 48, imgW)
        val cB = (cropBox.bottom * imgH).toInt().coerceIn(cT + 48, imgH)
        val cW = cR - cL
        val cH = cB - cT
        if (cW < 48 || cH < 48) return emptyList()

        val cropBmp = runCatching { Bitmap.createBitmap(bitmap, cL, cT, cW, cH) }.getOrNull() ?: return emptyList()
        return try {
            val humansInCrop = mapBoxesIntoCrop(humanFaceBoxes, imgW, imgH, cL, cT, cW, cH)
            synchronized(inferenceLock) {
                val snap = runInferenceLocked(
                    bitmap = cropBmp,
                    minAnimalScore = minAnimalScore,
                    minPersonScore = 0.25f
                ) ?: return@synchronized emptyList()
                if (snap.animals.isEmpty()) return@synchronized emptyList()

                val invW = 1f / imgW.toFloat()
                val invH = 1f / imgH.toFloat()
                val out = ArrayList<SemanticAnimalRegion>(snap.animals.size)
                for (inst in snap.animals) {
                    if (allowedCocoClasses != null && inst.classId !in allowedCocoClasses) continue
                    // A zoom window can cut through a sleeping animal. Its head alone
                    // must not replace the complete instance already found in the photo.
                    val b = inst.origBox
                    if ((cL > 0 && b.left * cW < 4f) || (cT > 0 && b.top * cH < 4f) ||
                        (cR < imgW && (1f - b.right) * cW < 4f) ||
                        (cB < imgH && (1f - b.bottom) * cH < 4f)) continue
                    val traced = decodeAndTraceInstanceLocked(snap, cropBmp, inst, humansInCrop)
                    val localBox = traced?.tightBox ?: inst.origBox
                    val fullBox = PersonMemoryEngine.FaceBox(
                        left = ((cL + localBox.left * cW) * invW).coerceIn(0f, 1f),
                        top = ((cT + localBox.top * cH) * invH).coerceIn(0f, 1f),
                        right = ((cL + localBox.right * cW) * invW).coerceIn(0f, 1f),
                        bottom = ((cT + localBox.bottom * cH) * invH).coerceIn(0f, 1f)
                    )
                    if (!fullBox.isValidBox || fullBox.width < 0.045f || fullBox.height < 0.045f) continue
                    out.add(
                        SemanticAnimalRegion(
                            box = fullBox,
                            areaFraction = fullBox.area,
                            meanAnimalProb = inst.score,
                            seedNormX = fullBox.centerX,
                            seedNormY = fullBox.centerY,
                            cocoClassId = inst.classId,
                            foregroundMask = traced?.foregroundMask,
                            maskWidth = traced?.maskWidth ?: 0,
                            maskHeight = traced?.maskHeight ?: 0
                        )
                    )
                }
                out.sortedByDescending { it.meanAnimalProb * (0.4f + it.areaFraction) }
            }
        } finally {
            if (cropBmp !== bitmap) cropBmp.recycle()
        }
    }

    /**
     * Rasterizes the union of all YOLOv8n-seg `COCO person=0` foreground instance masks (head,
     * hair, shoulders, coat, hands, wrists, forearms) over normalized region `[roiL..roiR, roiT..roiB]`
     * onto an `outW × outH` float array `[0..1]`, reusing the cached inference snapshot in < 2ms.
     * Used by Tier-2 fallback silhouettes so non-COCO or camouflaged pet contours NEVER swallow
     * a person's hair, hand, or arm!
     */
    fun extractPersonForegroundMask(
        bitmap: Bitmap,
        roiL: Float,
        roiT: Float,
        roiR: Float,
        roiB: Float,
        outW: Int,
        outH: Int
    ): FloatArray? {
        if (outW < 8 || outH < 8 || roiR <= roiL || roiB <= roiT) return null
        if (!ensureInitialized()) return null
        synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.22f,
                minPersonScore = 0.25f
            ) ?: return null
            if (snap.persons.isEmpty()) return null
            val overlappingPersons = snap.persons.filter { p ->
                p.origBox.right > roiL && p.origBox.left < roiR &&
                    p.origBox.bottom > roiT && p.origBox.top < roiB
            }
            if (overlappingPersons.isEmpty()) return null

            val pW = snap.protoW
            val pH = snap.protoH
            val pC = snap.protoChannels
            val pSpec = snap.protosSpec
            val pBuf = snap.protosBuf
            val isInt8Proto = pSpec.dataType == DataType.INT8
            val protoScale = pSpec.scale
            val protoZp = pSpec.zeroPoint
            val invInputSize = 1f / snap.inputSize.toFloat().coerceAtLeast(1f)
            val roiNormW = (roiR - roiL).coerceAtLeast(1e-4f)
            val roiNormH = (roiB - roiT).coerceAtLeast(1e-4f)

            fun evalDot(px: Int, py: Int, coefs: FloatArray): Float {
                val baseOff = (py * pW + px) * pC
                var dot = 0f
                if (isInt8Proto) {
                    for (c in 0 until pC) {
                        dot += ((pBuf.get(baseOff + c).toInt() - protoZp) * protoScale) * coefs[c]
                    }
                } else {
                    for (c in 0 until pC) {
                        dot += readDequantized(pBuf, pSpec, baseOff + c) * coefs[c]
                    }
                }
                return dot
            }

            fun bilinear(fx: Float, fy: Float, coefs: FloatArray): Float {
                val x0 = fx.toInt().coerceIn(0, pW - 1)
                val y0 = fy.toInt().coerceIn(0, pH - 1)
                val x1 = (x0 + 1).coerceAtMost(pW - 1)
                val y1 = (y0 + 1).coerceAtMost(pH - 1)
                val wx = (fx - x0).coerceIn(0f, 1f)
                val wy = (fy - y0).coerceIn(0f, 1f)
                val d00 = evalDot(x0, y0, coefs)
                val d10 = if (x1 != x0) evalDot(x1, y0, coefs) else d00
                val d01 = if (y1 != y0) evalDot(x0, y1, coefs) else d00
                val d11 = if (x1 != x0 && y1 != y0) evalDot(x1, y1, coefs) else if (x1 != x0) d10 else d01
                val top = d00 + (d10 - d00) * wx
                val bot = d01 + (d11 - d01) * wx
                return sigmoid(top + (bot - top) * wy)
            }

            val mask = FloatArray(outW * outH)
            for (ry in 0 until outH) {
                val normY = roiT + ((ry + 0.5f) / outH.toFloat()) * roiNormH
                val letterY = (snap.padY + normY * snap.drawH) * invInputSize
                val protoFy = (letterY * pH - 0.5f).coerceIn(0f, (pH - 1).toFloat())
                val rowOff = ry * outW
                for (rx in 0 until outW) {
                    val normX = roiL + ((rx + 0.5f) / outW.toFloat()) * roiNormW
                    val letterX = (snap.padX + normX * snap.drawW) * invInputSize
                    val protoFx = (letterX * pW - 0.5f).coerceIn(0f, (pW - 1).toFloat())
                    var maxP = 0f
                    for (person in overlappingPersons) {
                        val plb = person.letterboxBox
                        if (letterX < plb.left || letterX > plb.right || letterY < plb.top || letterY > plb.bottom) continue
                        val pp = bilinear(protoFx, protoFy, person.maskCoefs)
                        if (pp > maxP) maxP = pp
                    }
                    mask[rowOff + rx] = maxP
                }
            }
            return mask
        }
    }

    private fun mapBoxesIntoCrop(
        boxes: List<PersonMemoryEngine.FaceBox>,
        imgW: Int,
        imgH: Int,
        cropL: Int,
        cropT: Int,
        cropW: Int,
        cropH: Int
    ): List<PersonMemoryEngine.FaceBox> = boxes.mapNotNull { hf ->
        val b = PersonMemoryEngine.FaceBox(
            left = ((hf.left * imgW - cropL) / cropW.toFloat()).coerceIn(0f, 1f),
            top = ((hf.top * imgH - cropT) / cropH.toFloat()).coerceIn(0f, 1f),
            right = ((hf.right * imgW - cropL) / cropW.toFloat()).coerceIn(0f, 1f),
            bottom = ((hf.bottom * imgH - cropT) / cropH.toFloat()).coerceIn(0f, 1f)
        )
        b.takeIf { it.width >= 0.02f && it.height >= 0.02f }
    }

    /**
     * Two-stage high-precision animal instance silhouette extraction for [targetBox] on [bitmap]:
     *  - **Stage 1A (Full-Photo Instance Lock):** runs YOLOv8n-seg at 640×640 on the photo, finds
     *    the exact animal instance overlapping [targetBox] (even if [targetBox] is an old loose
     *    legacy box spanning owner + pet + background!), and cleanly subtracts any touching person!
     *  - **Stage 1B (Zoomed Sub-Region Rescue):** if full-frame YOLOv8n-seg missed a camouflaged
     *    or small bird/pet (e.g. green parrot perched on a shoulder against green palm fronds or on
     *    a hand!), zooms straight into non-human sub-regions of [targetBox] at full 640×640 so the
     *    pet becomes 2–3× larger and gets pixel-tight segmentation with `person=0` cleanly carved out!
     *  - **Stage 2 (Zoomed Crop Refinement):** if the localized animal occupies `< 52%` of the
     *    photo, crops tightly around ONLY that animal (+26% padding) and runs YOLOv8n-seg a second
     *    time so the full 160×160 mask concentrates on wings, beak, ears, tail, and paws!
     */
    fun extractAnimalSilhouetteForPhoto(
        bitmap: Bitmap,
        targetBox: PersonMemoryEngine.FaceBox,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        expectedClass: Int? = null,
        allowedClasses: IntArray? = null
    ): TracedAnimalResult? {
        val imgW = bitmap.width
        val imgH = bitmap.height
        if (imgW < 48 || imgH < 48 || !targetBox.isValidBox) return null
        if (!ensureInitialized()) return null

        fun matchesClass(classId: Int): Boolean = when {
            allowedClasses != null -> classId in allowedClasses
            expectedClass != null -> classId == expectedClass
            else -> true
        }

        val stage1Full: TracedAnimalResult? = synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.14f,
                minPersonScore = 0.26f
            ) ?: return@synchronized null
            val chosen = selectBestAnimalInstance(
                instances = snap.animals.filter { matchesClass(it.classId) },
                boxOf = { it.origBox },
                scoreOf = { it.score },
                targetBox = targetBox
            ) ?: return@synchronized null
            decodeAndTraceInstanceLocked(snap, bitmap, chosen, humanFaceBoxes)
        }

        // Stage 1B: If full-frame missed a camouflaged/small bird/pet inside targetBox (e.g. green
        // parrot against green greenhouse palms or perched on a hand), run zoomed YOLOv8n-seg on
        // focused human-avoiding sub-crops of targetBox!
        val stage1: TracedAnimalResult = stage1Full ?: run {
            val searchCrops = computeZoomedAnimalSearchCrops(targetBox, humanFaceBoxes)
            var bestZoomed: TracedAnimalResult? = null
            var bestZoomedRank = 0f
            val invW = 1f / imgW.toFloat()
            val invH = 1f / imgH.toFloat()

            for (crop in searchCrops) {
                val cL = (crop.left * imgW).toInt().coerceIn(0, (imgW - 48).coerceAtLeast(0))
                val cT = (crop.top * imgH).toInt().coerceIn(0, (imgH - 48).coerceAtLeast(0))
                val cR = (crop.right * imgW).toInt().coerceIn(cL + 48, imgW)
                val cB = (crop.bottom * imgH).toInt().coerceIn(cT + 48, imgH)
                val cW = cR - cL
                val cH = cB - cT
                if (cW < 48 || cH < 48) continue
                val cropBmp = runCatching { Bitmap.createBitmap(bitmap, cL, cT, cW, cH) }.getOrNull() ?: continue
                try {
                    val targetInCrop = PersonMemoryEngine.FaceBox(
                        left = ((targetBox.left * imgW - cL) / cW.toFloat()).coerceIn(0f, 1f),
                        top = ((targetBox.top * imgH - cT) / cH.toFloat()).coerceIn(0f, 1f),
                        right = ((targetBox.right * imgW - cL) / cW.toFloat()).coerceIn(0f, 1f),
                        bottom = ((targetBox.bottom * imgH - cT) / cH.toFloat()).coerceIn(0f, 1f)
                    )
                    val humansInCrop = mapBoxesIntoCrop(humanFaceBoxes, imgW, imgH, cL, cT, cW, cH)
                    synchronized(inferenceLock) {
                        val snapZ = runInferenceLocked(
                            bitmap = cropBmp,
                            minAnimalScore = 0.11f,
                            minPersonScore = 0.24f
                        ) ?: return@synchronized
                        val chosenZ = selectBestAnimalInstance(
                            instances = snapZ.animals.filter { matchesClass(it.classId) },
                            boxOf = { it.origBox },
                            scoreOf = { it.score },
                            targetBox = targetInCrop
                        ) ?: return@synchronized
                        val tracedZ = decodeAndTraceInstanceLocked(snapZ, cropBmp, chosenZ, humansInCrop)
                            ?: return@synchronized
                        val fullPts = tracedZ.contourNormalized.map { pt ->
                            FaceClusteringEngine.Point2D(
                                x = ((cL + pt.x * cW) * invW).coerceIn(0f, 1f),
                                y = ((cT + pt.y * cH) * invH).coerceIn(0f, 1f)
                            )
                        }
                        if (fullPts.size < 12) return@synchronized
                        val fullTight = PersonMemoryEngine.FaceBox(
                            left = fullPts.minOf { it.x },
                            top = fullPts.minOf { it.y },
                            right = fullPts.maxOf { it.x },
                            bottom = fullPts.maxOf { it.y }
                        )
                        if (!fullTight.isValidBox || fullTight.width < 0.04f || fullTight.height < 0.04f) return@synchronized
                        val interArea = boxIntersectionArea(fullTight, targetBox)
                        val containment = interArea / fullTight.area.coerceAtLeast(1e-6f)
                        val iou = PersonMemoryEngine.computeIoU(fullTight, targetBox)
                        if (iou < 0.04f && containment < 0.45f) return@synchronized
                        val rank = chosenZ.score * 0.60f + containment * 0.25f + iou * 0.25f
                        if (rank > bestZoomedRank) {
                            bestZoomedRank = rank
                            bestZoomed = tracedZ.copy(
                                contourNormalized = fullPts,
                                tightBox = fullTight
                            )
                        }
                    }
                } finally {
                    if (cropBmp !== bitmap) cropBmp.recycle()
                }
            }
            bestZoomed ?: return null
        }

        // Stage 2: Zoom straight into the animal when it occupies < 52% of the photo for razor-sharp ears & paws!
        val tight = stage1.tightBox
        if (max(tight.width, tight.height) >= 0.52f || tight.width < 0.06f || tight.height < 0.06f) {
            return stage1
        }
        val padX = (tight.width * 0.26f).coerceAtLeast(0.04f)
        val padY = (tight.height * 0.26f).coerceAtLeast(0.04f)
        val s2L = ((tight.left - padX) * imgW).toInt().coerceIn(0, (imgW - 48).coerceAtLeast(0))
        val s2T = ((tight.top - padY) * imgH).toInt().coerceIn(0, (imgH - 48).coerceAtLeast(0))
        val s2R = ((tight.right + padX) * imgW).toInt().coerceIn(s2L + 48, imgW)
        val s2B = ((tight.bottom + padY) * imgH).toInt().coerceIn(s2T + 48, imgH)
        val s2W = s2R - s2L
        val s2H = s2B - s2T
        if (s2W < 48 || s2H < 48) return stage1

        val s2Bmp = runCatching { Bitmap.createBitmap(bitmap, s2L, s2T, s2W, s2H) }.getOrNull() ?: return stage1
        return try {
            synchronized(inferenceLock) {
                val snap2 = runInferenceLocked(
                    bitmap = s2Bmp,
                    minAnimalScore = 0.20f,
                    minPersonScore = 0.30f
                ) ?: return@synchronized stage1
                val targetInS2 = PersonMemoryEngine.FaceBox(
                    left = ((tight.left * imgW - s2L) / s2W.toFloat()).coerceIn(0f, 1f),
                    top = ((tight.top * imgH - s2T) / s2H.toFloat()).coerceIn(0f, 1f),
                    right = ((tight.right * imgW - s2L) / s2W.toFloat()).coerceIn(0f, 1f),
                    bottom = ((tight.bottom * imgH - s2T) / s2H.toFloat()).coerceIn(0f, 1f)
                )
                val humansInS2 = humanFaceBoxes.mapNotNull { hf ->
                    val b = PersonMemoryEngine.FaceBox(
                        left = ((hf.left * imgW - s2L) / s2W.toFloat()).coerceIn(0f, 1f),
                        top = ((hf.top * imgH - s2T) / s2H.toFloat()).coerceIn(0f, 1f),
                        right = ((hf.right * imgW - s2L) / s2W.toFloat()).coerceIn(0f, 1f),
                        bottom = ((hf.bottom * imgH - s2T) / s2H.toFloat()).coerceIn(0f, 1f)
                    )
                    b.takeIf { it.width >= 0.02f && it.height >= 0.02f }
                }
                val chosen2 = selectBestAnimalInstance(
                    instances = snap2.animals.filter { it.classId == stage1.cocoClassId },
                    boxOf = { it.origBox },
                    scoreOf = { it.score },
                    targetBox = targetInS2
                ) ?: return@synchronized stage1
                val traced2 = decodeAndTraceInstanceLocked(snap2, s2Bmp, chosen2, humansInS2) ?: return@synchronized stage1
                val invW = 1f / imgW.toFloat()
                val invH = 1f / imgH.toFloat()
                val fullPts = traced2.contourNormalized.map { pt ->
                    FaceClusteringEngine.Point2D(
                        x = ((s2L + pt.x * s2W) * invW).coerceIn(0f, 1f),
                        y = ((s2T + pt.y * s2H) * invH).coerceIn(0f, 1f)
                    )
                }
                val fullTight = PersonMemoryEngine.FaceBox(
                    left = fullPts.minOf { it.x },
                    top = fullPts.minOf { it.y },
                    right = fullPts.maxOf { it.x },
                    bottom = fullPts.maxOf { it.y }
                )
                val iou = PersonMemoryEngine.computeIoU(fullTight, tight)
                if (iou >= 0.50f && fullPts.size >= 16) {
                    traced2.copy(
                        contourNormalized = fullPts,
                        tightBox = fullTight
                    )
                } else {
                    stage1
                }
            }
        } finally {
            if (s2Bmp !== bitmap) s2Bmp.recycle()
        }
    }

    fun close() {
        synchronized(inferenceLock) {
            runCatching { interpreter?.close() }
            runCatching { qnnDelegate?.close() }
            interpreter = null
            qnnDelegate = null
            initAttempted = false
            inputInt8Lut = null
            reusablePixels = null
            reusableInputByteArr = null
            reusableInputFloatArr = null
            reusableInputBuffer = null
            reusableLetterboxBitmap?.recycle()
            reusableLetterboxBitmap = null
            reusableLetterboxCanvas = null
            reusableOutputBuffers.clear()
            reusableProtosBuffers[0] = null
            reusableProtosBuffers[1] = null
            for (slot in cachedSlots) {
                slot.snapshot = null
                slot.bitmapRef = null
            }
        }
    }

    companion object {
        private const val PERSON_COMPACT_MASK_GRID = 24
        private const val FOREGROUND_OBJECT_MASK_GRID = 32
        private const val FOREGROUND_OBJECT_MIN_SCORE = 0.35f
        private const val FOREGROUND_OBJECT_MIN_AREA = 0.04f
        private const val AFFORDANCE_OBJECT_MIN_SCORE = 0.28f
        private val AFFORDANCE_OBJECT_CLASSES = intArrayOf(32, 55, 57, 60, 67)
        private val AFFORDANCE_OBJECT_LABELS: Map<Int, String> = mapOf(
            32 to "sports ball", 55 to "cake", 57 to "couch", 60 to "dining table", 67 to "cell phone"
        )
        private val FOREGROUND_OBJECT_CLASSES = intArrayOf(
            2, 3, 4, 5, 6, 7, 8, 13, 24, 25, 30, 31, 36, 37, 53, 55, 58, 62
        )
        internal val FOREGROUND_OBJECT_LABELS: Map<Int, String> = mapOf(
            2 to "car", 3 to "motorcycle", 4 to "airplane", 5 to "bus", 6 to "train",
            7 to "truck", 8 to "boat", 13 to "bench", 24 to "backpack", 25 to "umbrella",
            30 to "skis", 31 to "snowboard", 36 to "skateboard", 37 to "surfboard",
            53 to "pizza", 55 to "cake", 58 to "potted plant", 62 to "tv"
        )

        /**
         * Builds the pixel-mask Social Contact Graph (`G_social`) on a shared `24×24` dilated grid:
         * - Pairs with touching/dilated body masks (or overlapping boxes when mask absent) AND
         *   similar 3D depth (`|d_i - d_j| <= 0.13f`) are linked via Union-Find (huddle/arm-around-
         *   shoulder/group cohesion!).
         * - Pairs with touching pixels where person `j` is substantially closer (`d_j >= d_i + 0.22f`)
         *   mark `depthDisjointOccluderOverlap = true` on `i` (background head peeking behind a
         *   foreground shoulder).
         */
        internal fun buildSocialContactGraph(
            faceBoxes: List<PersonMemoryEngine.FaceBox>,
            matchedPersons: List<ScenePerson?>,
            faceDepths: FloatArray,
            knownAnchorIndices: Set<Int> = emptySet(),
            faceProminenceScores: List<Float> = emptyList()
        ): List<SocialContactMetrics> {
            val n = faceBoxes.size
            if (n == 0) return emptyList()
            val g = 24
            val masks = Array(n) { i ->
                val grid = BooleanArray(g * g)
                val p = matchedPersons.getOrNull(i)
                val box = p?.box ?: faceBoxes[i]
                val pMask = p?.mask
                val pmW = p?.maskWidth ?: 0
                val pmH = p?.maskHeight ?: 0
                var filled = false
                if (p != null && pMask != null && pmW >= 4 && pmH >= 4 && pMask.size >= pmW * pmH) {
                    for (gy in 0 until g) {
                        val ny = (gy + 0.5f) / g
                        if (ny < box.top || ny > box.bottom) continue
                        val my = (((ny - box.top) / box.height.coerceAtLeast(1e-4f)) * pmH).toInt().coerceIn(0, pmH - 1)
                        val mRow = my * pmW
                        for (gx in 0 until g) {
                            val nx = (gx + 0.5f) / g
                            if (nx < box.left || nx > box.right) continue
                            val mx = (((nx - box.left) / box.width.coerceAtLeast(1e-4f)) * pmW).toInt().coerceIn(0, pmW - 1)
                            if (pMask[mRow + mx] >= 0.40f) {
                                grid[gy * g + gx] = true
                                filled = true
                            }
                        }
                    }
                }
                if (!filled && box.isValidBox) {
                    val x0 = (box.left * g).toInt().coerceIn(0, g - 1)
                    val x1 = (box.right * g).toInt().coerceIn(x0, g - 1)
                    val y0 = (box.top * g).toInt().coerceIn(0, g - 1)
                    val y1 = (box.bottom * g).toInt().coerceIn(y0, g - 1)
                    for (gy in y0..y1) for (gx in x0..x1) grid[gy * g + gx] = true
                }
                // Dilate 1 cell (3×3 neighborhood) so shoulders/arms nearly touching link cleanly
                val dilated = BooleanArray(g * g)
                for (gy in 0 until g) {
                    for (gx in 0 until g) {
                        if (!grid[gy * g + gx]) continue
                        for (dy in -1..1) {
                            val ny = gy + dy
                            if (ny !in 0 until g) continue
                            for (dx in -1..1) {
                                val nx = gx + dx
                                if (nx in 0 until g) dilated[ny * g + nx] = true
                            }
                        }
                    }
                }
                dilated
            }

            val parent = IntArray(n) { it }
            fun find(x: Int): Int {
                var r = x
                while (parent[r] != r) r = parent[r]
                var cur = x
                while (parent[cur] != r) {
                    val nxt = parent[cur]
                    parent[cur] = r
                    cur = nxt
                }
                return r
            }
            fun union(a: Int, b: Int) {
                val ra = find(a); val rb = find(b)
                if (ra != rb) parent[ra] = rb
            }

            val degree = IntArray(n)
            val occluded = BooleanArray(n)
            for (i in 0 until n) {
                val mi = masks[i]
                val di = faceDepths.getOrNull(i) ?: -1f
                for (j in i + 1 until n) {
                    val mj = masks[j]
                    var touch = false
                    for (k in mi.indices) {
                        if (mi[k] && mj[k]) { touch = true; break }
                    }
                    if (!touch) continue
                    val dj = faceDepths.getOrNull(j) ?: -1f
                    val bothDepthValid = di in 0f..1f && dj in 0f..1f
                    if (!bothDepthValid || kotlin.math.abs(di - dj) <= 0.13f) {
                        degree[i]++
                        degree[j]++
                        union(i, j)
                    } else if (dj >= di + 0.22f) {
                        occluded[i] = true
                    } else if (di >= dj + 0.22f) {
                        occluded[j] = true
                    }
                }
            }

            val compSizes = HashMap<Int, Int>()
            val compProminence = HashMap<Int, Float>()
            val compHasAnchor = HashSet<Int>()
            val useProminence = faceProminenceScores.size == n
            for (i in 0 until n) {
                val r = find(i)
                compSizes[r] = (compSizes[r] ?: 0) + 1
                if (useProminence) {
                    val anchorBoost = if (i in knownAnchorIndices) 1.5f else 0f
                    compProminence[r] = (compProminence[r] ?: 0f) + faceProminenceScores[i].coerceAtLeast(0f) + anchorBoost
                }
                if (i in knownAnchorIndices) compHasAnchor.add(r)
            }
            // Rank dominant contact component by foreground prominence + anchor bonus (prevents 3
            // touching background spectators from beating 2 hugging foreground subjects!)
            val bestRoot = compSizes.entries
                .filter { it.value >= 2 }
                .maxByOrNull { entry ->
                    if (useProminence) compProminence[entry.key] ?: 0f else entry.value.toFloat()
                }
                ?.key

            return List(n) { i ->
                val r = find(i)
                SocialContactMetrics(
                    physicalContactDegree = degree[i],
                    inDominantContactComponent = bestRoot != null && r == bestRoot,
                    depthDisjointOccluderOverlap = occluded[i],
                    touchingKnownAnchor = r in compHasAnchor && (compSizes[r] ?: 0) >= 2
                )
            }
        }

        /**
         * Person-Object behavioral affordance graph (zero extra YOLO inference):
         * - `holdingPhoneDisengaged`: person looking down with `cell phone` (67) inside torso/hand zone
         *   OR holding a `cell phone` against their ear/cheek on a phone call while turned off-camera (not mirror selfie!).
         * - `sharedSocialAnchorGroup`: 2+ persons sharing the same `dining table` (60), `couch` (57), or `cake` (55).
         * - `interactingWithPetOrProp`: person overlapping/adjacent to a foreground pet (`dog`/`cat`) or `sports ball` (32).
         */
        internal fun computePersonObjectAffordances(
            faceBoxes: List<PersonMemoryEngine.FaceBox>,
            matchedPersonBoxes: List<PersonMemoryEngine.FaceBox?>,
            affordanceObjects: List<AffordanceObject>,
            petBoxes: List<PersonMemoryEngine.FaceBox>,
            eulerXs: FloatArray,
            gazePitches: FloatArray,
            isMirrorScene: Boolean = false,
            absEulerYs: FloatArray = FloatArray(0),
            cameraEyeContacts: FloatArray = FloatArray(0)
        ): List<PersonAffordanceMetrics> {
            val n = faceBoxes.size
            if (n == 0) return emptyList()
            val phoneHeld = BooleanArray(n)
            val phoneAtEar = BooleanArray(n)
            val sharedAnchor = BooleanArray(n)
            val petOrProp = BooleanArray(n)

            for (obj in affordanceObjects) {
                if (!obj.box.isValidBox) continue
                when (obj.cocoClassId) {
                    67 -> if (!isMirrorScene && obj.score >= 0.25f) {
                        for (i in 0 until n) {
                            val pb = matchedPersonBoxes.getOrNull(i) ?: faceBoxes[i]
                            val fBox = faceBoxes[i]
                            val cx = obj.box.centerX; val cy = obj.box.centerY
                            val inTorso = obj.score >= 0.28f &&
                                cx in (pb.left - pb.width * 0.15f)..(pb.right + pb.width * 0.15f) &&
                                cy in (fBox.bottom)..(pb.bottom + pb.height * 0.10f)
                            val pitch = gazePitches.getOrNull(i) ?: Float.NaN
                            val headPitch = eulerXs.getOrNull(i) ?: 0f
                            val lookingDown = (pitch.isFinite() && pitch < -14f) || headPitch < -12f
                            val fw = fBox.width.coerceAtLeast(0.02f)
                            val fh = fBox.height.coerceAtLeast(0.02f)
                            val atEarOrCheek = cx in (fBox.left - fw * 0.75f)..(fBox.right + fw * 0.75f) &&
                                cy in (fBox.top - fh * 0.25f)..(fBox.bottom + fh * 0.45f) &&
                                obj.box.area <= maxOf(fBox.area * 2.5f, 0.03f)
                            val absYaw = absEulerYs.getOrNull(i) ?: Float.NaN
                            val eyeContact = cameraEyeContacts.getOrNull(i) ?: -1f
                            val notCameraEngaged = (absYaw.isFinite() && absYaw >= 24f) ||
                                (eyeContact in 0f..0.38f) ||
                                (!absYaw.isFinite() && eyeContact < 0f)
                            if (inTorso && lookingDown) {
                                phoneHeld[i] = true
                            } else if (atEarOrCheek && notCameraEngaged) {
                                phoneHeld[i] = true
                                phoneAtEar[i] = true
                            }
                        }
                    }
                    55, 57, 60 -> {
                        val touched = ArrayList<Int>(4)
                        for (i in 0 until n) {
                            val pb = matchedPersonBoxes.getOrNull(i) ?: faceBoxes[i]
                            val overlapX = minOf(pb.right, obj.box.right) - maxOf(pb.left, obj.box.left)
                            val overlapY = minOf(pb.bottom, obj.box.bottom) - maxOf(pb.top, obj.box.top)
                            val nearTable = obj.cocoClassId == 60 &&
                                faceBoxes[i].centerX in (obj.box.left - 0.10f)..(obj.box.right + 0.10f) &&
                                faceBoxes[i].bottom <= obj.box.bottom &&
                                faceBoxes[i].top >= obj.box.top - 0.45f
                            if ((overlapX > -0.04f && overlapY > -0.04f) || nearTable) touched.add(i)
                        }
                        if (touched.size >= 2) {
                            for (idx in touched) sharedAnchor[idx] = true
                        }
                    }
                    32 -> {
                        for (i in 0 until n) {
                            val pb = matchedPersonBoxes.getOrNull(i) ?: faceBoxes[i]
                            val dx = kotlin.math.abs(pb.centerX - obj.box.centerX)
                            val dy = kotlin.math.abs(pb.centerY - obj.box.centerY)
                            if (dx <= pb.width * 0.85f && dy <= pb.height * 0.85f) petOrProp[i] = true
                        }
                    }
                }
            }
            for (pet in petBoxes) {
                if (!pet.isValidBox) continue
                for (i in 0 until n) {
                    val pb = matchedPersonBoxes.getOrNull(i) ?: faceBoxes[i]
                    val ix = minOf(pb.right, pet.right) - maxOf(pb.left, pet.left)
                    val iy = minOf(pb.bottom, pet.bottom) - maxOf(pb.top, pet.top)
                    if (ix > -0.03f && iy > -0.03f) petOrProp[i] = true
                }
            }
            return List(n) { i ->
                PersonAffordanceMetrics(
                    holdingPhoneDisengaged = phoneHeld[i],
                    sharedSocialAnchorGroup = sharedAnchor[i],
                    interactingWithPetOrProp = petOrProp[i],
                    holdingPhoneAtEar = phoneAtEar[i]
                )
            }
        }

        internal fun computeDominantForegroundObject(
            scene: SceneOverview?,
            depthMap: DepthSubjectEngine.DepthMap?
        ): Pair<Float, Float> {
            val objs = scene?.foregroundObjects.orEmpty()
            val animals = scene?.animals.orEmpty()
            if (objs.isEmpty() && animals.isEmpty()) return 0f to -1f
            var bestScore = 0f
            var bestArea = 0f
            var bestDepth = -1f
            fun consider(box: PersonMemoryEngine.FaceBox, score: Float, mask: FloatArray?, maskW: Int, maskH: Int) {
                if (!box.isValidBox) return
                val area = box.area.coerceIn(0f, 1f)
                val objDepth = if (depthMap != null && depthMap.width >= 8 && depthMap.height >= 8) {
                    sampleObjectDepth(SceneForegroundObject(0, "", score, box, mask, maskW, maskH), depthMap)
                } else -1f
                // Prioritize large physically close exhibits/vehicles/animals (ignore distant sky/road)
                val proximityBoost = if (objDepth >= 0f) 0.5f + objDepth else 1.0f
                val rank = area * proximityBoost * score.coerceIn(0.35f, 1f)
                if (rank > bestScore) {
                    bestScore = rank
                    bestArea = area
                    bestDepth = objDepth
                }
            }
            for (obj in objs) {
                consider(obj.box, obj.score, obj.mask, obj.maskW, obj.maskH)
            }
            for (ani in animals) {
                consider(ani.box, ani.score, null, 0, 0)
            }
            return bestArea to bestDepth
        }

        internal fun sampleObjectDepth(
            obj: SceneForegroundObject,
            depthMap: DepthSubjectEngine.DepthMap
        ): Float {
            val dm = depthMap.values
            val dw = depthMap.width
            val dh = depthMap.height
            if (dm.size < dw * dh) return -1f
            val mask = obj.mask
            val mw = obj.maskW
            val mh = obj.maskH
            val samples = ArrayList<Float>(if (mask != null) mw * mh else 64)
            if (mask != null && mw >= 4 && mh >= 4 && mask.size >= mw * mh) {
                for (my in 0 until mh) {
                    val ny = obj.box.top + ((my + 0.5f) / mh) * obj.box.height
                    val dy = (ny * dh).toInt().coerceIn(0, dh - 1)
                    val dRow = dy * dw
                    val mRow = my * mw
                    for (mx in 0 until mw) {
                        if (mask[mRow + mx] < 0.45f) continue
                        val nx = obj.box.left + ((mx + 0.5f) / mw) * obj.box.width
                        val dx = (nx * dw).toInt().coerceIn(0, dw - 1)
                        val v = dm[dRow + dx]
                        if (v.isFinite()) samples.add(v)
                    }
                }
            }
            if (samples.size < 8) {
                val x0 = (obj.box.left * dw).toInt().coerceIn(0, dw - 1)
                val y0 = (obj.box.top * dh).toInt().coerceIn(0, dh - 1)
                val x1 = (obj.box.right * dw).toInt().coerceIn(x0 + 1, dw)
                val y1 = (obj.box.bottom * dh).toInt().coerceIn(y0 + 1, dh)
                val stepX = max(1, (x1 - x0) / 8)
                val stepY = max(1, (y1 - y0) / 8)
                var y = y0
                while (y < y1) {
                    val dRow = y * dw
                    var x = x0
                    while (x < x1) {
                        val v = dm[dRow + x]
                        if (v.isFinite()) samples.add(v)
                        x += stepX
                    }
                    y += stepY
                }
            }
            if (samples.isEmpty()) return -1f
            samples.sort()
            return samples[((samples.size - 1) * 0.65f).toInt().coerceIn(0, samples.size - 1)]
        }

        private const val COCO_CLASS_BUS = 5
        private const val COCO_CLASS_BOTTLE = 39
        private const val COCO_CLASS_CUP = 41
        private const val COCO_CLASS_TV = 62
        private const val COCO_CLASS_LAPTOP = 63
        private const val COCO_CLASS_CELL_PHONE = 67
        private const val COCO_CLASS_BOOK = 73
        private val PRINT_SURFACE_CLASSES = intArrayOf(
            COCO_CLASS_BUS, COCO_CLASS_BOTTLE, COCO_CLASS_CUP,
            COCO_CLASS_TV, COCO_CLASS_LAPTOP, COCO_CLASS_CELL_PHONE, COCO_CLASS_BOOK
        ) // bus, bottle, cup, TV, laptop, cell phone, book
        private val SURFACE_SAMPLES = floatArrayOf(0.20f, 0.50f, 0.80f)

        internal fun isFaceInVehicleAdRow(
            target: PersonMemoryEngine.FaceBox,
            covered: List<PersonMemoryEngine.FaceBox>,
            vehicle: PersonMemoryEngine.FaceBox
        ): Boolean {
            val lowerY = vehicle.top + 0.48f * vehicle.height
            if (target.centerY < lowerY) return false
            // Ad portraits are often printed in a row or multi-row collage on the bodywork below the windows.
            // Preserve a passenger at a window, or 1-2 people standing beside a vehicle.
            val lowerBodyFaces = covered.filter { it.centerY >= lowerY }
            if (lowerBodyFaces.size < 3) return false
            return lowerBodyFaces.count { other ->
                abs(target.centerY - other.centerY) <= target.height * 0.50f &&
                    other.height in (target.height * 0.62f)..(target.height * 1.6f)
            } >= 3 || lowerBodyFaces.count { other ->
                other.height in (target.height * 0.50f)..(target.height * 2.0f)
            } >= 4
        }
        const val YOLOE_MODEL_ASSET_NAME = "yoloe11m-seg-int8.tflite"
        const val FLAGSHIP_MODEL_ASSET_NAME = "yolo11m-seg-int8.tflite"
        const val MODEL_ASSET_NAME = "yolo11s-seg-int8.tflite"
        private val CANDIDATE_MODEL_ASSETS = listOf(YOLOE_MODEL_ASSET_NAME, FLAGSHIP_MODEL_ASSET_NAME, MODEL_ASSET_NAME)
        private const val DEFAULT_INPUT_SIZE = 640
        private const val COCO_CLASS_COUNT = 80
        private const val MAX_YOLOE_CLASS_COUNT = 128
        private const val MASK_PROTO_CHANNELS = 32

        const val COCO_CLASS_PERSON = 0
        const val COCO_CLASS_BIRD = 14
        const val COCO_CLASS_CAT = 15
        const val COCO_CLASS_DOG = 16
        const val COCO_CLASS_HORSE = 17
        const val COCO_CLASS_SHEEP = 18
        const val COCO_CLASS_COW = 19
        const val COCO_CLASS_ELEPHANT = 20
        const val COCO_CLASS_BEAR = 21
        const val COCO_CLASS_ZEBRA = 22
        const val COCO_CLASS_GIRAFFE = 23
        const val COCO_CLASS_TEDDY_BEAR = 77

        // Forward-compatible offline-baked YOLOE-11m-seg extended class indices
        const val YOLOE_CLASS_RABBIT = 80
        const val YOLOE_CLASS_GUINEA_PIG = 81
        const val YOLOE_CLASS_HAMSTER = 82
        const val YOLOE_CLASS_PET_HEAD = 83
        const val YOLOE_CLASS_PLUSH_TOY = 84
        const val YOLOE_CLASS_STATUE = 85

        internal fun isExtendedAnimalClass(classId: Int): Boolean =
            classId == YOLOE_CLASS_RABBIT ||
                classId == YOLOE_CLASS_GUINEA_PIG ||
                classId == YOLOE_CLASS_HAMSTER

        internal fun isExtendedFakeOrToyClass(classId: Int): Boolean =
            classId == YOLOE_CLASS_PLUSH_TOY || classId == YOLOE_CLASS_STATUE

        /**
         * Detects bimodal horizontal OR vertical two-lobe masks where two cuddling cats or dogs
         * merged into one COCO instance mask (valley `< 0.35` of the shorter lobe's peak density).
         */
        internal fun detectMergedTwoLobePetSplit(
            mask: FloatArray,
            maskW: Int,
            maskH: Int,
            box: PersonMemoryEngine.FaceBox,
            imgW: Int = 1,
            imgH: Int = 1
        ): Pair<PersonMemoryEngine.FaceBox, PersonMemoryEngine.FaceBox>? {
            if (maskW < 12 || maskH < 8 || mask.size < maskW * maskH || !box.isValidBox) return null
            if (box.area < 0.08f) return null
            val physW = box.width * imgW.coerceAtLeast(1).toFloat()
            val physH = box.height * imgH.coerceAtLeast(1).toFloat()
            // Try horizontal split first when physically wide (`physW >= physH * 1.35`)
            if (physW >= physH * 1.35f) {
                val colDensity = FloatArray(maskW)
                for (x in 0 until maskW) {
                    var fg = 0f
                    for (y in 0 until maskH) if (mask[y * maskW + x] >= 0.48f) fg += 1f
                    colDensity[x] = fg / maskH.toFloat()
                }
                val start = (maskW * 0.25f).toInt().coerceAtLeast(2)
                val end = (maskW * 0.75f).toInt().coerceAtMost(maskW - 3)
                if (end > start) {
                    var valleyX = -1
                    var valleyVal = Float.MAX_VALUE
                    for (x in start..end) {
                        val smooth = (colDensity[x - 1] + colDensity[x] + colDensity[x + 1]) / 3f
                        if (smooth < valleyVal) {
                            valleyVal = smooth
                            valleyX = x
                        }
                    }
                    if (valleyX >= 0) {
                        var leftPeak = 0f
                        for (x in 0 until valleyX) if (colDensity[x] > leftPeak) leftPeak = colDensity[x]
                        var rightPeak = 0f
                        for (x in (valleyX + 1) until maskW) if (colDensity[x] > rightPeak) rightPeak = colDensity[x]
                        val minPeak = min(leftPeak, rightPeak)
                        if (minPeak >= 0.35f && valleyVal <= minPeak * 0.35f) {
                            val splitNormX = box.left + (valleyX.toFloat() / maskW.toFloat()) * box.width
                            val padX = box.width * 0.03f
                            val leftBox = PersonMemoryEngine.FaceBox(
                                left = box.left,
                                top = box.top,
                                right = (splitNormX + padX).coerceAtMost(box.right),
                                bottom = box.bottom
                            )
                            val rightBox = PersonMemoryEngine.FaceBox(
                                left = (splitNormX - padX).coerceAtLeast(box.left),
                                top = box.top,
                                right = box.right,
                                bottom = box.bottom
                            )
                            if (leftBox.isValidBox && rightBox.isValidBox && leftBox.width >= 0.08f && rightBox.width >= 0.08f) {
                                return leftBox to rightBox
                            }
                        }
                    }
                }
            }
            // Try vertical split when physically tall (`physH >= physW * 1.35`, e.g., stacked/bunk-bed cuddling pets)
            if (physH >= physW * 1.35f && maskH >= 12) {
                val rowDensity = FloatArray(maskH)
                for (y in 0 until maskH) {
                    var fg = 0f
                    val rowOff = y * maskW
                    for (x in 0 until maskW) if (mask[rowOff + x] >= 0.48f) fg += 1f
                    rowDensity[y] = fg / maskW.toFloat()
                }
                val start = (maskH * 0.25f).toInt().coerceAtLeast(2)
                val end = (maskH * 0.75f).toInt().coerceAtMost(maskH - 3)
                if (end > start) {
                    var valleyY = -1
                    var valleyVal = Float.MAX_VALUE
                    for (y in start..end) {
                        val smooth = (rowDensity[y - 1] + rowDensity[y] + rowDensity[y + 1]) / 3f
                        if (smooth < valleyVal) {
                            valleyVal = smooth
                            valleyY = y
                        }
                    }
                    if (valleyY >= 0) {
                        var topPeak = 0f
                        for (y in 0 until valleyY) if (rowDensity[y] > topPeak) topPeak = rowDensity[y]
                        var botPeak = 0f
                        for (y in (valleyY + 1) until maskH) if (rowDensity[y] > botPeak) botPeak = rowDensity[y]
                        val minPeak = min(topPeak, botPeak)
                        if (minPeak >= 0.35f && valleyVal <= minPeak * 0.35f) {
                            val splitNormY = box.top + (valleyY.toFloat() / maskH.toFloat()) * box.height
                            val padY = box.height * 0.03f
                            val topBox = PersonMemoryEngine.FaceBox(
                                left = box.left,
                                top = box.top,
                                right = box.right,
                                bottom = (splitNormY + padY).coerceAtMost(box.bottom)
                            )
                            val botBox = PersonMemoryEngine.FaceBox(
                                left = box.left,
                                top = (splitNormY - padY).coerceAtLeast(box.top),
                                right = box.right,
                                bottom = box.bottom
                            )
                            if (topBox.isValidBox && botBox.isValidBox && topBox.height >= 0.08f && botBox.height >= 0.08f) {
                                return topBox to botBox
                            }
                        }
                    }
                }
            }
            return null
        }

        /** Slices a normalized sub-region out of a parent YOLO instance mask so split pets keep clean masks. */
        internal fun sliceSubMaskForBox(
            parentMask: FloatArray,
            maskW: Int,
            maskH: Int,
            parentBox: PersonMemoryEngine.FaceBox,
            childBox: PersonMemoryEngine.FaceBox
        ): FloatArray? {
            if (maskW <= 0 || maskH <= 0 || parentMask.size < maskW * maskH) return null
            val pw = parentBox.width.coerceAtLeast(1e-4f)
            val ph = parentBox.height.coerceAtLeast(1e-4f)
            val x0 = (((childBox.left - parentBox.left) / pw) * maskW).toInt().coerceIn(0, maskW - 1)
            val x1 = (((childBox.right - parentBox.left) / pw) * maskW).toInt().coerceIn(x0 + 1, maskW)
            val y0 = (((childBox.top - parentBox.top) / ph) * maskH).toInt().coerceIn(0, maskH - 1)
            val y1 = (((childBox.bottom - parentBox.top) / ph) * maskH).toInt().coerceIn(y0 + 1, maskH)
            val cw = (x1 - x0).coerceAtLeast(1)
            val ch = (y1 - y0).coerceAtLeast(1)
            val out = FloatArray(maskW * maskH)
            for (y in 0 until maskH) {
                val sy = (y0 + (y * ch) / maskH).coerceIn(0, maskH - 1)
                val sOff = sy * maskW
                val dOff = y * maskW
                for (x in 0 until maskW) {
                    val sx = (x0 + (x * cw) / maskW).coerceIn(0, maskW - 1)
                    out[dOff + x] = parentMask[sOff + sx]
                }
            }
            return out
        }

        internal val COCO_ANIMAL_CLASSES = intArrayOf(
            COCO_CLASS_BIRD,
            COCO_CLASS_CAT,
            COCO_CLASS_DOG,
            COCO_CLASS_HORSE,
            COCO_CLASS_SHEEP,
            COCO_CLASS_COW,
            COCO_CLASS_ELEPHANT,
            COCO_CLASS_BEAR,
            COCO_CLASS_ZEBRA,
            COCO_CLASS_GIRAFFE
        )

        private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp((-x.coerceIn(-20f, 20f)).toDouble()))).toFloat()

        private fun boxIntersectionArea(a: PersonMemoryEngine.FaceBox, b: PersonMemoryEngine.FaceBox): Float {
            val l = max(a.left, b.left)
            val t = max(a.top, b.top)
            val r = min(a.right, b.right)
            val bo = min(a.bottom, b.bottom)
            return if (r > l && bo > t) (r - l) * (bo - t) else 0f
        }

        private fun faceMatchesPersonHeadZone(
            faceBox: PersonMemoryEngine.FaceBox,
            personBox: PersonMemoryEngine.FaceBox,
            isUpsideDown: Boolean = false
        ): Boolean {
            if (!faceBox.isValidBox || !personBox.isValidBox) return false
            val pw = personBox.width
            val ph = personBox.height
            val isCloseupPerson = faceBox.area >= personBox.area * 0.12f
            // Lying-down or 90°-sideways people have horizontal bounding boxes (pw > ph * 1.15):
            // their head sits at the left or right end across the full vertical span, not just the top half!
            val isHorizontalBody = pw > ph * 1.15f
            val headL = (personBox.left - pw * 0.10f).coerceIn(0f, 1f)
            val headR = (personBox.right + pw * 0.10f).coerceIn(0f, 1f)
            val headT = if (isUpsideDown && !isCloseupPerson && !isHorizontalBody) {
                (personBox.bottom - ph * 0.56f).coerceIn(0f, 1f)
            } else {
                (personBox.top - ph * 0.10f).coerceIn(0f, 1f)
            }
            val headB = if (isCloseupPerson || isHorizontalBody || isUpsideDown) {
                (personBox.bottom + ph * 0.10f).coerceIn(0f, 1f)
            } else {
                (personBox.top + ph * 0.56f).coerceIn(0f, 1f)
            }
            if (faceBox.centerX in headL..headR && faceBox.centerY in headT..headB) return true
            val headZone = PersonMemoryEngine.FaceBox(headL, headT, headR, headB)
            val inter = boxIntersectionArea(faceBox, headZone)
            return inter / faceBox.area.coerceAtLeast(1e-6f) >= 0.55f
        }

        /**
         * Returns the highest YOLOv8n-seg `person` confidence whose upper head zone wraps [faceBox],
         * or `0f` if no detected person wraps this candidate face (e.g. a Funko Pop on a shelf, a
         * cat's face, or a graphic printed on a shirt waist!).
         */
        internal fun bestPersonScoreForFace(
            faceBox: PersonMemoryEngine.FaceBox,
            persons: List<ScenePerson>,
            isUpsideDown: Boolean = false
        ): Float {
            var best = 0f
            for (p in persons) {
                if (p.score > best && faceMatchesPersonHeadZone(faceBox, p.box, isUpsideDown)) {
                    best = p.score
                }
            }
            return best
        }

        /**
         * Result of 1-to-1 mask-verified, depth-consistent face-to-person matching: prevents a tiny
         * distant background head peeking over a foreground subject's shoulder from stealing the
         * foreground person's `matchedPersonHeight` or `yoloPersonScore`!
         */
        data class FacePersonMatch(
            val person: ScenePerson,
            val maskCoverage: Float,
            val fitScore: Float
        )

        /**
         * Computes a maximum-weight 1-to-1 matching between all detected [faceBoxes]
         * (keyed by face index) and YOLO11-seg [persons], enforcing:
         *  - Anatomical head-to-body ratio (`ph / faceH <= 11.2f` upright; rejecting 15-heads-tall giants),
         *  - Pixel-mask ownership (`person.maskCoverageInBox(face) >= 0.20f` when pixel masks exist),
         *  - 3D depth consistency (`|faceDepth - personDepth| <= 0.26f` when depth map is available),
         *  - Strict 1-to-1 exclusivity so each YOLO person belongs to at most ONE face!
         */
        internal fun matchFacesToScenePersons(
            faceBoxes: Map<Int, PersonMemoryEngine.FaceBox>,
            persons: List<ScenePerson>,
            depthMap: DepthSubjectEngine.DepthMap? = null,
            upsideDownFaceIds: Set<Int> = emptySet()
        ): Map<Int, FacePersonMatch> {
            if (faceBoxes.isEmpty() || persons.isEmpty()) return emptyMap()
            val personDepths = if (depthMap != null) {
                FloatArray(persons.size) { i -> depthMap.estimatePersonDepth(persons[i]) }
            } else null
            val faceDepths = if (depthMap != null) {
                faceBoxes.mapValues { (_, b) -> depthMap.scoreFace(b) }
            } else emptyMap()

            data class CandidateEdge(
                val faceIdx: Int,
                val personIdx: Int,
                val maskCov: Float,
                val fitScore: Float
            )
            val edges = ArrayList<CandidateEdge>(faceBoxes.size * 2)
            for ((faceIdx, faceBox) in faceBoxes) {
                if (!faceBox.isValidBox) continue
                val faceW = faceBox.width.coerceAtLeast(1e-4f)
                val faceH = faceBox.height.coerceAtLeast(1e-4f)
                val isUpsideDown = faceIdx in upsideDownFaceIds
                val fDepth = faceDepths[faceIdx] ?: -1f
                for (pIdx in persons.indices) {
                    val p = persons[pIdx]
                    if (!faceMatchesPersonHeadZone(faceBox, p.box, isUpsideDown)) continue
                    val pw = p.box.width.coerceAtLeast(1e-4f)
                    val ph = p.box.height.coerceAtLeast(1e-4f)
                    val touchesHorizBorder = faceBox.left <= 0.035f || faceBox.right >= 0.965f
                    val sameBorderTouch = (faceBox.left <= 0.035f && p.box.left <= 0.035f) ||
                        (faceBox.right >= 0.965f && p.box.right >= 0.965f)
                    val estFaceW = if (touchesHorizBorder) max(faceW, faceH * 0.78f) else faceW
                    val maskCov = p.maskCoverageInBox(faceBox)
                    val minMaskCov = if (touchesHorizBorder && sameBorderTouch) 0.10f else 0.18f
                    if (maskCov in 0f..minMaskCov) continue

                    val isHorizontalBody = pw > ph * 1.15f
                    val heightRatio = ph / faceH
                    // SCRFD tight face boxes are ~70% of full head height, so full-length standing
                    // adults naturally span 8..13.5x face height when their YOLO pixel mask confirms
                    // the head (maskCov >= 0.45); keep unmasked/weak-mask boxes tighter at 11.5x!
                    val maxHeightRatio = if (maskCov >= 0.45f) 14.5f else 11.5f
                    if (!isHorizontalBody && heightRatio > maxHeightRatio) continue
                    val widthRatio = pw / estFaceW
                    if (!isHorizontalBody && widthRatio > 9.5f) continue

                    val pDepth = personDepths?.get(pIdx) ?: -1f
                    var depthFactor = 1.0f
                    if (fDepth in 0f..1f && pDepth in 0f..1f) {
                        val depthGap = abs(fDepth - pDepth)
                        // A background face peeking behind a foreground torso (weak/absent mask fit)
                        // cannot own that closer torso; when the person's own pixel mask strongly
                        // covers the face (maskCov >= 0.45) OR a border-clipped face shares the
                        // same outer edge with continuous torso mask ownership, keep the owner!
                        val hasBorderTorsoContinuity = touchesHorizBorder && sameBorderTouch &&
                            p.maskCoverageInBox(
                                PersonMemoryEngine.FaceBox(
                                    left = faceBox.left,
                                    top = faceBox.bottom.coerceIn(0f, 1f),
                                    right = faceBox.right.coerceIn(0f, 1f),
                                    bottom = (faceBox.bottom + faceH * 1.5f).coerceIn(0f, 1f)
                                )
                            ) >= 0.40f
                        if (!hasBorderTorsoContinuity && maskCov < 0.45f && depthGap > 0.28f && pDepth > fDepth + 0.22f) continue
                        depthFactor = when {
                            depthGap <= 0.10f -> 1.10f
                            depthGap <= 0.20f -> 0.95f
                            hasBorderTorsoContinuity -> 0.92f
                            else -> 0.72f
                        }
                    }

                    val dxNorm = abs(faceBox.centerX - p.box.centerX) / pw
                    val xFit = when {
                        touchesHorizBorder && sameBorderTouch && faceBox.centerX in p.box.left..p.box.right -> 0.92f
                        faceBox.centerX !in p.box.left..p.box.right -> 0.25f
                        else -> (1f - dxNorm * 1.15f).coerceIn(0.35f, 1.0f)
                    }
                    val yFit = if (isHorizontalBody || isUpsideDown || heightRatio <= 3.5f) {
                        1.0f
                    } else {
                        val yRel = (faceBox.centerY - p.box.top) / ph
                        val baseY = when {
                            yRel < 0f -> 0.35f
                            yRel <= 0.24f -> 1.0f
                            yRel <= 0.38f -> 0.80f
                            else -> 0.45f
                        }
                        if (faceBox.top < p.box.top - faceH * 0.25f) baseY * 0.45f else baseY
                    }
                    val scaleFit = if (isHorizontalBody) {
                        1.0f
                    } else {
                        val hFit = when {
                            heightRatio in 1.2f..8.8f -> 1.0f
                            heightRatio <= 10.2f -> 0.78f
                            else -> 0.48f
                        }
                        if (widthRatio > 6.8f) hFit * 0.55f else hFit
                    }
                    val maskFactor = if (maskCov >= 0f) (0.55f + 0.55f * maskCov) else 1.0f
                    // Prefer anatomical scale match + pixel mask fit + depth agreement over raw tall box size
                    val fit = p.score * xFit * yFit * scaleFit * maskFactor * depthFactor
                    edges.add(CandidateEdge(faceIdx, pIdx, maskCov, fit))
                }
            }
            if (edges.isEmpty()) return emptyMap()
            // A face in the overlap may fit either body, while its neighbour fits only one.
            // Keep the smaller, bounded person list on the row side. Dummy columns let
            // bodies go unmatched instead of requiring a poor or invalid assignment.
            val columns = edges.map { it.faceIdx }.distinct().withIndex().associate { it.value to it.index }
            val weights = Array(persons.size) { DoubleArray(columns.size + persons.size) }
            for (e in edges) weights[e.personIdx][columns.getValue(e.faceIdx)] = e.fitScore.toDouble()
            val assignment = FaceClusteringEngine.solveMaxWeightBipartiteAssignment(weights)
            val result = HashMap<Int, FacePersonMatch>(faceBoxes.size)
            for (e in edges) {
                if (assignment[e.personIdx] != columns.getValue(e.faceIdx)) continue
                result[e.faceIdx] = FacePersonMatch(persons[e.personIdx], e.maskCov, e.fitScore)
            }
            return result
        }

        /**
         * Shared-body fallback for wide merged couple/hug silhouettes (e.g. a wide-angle selfie
         * where YOLO11-seg merges two leaning/hugging people into ONE giant `person` box):
         * after strict 1-to-1 [matchFacesToScenePersons] assigns the merged body to partner #1,
         * partner #2 must NOT drop to `yoloPersonScore = 0f` (which falsely triggers isolated-face
         * rejection!). Strictly requires a foreground partner-scale face (`width >= 0.11`,
         * `ph / fh <= 6.5`, strong pixel mask coverage `>= 0.35`, depth-consistent, and spatially
         * distinct from partner #1) so tiny distant background bystanders peeking over shoulders
         * NEVER inherit the foreground subject's body!
         */
        internal fun findSharedMergedCouplePersonForFace(
            faceIdx: Int,
            faceBox: PersonMemoryEngine.FaceBox,
            persons: List<ScenePerson>,
            primaryMatches: Map<Int, FacePersonMatch>,
            allFaceBoxes: Map<Int, PersonMemoryEngine.FaceBox>,
            depthMap: DepthSubjectEngine.DepthMap? = null,
            isUpsideDown: Boolean = false
        ): FacePersonMatch? {
            if (faceIdx in primaryMatches || !faceBox.isValidBox || persons.isEmpty()) return null
            val faceW = faceBox.width.coerceAtLeast(1e-4f)
            val faceH = faceBox.height.coerceAtLeast(1e-4f)
            if (faceW < 0.11f || faceH < 0.10f) return null
            val fDepth = depthMap?.scoreFace(faceBox) ?: -1f
            var best: FacePersonMatch? = null
            for (p in persons) {
                val pb = p.box
                val pw = pb.width.coerceAtLeast(1e-4f)
                val ph = pb.height.coerceAtLeast(1e-4f)
                if (p.score < 0.45f || pw < 0.50f || ph < 0.35f) continue
                if (!faceMatchesPersonHeadZone(faceBox, pb, isUpsideDown)) continue
                val heightRatio = ph / faceH
                if (heightRatio > 6.5f) continue
                val maskCov = p.maskCoverageInBox(faceBox)
                if (maskCov in 0f..0.349f) continue
                if (depthMap != null && fDepth in 0f..1f) {
                    val pDepth = depthMap.estimatePersonDepth(p)
                    if (pDepth in 0f..1f && abs(fDepth - pDepth) > 0.25f) continue
                }
                val ownerEntry = primaryMatches.entries.firstOrNull { it.value.person === p } ?: continue
                val ownerBox = allFaceBoxes[ownerEntry.key] ?: continue
                if (PersonMemoryEngine.computeIoU(ownerBox, faceBox) >= 0.25f) continue
                val centerDist = kotlin.math.hypot(
                    (ownerBox.centerX - faceBox.centerX).toDouble(),
                    (ownerBox.centerY - faceBox.centerY).toDouble()
                ).toFloat()
                if (centerDist < min(ownerBox.width, faceW) * 0.55f) continue
                val fit = p.score * (if (maskCov >= 0f) (0.55f + 0.45f * maskCov) else 0.85f)
                if (best == null || fit > best.fitScore) {
                    best = FacePersonMatch(person = p, maskCoverage = maskCov, fitScore = fit)
                }
            }
            return best
        }

        /**
         * Runs strict 1-to-1 [matchFacesToScenePersons] and then shares wide merged couple/hug
         * silhouettes with any foreground partner face left unmatched by 1-to-1 exclusivity.
         */
        internal fun matchFacesToScenePersonsWithMergedCouples(
            faceBoxes: Map<Int, PersonMemoryEngine.FaceBox>,
            persons: List<ScenePerson>,
            depthMap: DepthSubjectEngine.DepthMap? = null,
            upsideDownFaceIds: Set<Int> = emptySet()
        ): Map<Int, FacePersonMatch> {
            val primary = matchFacesToScenePersons(
                faceBoxes = faceBoxes,
                persons = persons,
                depthMap = depthMap,
                upsideDownFaceIds = upsideDownFaceIds
            )
            if (primary.size >= faceBoxes.size || persons.isEmpty()) return primary
            val combined = LinkedHashMap<Int, FacePersonMatch>(faceBoxes.size).apply { putAll(primary) }
            for ((faceIdx, faceBox) in faceBoxes) {
                if (faceIdx in combined) continue
                val shared = findSharedMergedCouplePersonForFace(
                    faceIdx = faceIdx,
                    faceBox = faceBox,
                    persons = persons,
                    primaryMatches = primary,
                    allFaceBoxes = faceBoxes,
                    depthMap = depthMap,
                    isUpsideDown = faceIdx in upsideDownFaceIds
                )
                if (shared != null) {
                    combined[faceIdx] = shared
                }
            }
            return combined
        }

        /**
         * Returns the normalized body height of the best YOLO11-seg `person` wrapping [faceBox],
         * checking pixel-mask coverage when available and enforcing anatomical face-to-body proportions
         * so tiny distant crowd bystanders peeking behind shoulders never steal foreground heights!
         */
        internal fun matchedPersonHeightForFace(
            faceBox: PersonMemoryEngine.FaceBox,
            persons: List<ScenePerson>,
            isUpsideDown: Boolean = false
        ): Float {
            if (!faceBox.isValidBox) return 0f
            val faceW = faceBox.width.coerceAtLeast(1e-4f)
            val faceH = faceBox.height.coerceAtLeast(1e-4f)
            var bestScore = 0f
            var bestHeight = 0f
            for (p in persons) {
                if (!faceMatchesPersonHeadZone(faceBox, p.box, isUpsideDown)) continue
                val pw = p.box.width.coerceAtLeast(1e-4f)
                val ph = p.box.height.coerceAtLeast(1e-4f)
                val maskCov = p.maskCoverageInBox(faceBox)
                if (maskCov in 0f..0.18f) continue
                val isHorizontalBody = pw > ph * 1.15f
                val heightRatio = ph / faceH
                val maxHeightRatio = if (maskCov >= 0.45f) 14.5f else 11.5f
                if (!isHorizontalBody && heightRatio > maxHeightRatio) continue
                val widthRatio = pw / faceW
                val dxNorm = abs(faceBox.centerX - p.box.centerX) / pw
                val xFit = if (faceBox.centerX !in p.box.left..p.box.right) {
                    0.25f
                } else {
                    (1f - dxNorm * 1.15f).coerceIn(0.35f, 1.0f)
                }
                val yFit = if (isHorizontalBody || isUpsideDown || heightRatio <= 3.5f) {
                    1.0f
                } else {
                    val yRel = (faceBox.centerY - p.box.top) / ph
                    val baseY = when {
                        yRel < 0f -> 0.35f
                        yRel <= 0.24f -> 1.0f
                        yRel <= 0.38f -> 0.80f
                        else -> 0.50f
                    }
                    if (faceBox.top < p.box.top - faceH * 0.25f) baseY * 0.45f else baseY
                }
                val scaleFit = if (isHorizontalBody) {
                    1.0f
                } else {
                    val hFit = when {
                        heightRatio <= 9.2f -> 1.0f
                        heightRatio <= 10.5f -> 0.72f
                        else -> 0.42f
                    }
                    if (widthRatio > 7.2f) hFit * 0.55f else hFit
                }
                val maskFactor = if (maskCov >= 0f) (0.55f + 0.55f * maskCov) else 1.0f
                val rank = p.score * xFit * yFit * scaleFit * maskFactor * (0.85f + 0.15f * ph.coerceAtMost(1f))
                if (rank > bestScore) {
                    bestScore = rank
                    bestHeight = p.box.height
                }
            }
            return bestHeight
        }

        /**
         * Hard scene-level veto: returns `true` when [faceBox] sits squarely inside a YOLOv8n-seg
         * `animal` (cat/dog/bird/etc.) or `teddy bear / plush` instance WITHOUT a real overlapping
         * `person` head — permanently preventing dim cats, dogs, birds, or plushies from being
         * detected as human faces (and preventing false human boxes from carving holes in pet masks!).
         */
        internal fun isCandidateInsideAnimalWithoutPerson(
            faceBox: PersonMemoryEngine.FaceBox,
            animals: List<SceneAnimal>,
            persons: List<ScenePerson>,
            teddyBears: List<ScenePerson> = emptyList(),
            meshConfirmed: Boolean = false,
            faceCount: Int = 1,
            isUpsideDown: Boolean = false
        ): Boolean {
            if (!faceBox.isValidBox) return false
            val personScore = bestPersonScoreForFace(faceBox, persons, isUpsideDown)
            val faceArea = faceBox.area.coerceAtLeast(1e-6f)

            for (animal in animals) {
                val minimumScore = if (meshConfirmed) 0.65f else 0.30f
                if (animal.score < minimumScore || !animal.box.isValidBox) continue
                val containment = boxIntersectionArea(faceBox, animal.box) / faceArea
                val iou = PersonMemoryEngine.computeIoU(faceBox, animal.box)
                if (containment >= 0.55f || iou >= 0.25f) {
                    if (personScore < 0.45f) return true
                    if (containment >= 0.72f && animal.score >= 0.52f && personScore < animal.score * 0.72f) {
                        return true
                    }
                }
            }
            val inMultiPersonGroup = persons.size >= 2 && faceCount >= 3
            for (teddy in teddyBears) {
                if (inMultiPersonGroup && (meshConfirmed || personScore >= 0.30f)) continue
                val minimumScore = if (meshConfirmed) 0.65f else 0.35f
                if (teddy.score < minimumScore || !teddy.box.isValidBox) continue
                val containment = boxIntersectionArea(faceBox, teddy.box) / faceArea
                if (containment >= 0.55f && personScore < 0.45f) return true
            }
            return false
        }

        /**
         * Computes targeted high-resolution head-crop tiles for salient YOLOv8n-seg `person`
         * detections that have NO detected face yet (plus the empty half of wide hugging-couple
         * `person` boxes where only 1 of 2 side-by-side faces was found!).
         */
        data class HeadRescueTile(
            val tile: FaceClusteringEngine.TileRegion,
            val isSmallScenicRescue: Boolean = false
        )

        /**
         * Identifies a genuine standing distant person in a non-crowd scenic photo (e.g. family
         * posing down a canyon behind a foreground photographer) while strictly rejecting:
         *  - street/city crowds (`totalPersonCount > 5` unless manual Rescan explicitly overrides)
         *  - disembodied square/wide hair or shoulder fragments (`height < width * 1.15`, e.g. bar hair blob)
         *  - microscopic specks (`height < 0.08` or `width < 0.03`).
         */
        internal fun isSmallScenicStandingPerson(
            p: ScenePerson,
            totalPersonCount: Int,
            allowCrowdedRescan: Boolean = false
        ): Boolean {
            if (!allowCrowdedRescan && totalPersonCount > 5) return false
            val pw = p.box.width
            val ph = p.box.height
            return p.score >= 0.45f &&
                ph >= 0.080f &&
                pw >= 0.030f &&
                ph >= pw * 1.15f
        }

        internal fun computeUnmatchedPersonHeadTiles(
            persons: List<ScenePerson>,
            existingFaceBoxes: List<PersonMemoryEngine.FaceBox>,
            imageWidth: Int,
            imageHeight: Int,
            maxTiles: Int = 4,
            allowSmallScenicPersons: Boolean = false,
            allowCrowdedRescan: Boolean = false
        ): List<FaceClusteringEngine.TileRegion> = computeUnmatchedPersonHeadTilesClassified(
            persons = persons,
            existingFaceBoxes = existingFaceBoxes,
            imageWidth = imageWidth,
            imageHeight = imageHeight,
            maxTiles = maxTiles,
            allowSmallScenicPersons = allowSmallScenicPersons,
            allowCrowdedRescan = allowCrowdedRescan
        ).map { it.tile }

        internal fun shouldGenerateOffCenterGiantCoupleTile(
            personBox: PersonMemoryEngine.FaceBox,
            onlyFace: PersonMemoryEngine.FaceBox
        ): Boolean {
            val pw = personBox.width
            if (pw < 0.62f || !personBox.isValidBox || !onlyFace.isValidBox) return false
            val relFaceX = (onlyFace.centerX - personBox.left) / pw.coerceAtLeast(1e-4f)
            val emptyRight = (personBox.right - onlyFace.right).coerceAtLeast(0f)
            val emptyLeft = (onlyFace.left - personBox.left).coerceAtLeast(0f)
            val minEmptySpan = max(pw * 0.32f, 0.26f)
            return (relFaceX < 0.36f && emptyRight >= minEmptySpan) ||
                (relFaceX > 0.64f && emptyLeft >= minEmptySpan)
        }

        internal fun computeUnmatchedPersonHeadTilesClassified(
            persons: List<ScenePerson>,
            existingFaceBoxes: List<PersonMemoryEngine.FaceBox>,
            imageWidth: Int,
            imageHeight: Int,
            maxTiles: Int = 4,
            allowSmallScenicPersons: Boolean = false,
            allowCrowdedRescan: Boolean = false
        ): List<HeadRescueTile> {
            if (persons.isEmpty() || imageWidth < 160 || imageHeight < 160) return emptyList()
            val maxPersonDim = persons.maxOf { max(it.box.width, it.box.height) }
            val smallScenicSet = java.util.IdentityHashMap<ScenePerson, Boolean>()
            val salientPersons = persons
                .filter { p ->
                    val majorDim = max(p.box.width, p.box.height)
                    val minorDim = min(p.box.width, p.box.height)
                    // Skip tiny disembodied low-confidence person fragments (e.g. back of a head
                    // peeking behind someone's shoulder in a dark bar) so 3x head-rescue zoom
                    // never hallucinates a face on pure hair!
                    val isDisembodiedSmallFragment = p.box.height < 0.14f && p.score < 0.60f
                    val touchesBorder = p.box.left <= 0.035f || p.box.right >= 0.965f
                    val isStandardSalient = !isDisembodiedSmallFragment &&
                        (p.score >= 0.38f || (p.score >= 0.34f && p.box.height >= 0.38f && minorDim >= 0.08f)) &&
                        (minorDim >= 0.055f ||
                            (touchesBorder && p.box.height >= 0.20f && p.score >= 0.45f && minorDim >= 0.035f) ||
                            (p.box.height >= 0.22f && p.score >= 0.50f && minorDim >= 0.038f)) &&
                        majorDim >= 0.09f &&
                        (majorDim >= maxPersonDim * 0.32f || p.box.width >= 0.09f)
                    if (isStandardSalient) {
                        true
                    } else if (allowSmallScenicPersons &&
                        isSmallScenicStandingPerson(p, persons.size, allowCrowdedRescan)
                    ) {
                        smallScenicSet[p] = true
                        true
                    } else {
                        false
                    }
                }
                .sortedByDescending { it.score * (0.35f + it.box.area) }

            // A small head over a shoulder, or a neighbour in an overlapping box, must
            // not suppress a search for the actual subject. Use the same mask and scale
            // checks as salience scoring. Keep the wide couple crop for a single owner.
            val owners = matchFacesToScenePersons(
                existingFaceBoxes.indices.associateWith { existingFaceBoxes[it] }, salientPersons
            ).values
            val tiles = ArrayList<HeadRescueTile>(maxTiles)
            fun addTile(lNorm: Float, tNorm: Float, rNorm: Float, bNorm: Float, isSmallScenic: Boolean = false) {
                if (tiles.size >= maxTiles) return
                val minSidePx = if (isSmallScenic) 64 else 96
                val minValidPx = if (isSmallScenic) 60 else 80
                val lPx = (lNorm.coerceIn(0f, 1f) * imageWidth).toInt().coerceIn(0, (imageWidth - minSidePx).coerceAtLeast(0))
                val tPx = (tNorm.coerceIn(0f, 1f) * imageHeight).toInt().coerceIn(0, (imageHeight - minSidePx).coerceAtLeast(0))
                val rPx = (rNorm.coerceIn(0f, 1f) * imageWidth).toInt().coerceIn(lPx + minSidePx, imageWidth)
                val bPx = (bNorm.coerceIn(0f, 1f) * imageHeight).toInt().coerceIn(tPx + minSidePx, imageHeight)
                val tw = rPx - lPx
                val th = bPx - tPx
                if (tw < minValidPx || th < minValidPx) return
                // Skip if tile already spans almost the entire image (no meaningful zoom gain)
                if (tw >= imageWidth * 0.90f && th >= imageHeight * 0.88f) return
                val candidate = FaceClusteringEngine.TileRegion(lPx, tPx, tw, th)
                if (tiles.none { it.tile == candidate }) {
                    tiles.add(HeadRescueTile(candidate, isSmallScenicRescue = isSmallScenic))
                }
            }

            for (p in salientPersons) {
                if (tiles.size >= maxTiles) break
                val pb = p.box
                val pw = pb.width
                val ph = pb.height
                val isSmallScenic = smallScenicSet[p] == true
                val isHorizontalPerson = (pw * imageWidth) > (ph * imageHeight) * 1.15f
                val touchesOuterLeft = pb.left <= 0.035f
                val touchesOuterRight = pb.right >= 0.965f
                val touchesOuterBorder = touchesOuterLeft || touchesOuterRight
                val headT = when {
                    isSmallScenic -> (pb.top - ph * 0.14f).coerceIn(0f, 1f)
                    isHorizontalPerson -> (pb.top - max(ph * 0.24f, pw * 0.14f)).coerceIn(0f, 1f)
                    else -> (pb.top - ph * 0.08f).coerceIn(0f, 1f)
                }
                // Short head-and-shoulders / border-clipped YOLO person crops (`ph <= 0.32` or
                // border-clipped `ph <= 0.40`) already frame ONLY the head+neck; chopping at
                // `pb.top + max(ph*0.46, pw*0.92)` on tall portrait selfies slices off the mouth/chin!
                // Distant standing scenic people (`isSmallScenic`) DO show the full body head-to-feet,
                // so frame tightly around their upper torso + head to maximize 3x upscale face detail!
                val isShortHeadOnlyPerson = !isSmallScenic && (ph <= 0.32f || (touchesOuterBorder && ph <= 0.40f))
                val headB = when {
                    isSmallScenic -> min(
                        (pb.bottom + ph * 0.04f).coerceAtMost(1f),
                        (pb.top + max(ph * 0.56f, pw * 1.15f)).coerceAtMost(1f)
                    )
                    isHorizontalPerson -> (pb.bottom + max(ph * 0.24f, pw * 0.14f)).coerceIn(headT, 1f)
                    isShortHeadOnlyPerson -> (pb.bottom + ph * 0.08f).coerceAtMost(1f)
                    else -> min(
                        (pb.bottom + ph * 0.06f).coerceAtMost(1f),
                        (pb.top + max(ph * 0.46f, min(pw * 0.92f, ph * 0.54f))).coerceAtMost(1f)
                    )
                }
                val matchMaxY = if (!isHorizontalPerson && !isShortHeadOnlyPerson) {
                    min(headB, pb.top + ph * 0.46f) + ph * 0.04f
                } else {
                    headB + ph * 0.06f
                }
                val matchingFaces = existingFaceBoxes.filter { fb ->
                    fb.centerX in (pb.left - pw * 0.06f)..(pb.right + pw * 0.06f) &&
                        (fb.centerY in headT..matchMaxY ||
                            (fb.width >= pw * 0.36f && fb.height >= ph * 0.30f && fb.centerY in pb.top..pb.bottom))
                }
                val hasOwnedMatchedFace = matchingFaces.isNotEmpty() && owners.any { it.person === p }
                val isGiantMatchedSelfie = hasOwnedMatchedFace &&
                    matchingFaces.any { it.width >= 0.24f && it.width >= pw * 0.35f }
                val onlyFace = matchingFaces.singleOrNull()
                val offCenterGiantCoupleBox = isGiantMatchedSelfie &&
                    onlyFace != null &&
                    shouldGenerateOffCenterGiantCoupleTile(pb, onlyFace)
                // Only request an outer-border half-face rescue tile when an edge-hugging person
                // lacks a matched border face — NEVER on a full-frame centered solo selfie whose
                // shoulders touch both frame edges while their large face is already matched!
                val needsOuterBorderHalfFaceTile = !isGiantMatchedSelfie &&
                    !(touchesOuterLeft && touchesOuterRight && hasOwnedMatchedFace) &&
                    ((touchesOuterLeft && matchingFaces.none { it.left <= 0.05f }) ||
                        (touchesOuterRight && matchingFaces.none { it.right >= 0.95f }))
                if (matchingFaces.isEmpty() || owners.none { it.person === p } || needsOuterBorderHalfFaceTile) {
                    val leftPad = when {
                        touchesOuterLeft -> pb.left
                        isSmallScenic -> max(pw * 0.28f, 0.015f)
                        else -> max(pw * 0.20f, if (touchesOuterBorder) 0.05f else 0f)
                    }
                    val rightPad = when {
                        touchesOuterRight -> (1f - pb.right)
                        isSmallScenic -> max(pw * 0.28f, 0.015f)
                        else -> max(pw * 0.20f, if (touchesOuterBorder) 0.06f else 0f)
                    }
                    addTile(
                        lNorm = pb.left - leftPad,
                        tNorm = headT,
                        rNorm = pb.right + rightPad,
                        bNorm = headB,
                        isSmallScenic = isSmallScenic
                    )
                } else if (onlyFace != null && (!isGiantMatchedSelfie || offCenterGiantCoupleBox) && pw >= 0.14f && (pw * imageWidth) >= (ph * imageHeight) * 0.46f) {
                    // Wide merged couple/hug box (e.g. two women hugging on beach, or a wide-angle
                    // selfie with one giant face on the left and a friend leaning on their shoulder
                    // on the right!): if the only detected face sits cleanly on one side, crop the
                    // opposite half so the partner isn't missed!
                    val relFaceX = (onlyFace.centerX - pb.left) / pw.coerceAtLeast(1e-4f)
                    val relFaceY = (onlyFace.centerY - pb.top) / ph.coerceAtLeast(1e-4f)
                    if (!offCenterGiantCoupleBox && isHorizontalPerson && ph >= 0.22f && (relFaceY < 0.42f || relFaceY > 0.58f)) {
                        // Two lying-down friends stacked vertically inside a merged horizontal blob!
                        if (relFaceY < 0.42f) {
                            addTile(pb.left - pw * 0.12f, pb.top + ph * 0.36f, pb.right + pw * 0.12f, pb.bottom + ph * 0.18f)
                        } else {
                            addTile(pb.left - pw * 0.12f, pb.top - ph * 0.18f, pb.right + pw * 0.12f, pb.top + ph * 0.64f)
                        }
                    } else if (relFaceX > 0.54f) {
                        addTile(
                            lNorm = pb.left - pw * 0.14f,
                            tNorm = headT,
                            rNorm = pb.left + pw * 0.62f,
                            bNorm = headB
                        )
                    } else if (relFaceX < 0.46f) {
                        addTile(
                            lNorm = pb.left + pw * 0.38f,
                            tNorm = headT,
                            rNorm = pb.right + pw * 0.14f,
                            bNorm = headB
                        )
                    }
                } else if (matchingFaces.size >= 2 && pw >= 0.30f && ph >= 0.45f && !isHorizontalPerson && (
                    matchingFaces.all { (it.centerX - pb.left) / pw.coerceAtLeast(1e-4f) > 0.72f } ||
                        matchingFaces.all { (it.centerX - pb.left) / pw.coerceAtLeast(1e-4f) < 0.28f }
                    )
                ) {
                    // Wide standing person box whose matched faces all sit on one far outer edge
                    // (e.g. bystanders behind the subject's shoulder): still scan the center head!
                    addTile(
                        lNorm = pb.left + pw * 0.06f,
                        tNorm = headT,
                        rNorm = pb.right - pw * 0.06f,
                        bNorm = headB,
                        isSmallScenic = isSmallScenic
                    )
                }
            }
            return tiles
        }

        /**
         * Pure-Kotlin (JVM-testable!) **Color-Guided RGB Edge-Snapping Mask Refiner** on top of
         * YOLOv8n-seg neural probabilities:
         *  1. Strongly carves away overlapping `person` hands/arms/faces and adjacent peer animals.
         *  2. Learns dominant perceptual `(Y, Cb, Cr)` prototypes of sure-animal fur/feathers
         *     (`animalProb >= 0.72`) vs sure-exterior background/person (`animalProb <= 0.16` or
         *     `personProb >= 0.46`), dropping ambiguous background colors too close to animal colors
         *     so dark pets on dark rugs stay 100% intact.
         *  3. Trims coarse-prototype bleed onto color-mismatched adjacent objects (e.g. bright cyan
         *     cat bed rim next to gray tabby fur; warm human hand skin next to green parrot feathers!)
         *     and gently recovers crisp fur/feather tips.
         *  4. Runs 2-pass edge-preserving 3×3 joint bilateral smoothing so the final `0.48` contour
         *     snaps cleanly onto real RGB edges!
         */
        internal fun refineAnimalMaskWithRgbColors(
            animalProbs: FloatArray,
            personProbs: FloatArray,
            otherAnimalProbs: FloatArray,
            rgbPixels: IntArray,
            width: Int,
            height: Int
        ): FloatArray {
            val total = width * height
            if (width < 8 || height < 8 || animalProbs.size < total || rgbPixels.size < total) {
                return animalProbs.copyOf()
            }

            // 1. Pre-suppress touching person hands/arms/hair/faces and competing peer animals
            val base = FloatArray(total)
            for (i in 0 until total) {
                var a = animalProbs[i]
                if (a <= 0f) continue
                val p = if (i < personProbs.size) personProbs[i] else 0f
                val oa = if (i < otherAnimalProbs.size) otherAnimalProbs[i] else 0f
                if (p >= 0.95f || (p >= 0.36f && p >= a * 0.70f)) {
                    a = 0f
                } else if (p >= 0.24f && p >= a * 0.50f) {
                    val suppress = ((p - 0.20f) / 0.28f).coerceIn(0f, 1f) * 0.88f
                    a *= (1f - suppress)
                }
                if (a > 0f && oa >= 0.48f && oa > a * 1.05f) {
                    a = 0f
                }
                base[i] = a
            }

            // 2. Build 4-bit quantized RGB histograms for sure-animal core vs sure-exterior/person
            val fgCounts = IntArray(4096)
            val fgR = IntArray(4096); val fgG = IntArray(4096); val fgB = IntArray(4096)
            val bgCounts = IntArray(4096)
            val bgR = IntArray(4096); val bgG = IntArray(4096); val bgB = IntArray(4096)
            var fgTotal = 0
            var bgTotal = 0

            val pyArr = FloatArray(total)
            val pcbArr = FloatArray(total)
            val pcrArr = FloatArray(total)

            for (i in 0 until total) {
                val px = rgbPixels[i]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                val y = 0.299f * r + 0.587f * g + 0.114f * b
                val cb = (b - y) * 1.25f
                val cr = (r - y) * 1.25f
                pyArr[i] = y
                pcbArr[i] = cb
                pcrArr[i] = cr

                val bin = ((r ushr 4) shl 8) or ((g ushr 4) shl 4) or (b ushr 4)
                val p = if (i < personProbs.size) personProbs[i] else 0f
                val oa = if (i < otherAnimalProbs.size) otherAnimalProbs[i] else 0f
                val aRaw = animalProbs[i]
                if (aRaw >= 0.72f && p < 0.22f && oa < 0.35f) {
                    fgCounts[bin]++
                    fgR[bin] += r; fgG[bin] += g; fgB[bin] += b
                    fgTotal++
                } else if (aRaw <= 0.18f || p >= 0.38f) {
                    bgCounts[bin]++
                    bgR[bin] += r; bgG[bin] += g; bgB[bin] += b
                    bgTotal++
                }
            }

            fun extractTopPrototypes(
                counts: IntArray,
                rSum: IntArray,
                gSum: IntArray,
                bSum: IntArray,
                maxProtos: Int,
                minCount: Int
            ): Array<FloatArray> {
                val topBins = IntArray(maxProtos) { -1 }
                val topVals = IntArray(maxProtos)
                for (bin in 0 until 4096) {
                    val c = counts[bin]
                    if (c < minCount) continue
                    var pos = -1
                    for (k in 0 until maxProtos) {
                        if (c > topVals[k]) {
                            pos = k
                            break
                        }
                    }
                    if (pos >= 0) {
                        for (k in maxProtos - 1 downTo pos + 1) {
                            topVals[k] = topVals[k - 1]
                            topBins[k] = topBins[k - 1]
                        }
                        topVals[pos] = c
                        topBins[pos] = bin
                    }
                }
                val list = ArrayList<FloatArray>(maxProtos)
                for (k in 0 until maxProtos) {
                    val bIdx = topBins[k]
                    if (bIdx < 0 || topVals[k] <= 0) break
                    val inv = 1f / topVals[k].toFloat()
                    val r = rSum[bIdx] * inv
                    val g = gSum[bIdx] * inv
                    val b = bSum[bIdx] * inv
                    val y = 0.299f * r + 0.587f * g + 0.114f * b
                    list.add(floatArrayOf(y, (b - y) * 1.25f, (r - y) * 1.25f))
                }
                return list.toTypedArray()
            }

            fun colorDist(y: Float, cb: Float, cr: Float, proto: FloatArray): Float {
                val dy = y - proto[0]
                val dcb = (cb - proto[1]) * 1.55f
                val dcr = (cr - proto[2]) * 1.55f
                return sqrt(dy * dy + dcb * dcb + dcr * dcr)
            }

            val refined = base.copyOf()
            if (fgTotal >= 18 && bgTotal >= 24) {
                // Bayes color-purity filter: if a color bucket is >= 3× more prevalent in the exterior
                // background / human skin than in the core animal mask, it is neural bleed (e.g. a
                // bright cyan cat bed rim or beige hand leaking into a coarse 160×160 proto) — remove it
                // from FG counts BEFORE extracting animal prototypes so it NEVER pollutes fgProtos!
                val pureFgCounts = IntArray(4096)
                val invFgTot = 1f / fgTotal.toFloat()
                val invBgTot = 1f / bgTotal.toFloat()
                var pureFgTotal = 0
                for (bin in 0 until 4096) {
                    val fc = fgCounts[bin]
                    if (fc <= 0) continue
                    val pFg = fc * invFgTot
                    val pBg = bgCounts[bin] * invBgTot
                    if (pBg <= pFg * 3.0f) {
                        pureFgCounts[bin] = fc
                        pureFgTotal += fc
                    }
                }
                val effFgCounts = if (pureFgTotal >= 16) pureFgCounts else fgCounts
                val effFgTotal = if (pureFgTotal >= 16) pureFgTotal else fgTotal

                val fgProtos = extractTopPrototypes(effFgCounts, fgR, fgG, fgB, maxProtos = 8, minCount = max(2, effFgTotal / 90))
                val rawBgProtos = extractTopPrototypes(bgCounts, bgR, bgG, bgB, maxProtos = 10, minCount = max(2, bgTotal / 110))
                // Filter out background colors that closely match pure animal fur/feathers so dark pets
                // on dark backgrounds never get eroded!
                val bgProtos = rawBgProtos.filter { bp ->
                    fgProtos.all { fp -> colorDist(bp[0], bp[1], bp[2], fp) >= 26f }
                }.toTypedArray()

                if (fgProtos.isNotEmpty()) {
                    for (i in 0 until total) {
                        val cur = refined[i]
                        if (cur < 0.22f || cur > 0.96f) continue
                        val y = pyArr[i]
                        val cb = pcbArr[i]
                        val cr = pcrArr[i]
                        var minFg = Float.MAX_VALUE
                        var minFgChroma = Float.MAX_VALUE
                        for (fp in fgProtos) {
                            val d = colorDist(y, cb, cr, fp)
                            if (d < minFg) minFg = d
                            val dcb = (cb - fp[1]) * 1.55f
                            val dcr = (cr - fp[2]) * 1.55f
                            val cd = sqrt(dcb * dcb + dcr * dcr)
                            if (cd < minFgChroma) minFgChroma = cd
                        }
                        var minBg = Float.MAX_VALUE
                        for (bp in bgProtos) {
                            val d = colorDist(y, cb, cr, bp)
                            if (d < minBg) minBg = d
                        }
                        if (cur <= 0.84f) {
                            // Strong bleed trim: pixel clearly belongs to background rim/hand and NOT animal!
                            if (bgProtos.isNotEmpty() && minBg < 38f && minFg > 36f && minFg > minBg * 1.35f) {
                                val bleedRatio = ((minFg - minBg) / (minFg + 10f)).coerceIn(0f, 1f)
                                refined[i] = (cur * (1f - bleedRatio * 0.84f)).coerceIn(0f, 1f)
                            } else if (cur <= 0.66f && minFg > 125f && minFgChroma > 95f) {
                                // Alien-chroma fringe bleed (e.g. bright cyan cat bed rim or neon object
                                // completely inside YOLOv8n's coarse 0.50..0.66 boundary fringe, even when
                                // the pet's main floor/foliage matches the pet coat so bgProtos is empty!)
                                refined[i] = (cur * 0.35f).coerceIn(0f, 1f)
                            } else if (bgProtos.isNotEmpty() && cur in 0.32f..0.52f &&
                                (if (i < personProbs.size) personProbs[i] else 0f) < 0.25f &&
                                minFg < 24f && minBg > 44f && minBg > minFg * 1.65f
                            ) {
                                // Crisp fur/feather edge tip recovery
                                refined[i] = min(0.74f, cur + 0.14f)
                            }
                        } else if (bgProtos.isNotEmpty() && minBg < 26f && minFg > 72f && minFg > minBg * 2.4f) {
                            // Unmistakable high-contrast alien-color bleed even inside high neural prob
                            // (e.g. bright cyan bed rim or beige skin sneaking into a gray cat / green bird!)
                            refined[i] = (cur * 0.25f).coerceIn(0f, 1f)
                        }
                    }
                }
            }

            // 3. Two-pass edge-preserving 3×3 joint bilateral smoothing snaps contours tightly to RGB edges
            var srcBuf = refined
            var dstBuf = FloatArray(total)
            val invTwoSigmaSq = 1f / (2f * 26f * 26f)
            repeat(2) {
                for (y in 0 until height) {
                    val y0 = (y - 1).coerceAtLeast(0)
                    val y1 = (y + 1).coerceAtMost(height - 1)
                    val row = y * width
                    for (x in 0 until width) {
                        val idx = row + x
                        val centerProb = srcBuf[idx]
                        if (centerProb <= 0.01f && (if (idx < personProbs.size) personProbs[idx] else 0f) >= 0.98f) {
                            dstBuf[idx] = 0f
                            continue
                        }
                        val cy = pyArr[idx]
                        val ccb = pcbArr[idx]
                        val ccr = pcrArr[idx]
                        var wSum = 1.0f
                        var vSum = centerProb
                        val x0 = (x - 1).coerceAtLeast(0)
                        val x1 = (x + 1).coerceAtMost(width - 1)
                        for (ny in y0..y1) {
                            val nRow = ny * width
                            for (nx in x0..x1) {
                                if (nx == x && ny == y) continue
                                val nIdx = nRow + nx
                                val dy = pyArr[nIdx] - cy
                                val dcb = (pcbArr[nIdx] - ccb) * 1.35f
                                val dcr = (pcrArr[nIdx] - ccr) * 1.35f
                                val d2 = dy * dy + dcb * dcb + dcr * dcr
                                if (d2 > 6400f) continue
                                val w = exp((-d2 * invTwoSigmaSq).toDouble()).toFloat()
                                wSum += w
                                vSum += srcBuf[nIdx] * w
                            }
                        }
                        dstBuf[idx] = vSum / wSum
                    }
                }
                val tmp = srcBuf
                srcBuf = dstBuf
                dstBuf = tmp
            }
            return srcBuf
        }

        /**
         * Builds focused zoomed search crops around [targetBox] for Stage 1B YOLOv8n-seg rescue
         * when full-frame inference missed a small or camouflaged pet (e.g. a green parrot perched
         * on a person's shoulder against green foliage or held on a hand!).
         *
         * When [targetBox] is an oversized legacy fallback tile (`area >= 0.28`) containing a human
         * face, prioritizes the non-human shoulder/hand side(s) first so the pet fills the 640×640
         * YOLOv8n-seg input tensor cleanly!
         */
        internal fun computeZoomedAnimalSearchCrops(
            targetBox: PersonMemoryEngine.FaceBox,
            humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
            maxCrops: Int = 3
        ): List<PersonMemoryEngine.FaceBox> {
            if (!targetBox.isValidBox) return emptyList()
            val crops = ArrayList<PersonMemoryEngine.FaceBox>(maxCrops + 2)
            fun addUnique(l: Float, t: Float, r: Float, b: Float) {
                if (crops.size >= maxCrops) return
                val box = PersonMemoryEngine.FaceBox(
                    left = l.coerceIn(0f, 1f),
                    top = t.coerceIn(0f, 1f),
                    right = r.coerceIn(0f, 1f),
                    bottom = b.coerceIn(0f, 1f)
                )
                if (!box.isValidBox || box.width < 0.18f || box.height < 0.18f) return
                if (box.area > 0.90f) return
                if (crops.any { PersonMemoryEngine.computeIoU(it, box) >= 0.78f }) return
                crops.add(box)
            }

            val overlappingHumans = humanFaceBoxes.filter { hf ->
                hf.isValidBox && boxIntersectionArea(hf, targetBox) / hf.area.coerceAtLeast(1e-6f) >= 0.25f
            }

            if (targetBox.area >= 0.28f) {
                if (overlappingHumans.isNotEmpty()) {
                    val minFaceL = overlappingHumans.minOf { it.left }
                    val maxFaceR = overlappingHumans.maxOf { it.right }
                    val minFaceT = overlappingHumans.minOf { it.top }
                    val maxFaceB = overlappingHumans.maxOf { it.bottom }

                    // Left of human face(s) — e.g., green parrot perched on right shoulder in portrait!
                    if (minFaceL - targetBox.left >= 0.20f) {
                        addUnique(
                            l = targetBox.left - 0.04f,
                            t = targetBox.top - 0.04f,
                            r = minFaceL + 0.10f,
                            b = targetBox.bottom + 0.16f
                        )
                    }
                    // Right of human face(s)
                    if (targetBox.right - maxFaceR >= 0.20f) {
                        addUnique(
                            l = maxFaceR - 0.10f,
                            t = targetBox.top - 0.04f,
                            r = targetBox.right + 0.04f,
                            b = targetBox.bottom + 0.16f
                        )
                    }
                    // Below human face(s) — e.g., parrots sitting on hands/arms in selfie!
                    if (targetBox.bottom - maxFaceB >= 0.18f) {
                        addUnique(
                            l = targetBox.left - 0.04f,
                            t = max(targetBox.top, minFaceT + (maxFaceB - minFaceT) * 0.40f),
                            r = targetBox.right + 0.04f,
                            b = targetBox.bottom + 0.06f
                        )
                    }
                }
                // Tightly framed targetBox itself (+8% pad for tail/wings)
                addUnique(
                    l = targetBox.left - targetBox.width * 0.08f,
                    t = targetBox.top - targetBox.height * 0.08f,
                    r = targetBox.right + targetBox.width * 0.08f,
                    b = targetBox.bottom + targetBox.height * 0.12f
                )
            } else {
                val padX = max(targetBox.width * 0.28f, 0.07f)
                val padY = max(targetBox.height * 0.28f, 0.07f)
                addUnique(
                    l = targetBox.left - padX,
                    t = targetBox.top - padY,
                    r = targetBox.right + padX,
                    b = targetBox.bottom + padY
                )
            }
            return crops
        }

        /**
         * Builds up to 3 focused zoomed bands for multi-pet discovery (`processDomesticPets`) when
         * full-frame YOLOv8n-seg found `<= 1` animal in a photo where bird/pet cues exist — zooming
         * straight onto shoulder bands (e.g. parrot on shoulder) and arm/lap bands (e.g. two parrots
         * perched on a hand/forearm in a selfie!).
         */
        internal fun computeMultiPetZoomSearchBands(
            humanFaceBoxes: List<PersonMemoryEngine.FaceBox>,
            maxBands: Int = 3
        ): List<PersonMemoryEngine.FaceBox> {
            val bands = ArrayList<PersonMemoryEngine.FaceBox>(maxBands + 1)
            fun addBand(l: Float, t: Float, r: Float, b: Float) {
                if (bands.size >= maxBands) return
                val box = PersonMemoryEngine.FaceBox(
                    left = l.coerceIn(0f, 1f),
                    top = t.coerceIn(0f, 1f),
                    right = r.coerceIn(0f, 1f),
                    bottom = b.coerceIn(0f, 1f)
                )
                if (!box.isValidBox || box.width < 0.24f || box.height < 0.24f || box.area > 0.78f) return
                if (bands.any { PersonMemoryEngine.computeIoU(it, box) >= 0.72f }) return
                bands.add(box)
            }

            if (humanFaceBoxes.isEmpty()) {
                addBand(0.06f, 0.14f, 0.94f, 0.92f)
                return bands
            }

            val minFaceL = humanFaceBoxes.minOf { it.left }
            val maxFaceR = humanFaceBoxes.maxOf { it.right }
            val minFaceT = humanFaceBoxes.minOf { it.top }
            val maxFaceB = humanFaceBoxes.maxOf { it.bottom }

            // Lower arm / hand / chest band below faces (catches BOTH birds perched on hand/forearm!)
            if (maxFaceB <= 0.76f) {
                addBand(
                    l = 0.0f,
                    t = (minFaceT + (maxFaceB - minFaceT) * 0.45f).coerceIn(0.20f, 0.62f),
                    r = 1.0f,
                    b = (maxFaceB + 0.44f).coerceAtMost(1.0f)
                )
            }
            // Left shoulder / side band (catches parrot perched on right shoulder beside Sara's face!)
            if (minFaceL >= 0.22f) {
                addBand(
                    l = 0.0f,
                    t = (minFaceT - 0.16f).coerceAtLeast(0.0f),
                    r = (minFaceL + 0.14f).coerceAtMost(0.72f),
                    b = (maxFaceB + 0.34f).coerceAtMost(1.0f)
                )
            }
            // Right shoulder / side band
            if (maxFaceR <= 0.78f) {
                addBand(
                    l = (maxFaceR - 0.14f).coerceAtLeast(0.28f),
                    t = (minFaceT - 0.16f).coerceAtLeast(0.0f),
                    r = 1.0f,
                    b = (maxFaceB + 0.34f).coerceAtMost(1.0f)
                )
            }
            return bands
        }

        /**
         * Builds overlapping zoom tiles for multi-cutout sticker / grid collages (e.g. tall
         * `Picsart_*` phone wallpapers with 4–6 pet cutouts) so small cutouts at the bottom or
         * corners receive full 640px YOLO resolution instead of dropping below confidence floor.
         */
        internal fun computeCollageZoomTiles(
            imageWidth: Int,
            imageHeight: Int
        ): List<PersonMemoryEngine.FaceBox> {
            if (imageWidth <= 0 || imageHeight <= 0) return emptyList()
            val w = imageWidth.toFloat()
            val h = imageHeight.toFloat()
            return when {
                h >= w * 1.15f -> listOf(
                    PersonMemoryEngine.FaceBox(0f, 0f, 1f, 0.56f),
                    PersonMemoryEngine.FaceBox(0f, 0.44f, 1f, 1f)
                )
                w >= h * 1.15f -> listOf(
                    PersonMemoryEngine.FaceBox(0f, 0f, 0.56f, 1f),
                    PersonMemoryEngine.FaceBox(0.44f, 0f, 1f, 1f)
                )
                else -> listOf(
                    PersonMemoryEngine.FaceBox(0f, 0f, 0.56f, 0.56f),
                    PersonMemoryEngine.FaceBox(0.44f, 0f, 1f, 0.56f),
                    PersonMemoryEngine.FaceBox(0f, 0.44f, 0.56f, 1f),
                    PersonMemoryEngine.FaceBox(0.44f, 0.44f, 1f, 1f)
                )
            }
        }

        /**
         * Pure-Kotlin instance selector (JVM-testable!) that matches the best detected animal
         * instance overlapping [targetBox] — gracefully handling BOTH tight boxes AND older loose
         * legacy boxes that span owner + pet + background (where IoU is modest ~0.15 but 95%+ of
         * the animal instance sits cleanly inside [targetBox]!).
         */
        internal fun <T> selectBestAnimalInstance(
            instances: List<T>,
            boxOf: (T) -> PersonMemoryEngine.FaceBox,
            scoreOf: (T) -> Float,
            targetBox: PersonMemoryEngine.FaceBox
        ): T? {
            if (instances.isEmpty() || !targetBox.isValidBox) return null
            var best: T? = null
            var bestRank = 0f
            for (inst in instances) {
                val b = boxOf(inst)
                if (!b.isValidBox) continue
                val interL = max(b.left, targetBox.left)
                val interT = max(b.top, targetBox.top)
                val interR = min(b.right, targetBox.right)
                val interB = min(b.bottom, targetBox.bottom)
                if (interR <= interL || interB <= interT) continue
                val interArea = (interR - interL) * (interB - interT)
                val instArea = b.area.coerceAtLeast(1e-6f)
                val containmentInTarget = interArea / instArea
                val iou = PersonMemoryEngine.computeIoU(b, targetBox)
                if (iou < 0.08f && containmentInTarget < 0.45f) continue
                val rank = iou * 0.50f + containmentInTarget * 0.35f + scoreOf(inst) * 0.30f
                if (rank > bestRank) {
                    bestRank = rank
                    best = inst
                }
            }
            return best
        }

        /**
         * BFS flood-fill from `(seedX, seedY)` over `mask >= threshold` (plus 1-pixel soft edge
         * halo so anti-aliased fur fringes stay intact!) that isolates the single foreground animal
         * component and zeros disconnected fragments of neighboring pets inside the bounding box.
         */
        internal fun extractConnectedComponentMask(
            mask: FloatArray,
            width: Int,
            height: Int,
            seedX: Int,
            seedY: Int,
            threshold: Float = 0.32f
        ): BooleanArray {
            val total = width * height
            val kept = BooleanArray(total)
            if (width <= 0 || height <= 0 || mask.size < total) return kept
            val sx = seedX.coerceIn(0, width - 1)
            val sy = seedY.coerceIn(0, height - 1)
            var startIdx = sy * width + sx
            if (mask[startIdx] < threshold) {
                var bestD = Int.MAX_VALUE
                var found = -1
                val r = 6
                for (y in max(0, sy - r)..min(height - 1, sy + r)) {
                    val row = y * width
                    for (x in max(0, sx - r)..min(width - 1, sx + r)) {
                        if (mask[row + x] >= threshold) {
                            val d = (x - sx) * (x - sx) + (y - sy) * (y - sy)
                            if (d < bestD) {
                                bestD = d
                                found = row + x
                            }
                        }
                    }
                }
                if (found < 0) {
                    kept.fill(true)
                    return kept
                }
                startIdx = found
            }
            val queue = IntArray(total)
            var head = 0
            var tail = 0
            kept[startIdx] = true
            queue[tail++] = startIdx
            while (head < tail) {
                val cur = queue[head++]
                val cx = cur % width
                val cy = cur / width
                if (cx > 0) {
                    val n = cur - 1
                    if (!kept[n] && mask[n] >= threshold) { kept[n] = true; queue[tail++] = n }
                }
                if (cx + 1 < width) {
                    val n = cur + 1
                    if (!kept[n] && mask[n] >= threshold) { kept[n] = true; queue[tail++] = n }
                }
                if (cy > 0) {
                    val n = cur - width
                    if (!kept[n] && mask[n] >= threshold) { kept[n] = true; queue[tail++] = n }
                }
                if (cy + 1 < height) {
                    val n = cur + width
                    if (!kept[n] && mask[n] >= threshold) { kept[n] = true; queue[tail++] = n }
                }
            }
            val primaryPixels = tail
            // Occluded multi-pet guard: when a foreground pet's torso bisects a background pet
            // into two major halves (e.g. head + hindquarters), keep substantial secondary
            // components (>= 18% of primary area, >= 20 pixels, high mean confidence >= 0.55)
            // instead of amputating half the pet, while still rejecting tiny corner neighbor specks!
            if (primaryPixels >= 32) {
                val visited = kept.copyOf()
                val minSecondaryPixels = max(20, (primaryPixels * 0.18f).toInt())
                val compBuf = IntArray(total)
                for (idx in 0 until total) {
                    if (visited[idx] || mask[idx] < threshold) continue
                    var cHead = 0
                    var cTail = 0
                    var probSum = 0f
                    visited[idx] = true
                    compBuf[cTail++] = idx
                    while (cHead < cTail) {
                        val cur = compBuf[cHead++]
                        probSum += mask[cur]
                        val cx = cur % width
                        val cy = cur / width
                        if (cx > 0 && !visited[cur - 1] && mask[cur - 1] >= threshold) {
                            visited[cur - 1] = true; compBuf[cTail++] = cur - 1
                        }
                        if (cx + 1 < width && !visited[cur + 1] && mask[cur + 1] >= threshold) {
                            visited[cur + 1] = true; compBuf[cTail++] = cur + 1
                        }
                        if (cy > 0 && !visited[cur - width] && mask[cur - width] >= threshold) {
                            visited[cur - width] = true; compBuf[cTail++] = cur - width
                        }
                        if (cy + 1 < height && !visited[cur + width] && mask[cur + width] >= threshold) {
                            visited[cur + width] = true; compBuf[cTail++] = cur + width
                        }
                    }
                    if (cTail >= minSecondaryPixels && (probSum / cTail) >= 0.55f) {
                        for (k in 0 until cTail) kept[compBuf[k]] = true
                    }
                }
            }
            // Dilate kept mask by 1 pixel so soft exterior fur alpha transitions stay smooth
            val dilated = kept.copyOf()
            for (y in 0 until height) {
                val row = y * width
                for (x in 0 until width) {
                    if (!kept[row + x]) continue
                    if (x > 0) dilated[row + x - 1] = true
                    if (x + 1 < width) dilated[row + x + 1] = true
                    if (y > 0) dilated[row - width + x] = true
                    if (y + 1 < height) dilated[row + width + x] = true
                }
            }
            return dilated
        }

        /**
         * Decides whether an overlapping lower-confidence animal instance should be suppressed by a
         * higher-confidence one, checking mask containment + box containment in addition to IoU so
         * a head-only duplicate inside a full-body cat/dog collapses before mask carving splits it,
         * while adjacent side-by-side or cuddling pets remain separate!
         */
        internal fun shouldSuppressDuplicateAnimalInstance(
            sameClass: Boolean,
            boxIou: Float,
            boxContainment: Float,
            maskIou: Float,
            maskContainment: Float
        ): Boolean = when {
            sameClass && boxIou >= 0.72f -> true
            !sameClass && boxIou >= 0.80f -> true
            sameClass && boxContainment >= 0.86f && boxIou >= 0.25f ->
                maskIou >= 0.45f || maskContainment >= 0.65f
            sameClass ->
                maskIou >= 0.48f || (maskContainment >= 0.72f && boxContainment >= 0.65f)
            else ->
                maskIou >= 0.60f || (maskContainment >= 0.82f && boxContainment >= 0.78f)
        }

        /**
         * Computes fast normalized `(maskIoU, maskContainment)` in photo space between two masked
         * detections so both overlapping cuddling pets (low IoU, low containment) and duplicate
         * head-inside-full-body detections (moderate IoU, high containment) are handled accurately.
         */
        internal fun computeTwoMaskedBoxesOverlap(
            boxA: PersonMemoryEngine.FaceBox,
            maskA: FloatArray,
            wA: Int,
            hA: Int,
            boxB: PersonMemoryEngine.FaceBox,
            maskB: FloatArray,
            wB: Int,
            hB: Int,
            threshold: Float = 0.45f
        ): Pair<Float, Float> {
            if (wA <= 0 || hA <= 0 || wB <= 0 || hB <= 0 || maskA.size < wA * hA || maskB.size < wB * hB) {
                return 0f to 0f
            }
            val uL = min(boxA.left, boxB.left)
            val uT = min(boxA.top, boxB.top)
            val uR = max(boxA.right, boxB.right)
            val uB = max(boxA.bottom, boxB.bottom)
            if (uR <= uL || uB <= uT) return 0f to 0f
            val grid = 20
            var inter = 0
            var union = 0
            var fgACount = 0
            var fgBCount = 0
            val aW = boxA.width.coerceAtLeast(1e-5f)
            val aH = boxA.height.coerceAtLeast(1e-5f)
            val bW = boxB.width.coerceAtLeast(1e-5f)
            val bH = boxB.height.coerceAtLeast(1e-5f)
            for (gy in 0 until grid) {
                val ny = uT + ((gy + 0.5f) / grid) * (uB - uT)
                for (gx in 0 until grid) {
                    val nx = uL + ((gx + 0.5f) / grid) * (uR - uL)
                    val fgA = if (nx in boxA.left..boxA.right && ny in boxA.top..boxA.bottom) {
                        val mx = (((nx - boxA.left) / aW) * wA).toInt().coerceIn(0, wA - 1)
                        val my = (((ny - boxA.top) / aH) * hA).toInt().coerceIn(0, hA - 1)
                        maskA[my * wA + mx] >= threshold
                    } else false
                    val fgB = if (nx in boxB.left..boxB.right && ny in boxB.top..boxB.bottom) {
                        val mx = (((nx - boxB.left) / bW) * wB).toInt().coerceIn(0, wB - 1)
                        val my = (((ny - boxB.top) / bH) * hB).toInt().coerceIn(0, hB - 1)
                        maskB[my * wB + mx] >= threshold
                    } else false
                    if (fgA) fgACount++
                    if (fgB) fgBCount++
                    if (fgA && fgB) inter++
                    if (fgA || fgB) union++
                }
            }
            val iou = if (union > 0) inter.toFloat() / union.toFloat() else 0f
            val minFg = min(fgACount, fgBCount)
            val containment = if (minFg > 0) inter.toFloat() / minFg.toFloat() else 0f
            return iou to containment
        }

        /**
         * Computes fast normalized mask IoU in photo space between two masked detections (e.g.
         * two cuddling cats whose bounding boxes overlap 55% while their actual fur silhouettes
         * only overlap 6%!).
         */
        internal fun computeTwoMaskedBoxesIoU(
            boxA: PersonMemoryEngine.FaceBox,
            maskA: FloatArray,
            wA: Int,
            hA: Int,
            boxB: PersonMemoryEngine.FaceBox,
            maskB: FloatArray,
            wB: Int,
            hB: Int,
            threshold: Float = 0.45f
        ): Float = computeTwoMaskedBoxesOverlap(
            boxA = boxA,
            maskA = maskA,
            wA = wA,
            hA = hA,
            boxB = boxB,
            maskB = maskB,
            wB = wB,
            hB = hB,
            threshold = threshold
        ).first
    }
}
