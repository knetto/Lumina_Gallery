package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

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

    data class SemanticAnimalRegion(
        val box: PersonMemoryEngine.FaceBox,
        val areaFraction: Float,
        val meanAnimalProb: Float,
        val seedNormX: Float,
        val seedNormY: Float,
        val cocoClassId: Int = COCO_CLASS_DOG
    )

    data class TracedAnimalResult(
        val contourNormalized: List<FaceClusteringEngine.Point2D>,
        val tightBox: PersonMemoryEngine.FaceBox,
        val meanAnimalProb: Float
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
        val persons: List<RawInstance>
    )

    private val inferenceLock = Any()
    private var interpreter: Interpreter? = null
    private var initAttempted: Boolean = false

    private var inputWidth: Int = DEFAULT_INPUT_SIZE
    private var inputHeight: Int = DEFAULT_INPUT_SIZE
    private var inputDataType: DataType = DataType.UINT8
    private var inputScale: Float = 1f / 255f
    private var inputZeroPoint: Int = 0

    private var boxesSpec: TensorSpec? = null
    private var scoresSpec: TensorSpec? = null
    private var maskCoefsSpec: TensorSpec? = null
    private var protosSpec: TensorSpec? = null

    private var reusableInputBuffer: ByteBuffer? = null
    private var reusableOutputBuffers: HashMap<Int, ByteBuffer> = HashMap()

    private fun ensureInitialized(): Boolean {
        if (interpreter != null) return true
        synchronized(inferenceLock) {
            if (interpreter != null) return true
            if (initAttempted) return false
            initAttempted = true
            runCatching {
                val modelBuffer = loadModelBuffer(MODEL_ASSET_NAME) ?: return@runCatching
                val opts = Interpreter.Options().apply { setNumThreads(2) }
                val created = Interpreter(modelBuffer, opts)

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
                        shape.size == 3 && shape[1] == COCO_CLASS_COUNT -> scoresSpec = spec
                        shape.size == 3 && shape[1] == MASK_PROTO_CHANNELS -> maskCoefsSpec = spec
                    }
                }
                if (boxesSpec != null && scoresSpec != null && maskCoefsSpec != null && protosSpec != null) {
                    interpreter = created
                } else {
                    created.close()
                }
            }
            return interpreter != null
        }
    }

    private fun loadModelBuffer(assetName: String): ByteBuffer? = runCatching {
        context.assets.openFd(assetName).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.length) as MappedByteBuffer
            }
        }
    }.getOrNull() ?: runCatching {
        context.assets.open(assetName).use { input ->
            val bytes = input.readBytes()
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }
        }
    }.getOrNull()

    private fun readDequantized(buf: ByteBuffer, spec: TensorSpec, elemIndex: Int): Float = when (spec.dataType) {
        DataType.INT8 -> (buf.get(elemIndex).toInt() - spec.zeroPoint) * spec.scale
        DataType.UINT8 -> ((buf.get(elemIndex).toInt() and 0xFF) - spec.zeroPoint) * spec.scale
        DataType.FLOAT32 -> buf.getFloat(elemIndex * 4)
        else -> 0f
    }

    private fun runInferenceLocked(
        bitmap: Bitmap,
        minAnimalScore: Float,
        minPersonScore: Float
    ): InferenceSnapshot? {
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

        val letterboxed = runCatching { Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888) }.getOrNull()
            ?: return null
        val pixels = IntArray(inW * inH)
        try {
            val canvas = Canvas(letterboxed)
            canvas.drawColor(Color.rgb(114, 114, 114))
            canvas.drawBitmap(
                bitmap,
                null,
                RectF(padX.toFloat(), padY.toFloat(), (padX + drawW).toFloat(), (padY + drawH).toFloat()),
                Paint(Paint.FILTER_BITMAP_FLAG)
            )
            letterboxed.getPixels(pixels, 0, inW, 0, 0, inW, inH)
        } finally {
            letterboxed.recycle()
        }

        val inElemBytes = if (inputDataType == DataType.FLOAT32) 4 else 1
        val neededInBytes = inW * inH * 3 * inElemBytes
        val inBuf = reusableInputBuffer?.takeIf { it.capacity() == neededInBytes }
            ?: ByteBuffer.allocateDirect(neededInBytes).order(ByteOrder.nativeOrder()).also {
                reusableInputBuffer = it
            }
        inBuf.rewind()
        when (inputDataType) {
            DataType.UINT8 -> {
                for (px in pixels) {
                    inBuf.put(((px ushr 16) and 0xFF).toByte())
                    inBuf.put(((px ushr 8) and 0xFF).toByte())
                    inBuf.put((px and 0xFF).toByte())
                }
            }
            DataType.INT8 -> {
                val invScale = 1f / (255f * inputScale.coerceAtLeast(1e-6f))
                for (px in pixels) {
                    inBuf.put((((px ushr 16) and 0xFF) * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte())
                    inBuf.put((((px ushr 8) and 0xFF) * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte())
                    inBuf.put(((px and 0xFF) * invScale + inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte())
                }
            }
            else -> {
                for (px in pixels) {
                    inBuf.putFloat(((px ushr 16) and 0xFF) / 255f)
                    inBuf.putFloat(((px ushr 8) and 0xFF) / 255f)
                    inBuf.putFloat((px and 0xFF) / 255f)
                }
            }
        }
        inBuf.rewind()

        val outMap = HashMap<Int, Any>(4)
        for (spec in listOf(bSpec, sSpec, mSpec, pSpec)) {
            val buf = reusableOutputBuffers[spec.index]?.takeIf { it.capacity() == spec.byteCount }
                ?: ByteBuffer.allocateDirect(spec.byteCount).order(ByteOrder.nativeOrder()).also {
                    reusableOutputBuffers[spec.index] = it
                }
            buf.rewind()
            outMap[spec.index] = buf
        }

        val ok = runCatching {
            activeInterpreter.runForMultipleInputsOutputs(arrayOf<Any>(inBuf), outMap)
        }.isSuccess
        if (!ok) return null

        val boxesBuf = reusableOutputBuffers[bSpec.index] ?: return null
        val scoresBuf = reusableOutputBuffers[sSpec.index] ?: return null
        val maskCoefsBuf = reusableOutputBuffers[mSpec.index] ?: return null
        val protosBuf = reusableOutputBuffers[pSpec.index] ?: return null

        val numAnchors = sSpec.shape[2]
        val rawAnimals = ArrayList<RawInstance>(16)
        val rawPersons = ArrayList<RawInstance>(16)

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

        // Fast quantized scan over animal classes + person class
        val isInt8Scores = sSpec.dataType == DataType.INT8
        val animalRawFloor = if (isInt8Scores) {
            kotlin.math.floor(minAnimalScore / sSpec.scale + sSpec.zeroPoint).toInt()
        } else Int.MIN_VALUE
        val personRawFloor = if (isInt8Scores) {
            kotlin.math.floor(minPersonScore / sSpec.scale + sSpec.zeroPoint).toInt()
        } else Int.MIN_VALUE

        for (a in 0 until numAnchors) {
            // Check person class 0
            val pPass = if (isInt8Scores) {
                scoresBuf.get(a).toInt() >= personRawFloor
            } else true
            if (pPass) {
                val ps = readDequantized(scoresBuf, sSpec, a)
                if (ps >= minPersonScore) {
                    decodeAnchor(a, COCO_CLASS_PERSON, ps)?.let(rawPersons::add)
                }
            }
            // Check animal classes (14..23)
            var bestCls = -1
            var bestScore = minAnimalScore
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
        }

        val keptAnimals = nmsInstances(rawAnimals, iouThreshold = 0.50f, maxKeep = 8)
        val keptPersons = nmsInstances(rawPersons, iouThreshold = 0.50f, maxKeep = 12)

        return InferenceSnapshot(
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
            persons = keptPersons
        )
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
     * Decodes a single winning animal instance's `160×160` mask, optionally subtracting any
     * overlapping `person` instance mask & `humanFaceBoxes`, un-letterboxes cleanly to original
     * `[0..1]` photo coordinates, and traces a crisp 64-vertex outer contour!
     */
    private fun decodeAndTraceInstanceLocked(
        snap: InferenceSnapshot,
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

        // Crop window strictly around this animal's letterbox box (+2 proto cells breathing room for fur/ears)
        val bx0 = (animal.letterboxBox.left * pW).toInt().minus(2).coerceIn(gx0, gx1 - 1)
        val by0 = (animal.letterboxBox.top * pH).toInt().minus(2).coerceIn(gy0, gy1 - 1)
        val bx1 = kotlin.math.ceil((animal.letterboxBox.right * pW).toDouble()).toInt().plus(2).coerceIn(bx0 + 1, gx1)
        val by1 = kotlin.math.ceil((animal.letterboxBox.bottom * pH).toDouble()).toInt().plus(2).coerceIn(by0 + 1, gy1)

        // Identify any person instances overlapping this animal so human hands/legs/faces are cleanly subtracted
        val overlappingPersons = snap.persons.filter { p ->
            PersonMemoryEngine.computeIoU(p.origBox, animal.origBox) >= 0.02f ||
                (p.origBox.right > animal.origBox.left && p.origBox.left < animal.origBox.right &&
                    p.origBox.bottom > animal.origBox.top && p.origBox.top < animal.origBox.bottom)
        }

        val pad = 2
        val pw = gw + pad * 2
        val ph = gh + pad * 2
        val mask = FloatArray(pw * ph)
        val coefs = animal.maskCoefs
        val protoScale = pSpec.scale
        val protoZp = pSpec.zeroPoint
        val isInt8Proto = pSpec.dataType == DataType.INT8

        var sumX = 0L
        var sumY = 0L
        var fgCount = 0
        var probSum = 0f
        var bestProb = -1f
        var bestX = ((bx0 + bx1) / 2 - gx0) + pad
        var bestY = ((by0 + by1) / 2 - gy0) + pad

        for (py in by0 until by1) {
            val localY = py - gy0
            val dstRow = (localY + pad) * pw + pad
            val normY = (localY + 0.5f) / gh.toFloat()
            for (px in bx0 until bx1) {
                val localX = px - gx0
                val normX = (localX + 0.5f) / gw.toFloat()
                // Hard exclude detected human faces
                if (humanFaceBoxes.any { PersonMemoryEngine.containsPoint(it, normX, normY) }) continue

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
                val animalProb = sigmoid(dot)
                if (animalProb < 0.25f) continue

                // Subtract overlapping person instance pixels when person claims this pixel more strongly
                var suppressedByPerson = false
                for (person in overlappingPersons) {
                    val plb = person.letterboxBox
                    val lx = (px + 0.5f) / pW.toFloat()
                    val ly = (py + 0.5f) / pH.toFloat()
                    if (lx < plb.left || lx > plb.right || ly < plb.top || ly > plb.bottom) continue
                    val pCoefs = person.maskCoefs
                    var pDot = 0f
                    if (isInt8Proto) {
                        for (c in 0 until pC) {
                            val pv = (pBuf.get(baseOff + c).toInt() - protoZp) * protoScale
                            pDot += pv * pCoefs[c]
                        }
                    } else {
                        for (c in 0 until pC) {
                            pDot += readDequantized(pBuf, pSpec, baseOff + c) * pCoefs[c]
                        }
                    }
                    val personProb = sigmoid(pDot)
                    if (personProb >= 0.55f && personProb > animalProb * 1.05f) {
                        suppressedByPerson = true
                        break
                    }
                }
                if (suppressedByPerson) continue

                mask[dstRow + localX] = animalProb
                if (animalProb >= 0.48f) {
                    sumX += (localX + pad)
                    sumY += (localY + pad)
                    fgCount++
                    probSum += animalProb
                    if (animalProb > bestProb) {
                        bestProb = animalProb
                        bestX = localX + pad
                        bestY = localY + pad
                    }
                }
            }
        }
        if (fgCount < 14) return null

        val avgX = (sumX / fgCount).toInt().coerceIn(pad, pw - pad - 1)
        val avgY = (sumY / fgCount).toInt().coerceIn(pad, ph - pad - 1)
        val seedX = if (mask[avgY * pw + avgX] >= 0.48f) avgX else bestX
        val seedY = if (mask[avgY * pw + avgX] >= 0.48f) avgY else bestY

        val traced = FaceClusteringEngine.traceMaskOuterContour(
            mask = mask,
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
                x = ((pt.x - pad) / gw.toFloat()).coerceIn(0f, 1f),
                y = ((pt.y - pad) / gh.toFloat()).coerceIn(0f, 1f)
            )
        }
        val minX = normPts.minOf { it.x }
        val minY = normPts.minOf { it.y }
        val maxX = normPts.maxOf { it.x }
        val maxY = normPts.maxOf { it.y }
        val tightBox = PersonMemoryEngine.FaceBox(minX, minY, maxX, maxY)
        if (!tightBox.isValidBox || tightBox.width < 0.04f || tightBox.height < 0.04f) return null

        return TracedAnimalResult(
            contourNormalized = normPts,
            tightBox = tightBox,
            meanAnimalProb = (probSum / fgCount).coerceIn(0f, 1f)
        )
    }

    /**
     * Locates pixel-tight individual animal bounding boxes on [bitmap], cleanly separated from
     * any human owners (`COCO person=0`) and background!
     */
    fun detectAnimalRegions(
        bitmap: Bitmap,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): List<SemanticAnimalRegion> {
        if (bitmap.width < 32 || bitmap.height < 32) return emptyList()
        if (!ensureInitialized()) return emptyList()

        synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.28f,
                minPersonScore = 0.35f
            ) ?: return emptyList()
            if (snap.animals.isEmpty()) return emptyList()

            val out = ArrayList<SemanticAnimalRegion>(snap.animals.size)
            for (inst in snap.animals) {
                val traced = decodeAndTraceInstanceLocked(snap, inst, humanFaceBoxes)
                val box = traced?.tightBox ?: inst.origBox
                if (!box.isValidBox || box.width < 0.05f || box.height < 0.05f) continue
                out.add(
                    SemanticAnimalRegion(
                        box = box,
                        areaFraction = box.area,
                        meanAnimalProb = inst.score,
                        seedNormX = box.centerX,
                        seedNormY = box.centerY,
                        cocoClassId = inst.classId
                    )
                )
            }
            return out.sortedByDescending { it.meanAnimalProb * (0.4f + it.areaFraction) }
        }
    }

    /**
     * Two-stage high-precision animal instance silhouette extraction for [targetBox] on [bitmap]:
     *  - **Stage 1 (Full-Photo Instance Lock):** runs YOLOv8n-seg at 640×640 on the photo, finds
     *    the exact animal instance overlapping [targetBox] (even if [targetBox] is an old loose
     *    legacy box spanning owner + dog + pavement!), and cleanly subtracts any touching person!
     *  - **Stage 2 (Zoomed Crop Refinement):** if the localized animal occupies `< 48%` of the
     *    photo, crops tightly around ONLY that animal (+26% padding) and runs YOLOv8n-seg a second
     *    time so the full 160×160 mask concentrates on ears, muzzle, chest, legs, and paws!
     */
    fun extractAnimalSilhouetteForPhoto(
        bitmap: Bitmap,
        targetBox: PersonMemoryEngine.FaceBox,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): TracedAnimalResult? {
        val imgW = bitmap.width
        val imgH = bitmap.height
        if (imgW < 48 || imgH < 48 || !targetBox.isValidBox) return null
        if (!ensureInitialized()) return null

        val stage1: TracedAnimalResult = synchronized(inferenceLock) {
            val snap = runInferenceLocked(
                bitmap = bitmap,
                minAnimalScore = 0.18f,
                minPersonScore = 0.35f
            ) ?: return null
            val chosen = selectBestAnimalInstance(
                instances = snap.animals,
                boxOf = { it.origBox },
                scoreOf = { it.score },
                targetBox = targetBox
            ) ?: return null
            decodeAndTraceInstanceLocked(snap, chosen, humanFaceBoxes) ?: return null
        }

        // Stage 2: Zoom straight into the animal when it occupies < 48% of the photo for razor-sharp ears & paws!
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
                    minPersonScore = 0.35f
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
                    instances = snap2.animals,
                    boxOf = { it.origBox },
                    scoreOf = { it.score },
                    targetBox = targetInS2
                ) ?: return@synchronized stage1
                val traced2 = decodeAndTraceInstanceLocked(snap2, chosen2, humansInS2) ?: return@synchronized stage1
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
                    TracedAnimalResult(fullPts, fullTight, traced2.meanAnimalProb)
                } else {
                    stage1
                }
            }
        } finally {
            s2Bmp.recycle()
        }
    }

    fun close() {
        synchronized(inferenceLock) {
            runCatching { interpreter?.close() }
            interpreter = null
            reusableInputBuffer = null
            reusableOutputBuffers.clear()
        }
    }

    companion object {
        private const val MODEL_ASSET_NAME = "yolov8n-seg-int8.tflite"
        private const val DEFAULT_INPUT_SIZE = 640
        private const val COCO_CLASS_COUNT = 80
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
    }
}
