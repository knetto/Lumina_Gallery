package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import androidx.compose.runtime.Immutable
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pixel-exact, soft-feathered subject matte mapped to a normalized [cropBox] inside a photo:
 *  - [alphaBitmap]: soft interior matte (white RGB, alpha 0..255) for pixel-exact shimmer fill.
 *  - [edgeBitmap]: whisper-thin (~1.5px) anti-aliased glowing perimeter for iridescent rim shimmer.
 */
@Immutable
data class SubjectPixelMask(
    val faceId: String,
    val cropBox: PersonMemoryEngine.FaceBox,
    val alphaBitmap: Bitmap,
    val edgeBitmap: Bitmap,
    val isPet: Boolean
)

/**
 * Pure-Kotlin pixel-mask math helpers (6-class Selfie Multiclass softmax + Voronoi head separation,
 * connected-component pruning, EdgeSAM mask selection, and smooth sub-pixel edge gradient extraction),
 * separated from Android/ORT/TFLite classes for deterministic JVM unit testing.
 */
internal object SubjectMaskMath {

    /**
     * Expands a detected human [faceBox] into a generous head-and-hair crop box (extra headroom for
     * tall hair/hats/buns, modest chin margin to avoid pulling in the full torso).
     */
    fun computeHeadCropBox(faceBox: PersonMemoryEngine.FaceBox): PersonMemoryEngine.FaceBox {
        val bw = faceBox.width.coerceAtLeast(0.02f)
        val bh = faceBox.height.coerceAtLeast(0.02f)
        val left = (faceBox.left - bw * 0.85f).coerceIn(0f, 1f)
        val right = (faceBox.right + bw * 0.85f).coerceIn(left + 0.02f, 1f)
        val top = (faceBox.top - bh * 1.15f).coerceIn(0f, 1f)
        val bottom = (faceBox.bottom + bh * 0.55f).coerceIn(top + 0.02f, 1f)
        return PersonMemoryEngine.FaceBox(left = left, top = top, right = right, bottom = bottom)
    }

    /**
     * Converts raw `[size × size × 6]` MediaPipe Selfie Multiclass logits
     * (`0=bg, 1=hair, 2=body_skin, 3=face_skin, 4=clothes, 5=accessories`) into a clean `[0..1]`
     * head-only probability matte (`face_skin + hair + head accessories`) strictly isolated to
     * [targetFaceInCrop] using Voronoi separation from [otherFacesInCrop] and center-anchored
     * connected-component pruning so neighboring people's hair never bleeds in!
     */
    fun extractHeadAlphaFromSelfieLogits(
        logits: FloatArray,
        width: Int,
        height: Int,
        targetFaceInCrop: PersonMemoryEngine.FaceBox,
        otherFacesInCrop: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): FloatArray {
        val total = width * height
        if (total <= 0 || logits.size < total * 6) return FloatArray(0)

        val alpha = FloatArray(total)
        val fcx = targetFaceInCrop.centerX
        val fcy = targetFaceInCrop.centerY
        val fRx = (targetFaceInCrop.width * 1.35f).coerceAtLeast(0.14f)
        val fRyUp = (targetFaceInCrop.height * 1.55f).coerceAtLeast(0.18f)
        val fRyDown = (targetFaceInCrop.height * 0.90f).coerceAtLeast(0.12f)
        val invW = 1f / width.coerceAtLeast(1)
        val invH = 1f / height.coerceAtLeast(1)

        for (y in 0 until height) {
            val ny = (y + 0.5f) * invH
            val dy = ny - fcy
            val ry = if (dy < 0f) fRyUp else fRyDown
            val rowOff = y * width
            for (x in 0 until width) {
                val nx = (x + 0.5f) * invW
                val dx = nx - fcx
                val idx = rowOff + x
                val base = idx * 6

                // Numerically stable 6-class softmax
                var maxL = logits[base]
                for (c in 1 until 6) {
                    val v = logits[base + c]
                    if (v > maxL) maxL = v
                }
                val e0 = exp((logits[base] - maxL).toDouble()).toFloat()
                val e1 = exp((logits[base + 1] - maxL).toDouble()).toFloat() // hair
                val e2 = exp((logits[base + 2] - maxL).toDouble()).toFloat() // body_skin
                val e3 = exp((logits[base + 3] - maxL).toDouble()).toFloat() // face_skin
                val e4 = exp((logits[base + 4] - maxL).toDouble()).toFloat() // clothes
                val e5 = exp((logits[base + 5] - maxL).toDouble()).toFloat() // accessories
                val invSum = 1f / (e0 + e1 + e2 + e3 + e4 + e5).coerceAtLeast(1e-6f)

                val pHair = e1 * invSum
                val pFace = e3 * invSum
                val pAcc = e5 * invSum

                // Soft elliptical head envelope (keeps face skin crisp, gently tapers distant hair/clothes)
                val ellDist = hypot(dx / fRx, dy / ry)
                val headWeight = when {
                    ellDist <= 0.85f -> 1f
                    ellDist >= 1.35f -> 0f
                    else -> ((1.35f - ellDist) / 0.50f).coerceIn(0f, 1f)
                }

                // Voronoi separation from any adjacent person's face in group photos
                var voronoiWeight = 1f
                if (otherFacesInCrop.isNotEmpty()) {
                    val distTarget = hypot(dx, dy)
                    for (other in otherFacesInCrop) {
                        val distOther = hypot(nx - other.centerX, ny - other.centerY)
                        if (distOther < distTarget * 0.96f) {
                            val ratio = (distOther / distTarget.coerceAtLeast(1e-4f)).coerceIn(0f, 1f)
                            val w = ((ratio - 0.78f) / 0.18f).coerceIn(0f, 1f)
                            if (w < voronoiWeight) voronoiWeight = w
                        }
                    }
                }

                // Accessories (glasses/hats/earrings) belong to the head only when near the face/crown
                val accWeight = if (ellDist <= 1.05f && ny <= targetFaceInCrop.bottom + targetFaceInCrop.height * 0.15f) {
                    1f
                } else {
                    0f
                }
                val rawHead = (pFace + pHair * headWeight + pAcc * accWeight * headWeight).coerceIn(0f, 1f)
                alpha[idx] = (rawHead * voronoiWeight).coerceIn(0f, 1f)
            }
        }

        // Keep only the connected component anchored at the target face center so stray background
        // hair/heads at the corners of the crop are 100% eliminated.
        keepCenterConnectedComponentInPlace(
            alpha = alpha,
            width = width,
            height = height,
            seedX = (fcx * width).toInt().coerceIn(0, width - 1),
            seedY = (fcy * height).toInt().coerceIn(0, height - 1),
            searchRadius = max(8, (min(targetFaceInCrop.width * width, targetFaceInCrop.height * height) * 0.35f).toInt())
        )
        return alpha
    }

    /**
     * Retains only the foreground connected component touching the seed area (`alpha >= 0.35f`),
     * zeroing disconnected islands while preserving soft anti-aliased boundary pixels adjacent to
     * the main component.
     */
    fun keepCenterConnectedComponentInPlace(
        alpha: FloatArray,
        width: Int,
        height: Int,
        seedX: Int,
        seedY: Int,
        searchRadius: Int = 12
    ) {
        val total = width * height
        if (total <= 0 || alpha.size < total) return

        // Find strongest pixel near the face center to anchor BFS
        var bestIdx = -1
        var bestVal = 0.32f
        val y0 = (seedY - searchRadius).coerceAtLeast(0)
        val y1 = (seedY + searchRadius).coerceAtMost(height - 1)
        val x0 = (seedX - searchRadius).coerceAtLeast(0)
        val x1 = (seedX + searchRadius).coerceAtMost(width - 1)
        for (y in y0..y1) {
            val row = y * width
            for (x in x0..x1) {
                val v = alpha[row + x]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = row + x
                }
            }
        }
        if (bestIdx < 0) return

        val visited = BooleanArray(total)
        val queue = IntArray(total)
        var head = 0
        var tail = 0
        visited[bestIdx] = true
        queue[tail++] = bestIdx

        while (head < tail) {
            val cur = queue[head++]
            val cx = cur % width
            val cy = cur / width
            if (cx > 0) {
                val n = cur - 1
                if (!visited[n] && alpha[n] >= 0.22f) { visited[n] = true; queue[tail++] = n }
            }
            if (cx + 1 < width) {
                val n = cur + 1
                if (!visited[n] && alpha[n] >= 0.22f) { visited[n] = true; queue[tail++] = n }
            }
            if (cy > 0) {
                val n = cur - width
                if (!visited[n] && alpha[n] >= 0.22f) { visited[n] = true; queue[tail++] = n }
            }
            if (cy + 1 < height) {
                val n = cur + width
                if (!visited[n] && alpha[n] >= 0.22f) { visited[n] = true; queue[tail++] = n }
            }
        }

        // Preserve 1-pixel anti-aliased fringe around the kept component, zero all detached islands
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                val idx = row + x
                if (visited[idx]) continue
                val touchesKept = (x > 0 && visited[idx - 1]) ||
                    (x + 1 < width && visited[idx + 1]) ||
                    (y > 0 && visited[idx - width]) ||
                    (y + 1 < height && visited[idx + width])
                if (!touchesKept) {
                    alpha[idx] = 0f
                }
            }
        }
    }

    /**
     * Picks the best mask candidate (`0..numMasks-1`) from EdgeSAM's multi-mask decoder output
     * by combining EdgeSAM's predicted IoU score with geometric IoU agreement against [targetBox],
     * preventing accidental selection of a whole-background mask.
     */
    fun selectBestEdgeSamMaskIndex(
        scores: FloatArray,
        masksFlat: FloatArray,
        numMasks: Int,
        maskSize: Int,
        targetBox: PersonMemoryEngine.FaceBox
    ): Int {
        if (numMasks <= 0 || maskSize <= 0) return 0
        val plane = maskSize * maskSize
        if (masksFlat.size < numMasks * plane) return 0
        var bestIdx = 0
        var bestRank = Float.NEGATIVE_INFINITY
        val invSize = 1f / maskSize.toFloat()

        for (k in 0 until numMasks) {
            val off = k * plane
            var minX = maskSize
            var minY = maskSize
            var maxX = -1
            var maxY = -1
            var fgCount = 0
            for (y in 0 until maskSize) {
                val row = off + y * maskSize
                for (x in 0 until maskSize) {
                    if (masksFlat[row + x] > 0f) {
                        fgCount++
                        if (x < minX) minX = x
                        if (x > maxX) maxX = x
                        if (y < minY) minY = y
                        if (y > maxY) maxY = y
                    }
                }
            }
            if (fgCount < 16 || maxX < minX || maxY < minY) continue
            val mBox = PersonMemoryEngine.FaceBox(
                left = (minX * invSize).coerceIn(0f, 1f),
                top = (minY * invSize).coerceIn(0f, 1f),
                right = ((maxX + 1) * invSize).coerceIn(0f, 1f),
                bottom = ((maxY + 1) * invSize).coerceIn(0f, 1f)
            )
            val boxIou = PersonMemoryEngine.computeIoU(mBox, targetBox)
            val predScore = scores.getOrNull(k)?.coerceIn(0f, 1.2f) ?: 0.5f
            val fgFrac = fgCount.toFloat() / plane.toFloat()
            val bgPenalty = if (fgFrac > 0.78f && targetBox.area < 0.45f) 0.6f else 0f
            val rank = predScore * 0.45f + boxIou * 0.75f - bgPenalty
            if (rank > bestRank) {
                bestRank = rank
                bestIdx = k
            }
        }
        return bestIdx
    }

    /**
     * Computes a whisper-thin, smooth anti-aliased edge intensity map (`[0..1]`) directly from a
     * soft `[0..1]` alpha matte — producing a clean ~1.5px glowing rim for Apple/Samsung-style
     * shimmery highlights with ZERO thick blocky outlines!
     */
    fun computeSoftEdgeGradient(alpha: FloatArray, width: Int, height: Int): FloatArray {
        val total = width * height
        if (total <= 0 || alpha.size < total) return FloatArray(0)
        val edge = FloatArray(total)
        for (y in 0 until height) {
            val row = y * width
            val yUp = (y - 1).coerceAtLeast(0) * width
            val yDn = (y + 1).coerceAtMost(height - 1) * width
            for (x in 0 until width) {
                val idx = row + x
                val xLt = (x - 1).coerceAtLeast(0)
                val xRt = (x + 1).coerceAtMost(width - 1)
                val c = alpha[idx]
                // Local 3x3 morphological gradient (max - min) isolates the exact 1-2px perimeter
                var lo = c
                var hi = c
                val n1 = alpha[yUp + x]; if (n1 < lo) lo = n1; if (n1 > hi) hi = n1
                val n2 = alpha[yDn + x]; if (n2 < lo) lo = n2; if (n2 > hi) hi = n2
                val n3 = alpha[row + xLt]; if (n3 < lo) lo = n3; if (n3 > hi) hi = n3
                val n4 = alpha[row + xRt]; if (n4 < lo) lo = n4; if (n4 > hi) hi = n4
                val n5 = alpha[yUp + xLt]; if (n5 < lo) lo = n5; if (n5 > hi) hi = n5
                val n6 = alpha[yUp + xRt]; if (n6 < lo) lo = n6; if (n6 > hi) hi = n6
                val n7 = alpha[yDn + xLt]; if (n7 < lo) lo = n7; if (n7 > hi) hi = n7
                val n8 = alpha[yDn + xRt]; if (n8 < lo) lo = n8; if (n8 > hi) hi = n8
                val grad = (hi - lo).coerceIn(0f, 1f)
                // Boost crisp transition band gently while keeping flat interior/exterior strictly 0
                edge[idx] = if (grad > 0.08f) {
                    ((grad - 0.08f) / 0.72f).coerceIn(0f, 1f)
                } else {
                    0f
                }
            }
        }
        return edge
    }

    /** Converts a `[0..1]` float matte into a premultiplied white ARGB pixel array (`0xAARRGGBB`). */
    fun alphaToWhiteArgbPixels(alpha: FloatArray): IntArray {
        val out = IntArray(alpha.size)
        for (i in alpha.indices) {
            val a = (alpha[i].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
            out[i] = if (a > 0) (a shl 24) or 0x00FFFFFF else 0
        }
        return out
    }
}

/**
 * On-demand pixel-exact subject highlight engine powering the Viewer's shimmery highlights:
 *  - **Human Heads (face + hair + glasses/hats):** Google MediaPipe **Selfie Multiclass 256×256**
 *    (`selfie_multiclass_256x256.tflite`, 15.6 MB) run on a focused head crop (~35–60 ms).
 *  - **Pets & General Subjects:** **EdgeSAM 3x** (`edge_sam_3x_encoder.onnx` 21 MB +
 *    `edge_sam_3x_decoder.onnx` 15 MB) — encodes a photo ONCE (~180 ms) and decodes every pet
 *    in the photo in ~30 ms with fur-, ear-, paw-, and tail-level pixel accuracy!
 *
 * Strictly lazy-loaded ONLY when the user opens a photo's interactive highlight overlay or Lift
 * Subject, and released automatically on idle / memory pressure (0 MB RAM during library scans!).
 */
internal class SubjectHighlightMaskEngine(private val context: Context) {

    private val env get() = OrtEnvironment.getEnvironment()
    private val selfieLock = Any()
    private val samLock = Any()

    // MediaPipe Selfie Multiclass 256x256 (TFLite)
    private var selfieInterpreter: Interpreter? = null
    private var selfieUnavailable = false
    private var selfieBitmap: Bitmap? = null
    private var selfiePixels: IntArray? = null
    private var selfieInputBuf: ByteBuffer? = null
    private var selfieOutputBuf: Array<Array<Array<FloatArray>>>? = null

    // EdgeSAM 3x (ONNX Runtime CPU)
    private var samEncoder: OrtSession? = null
    private var samDecoder: OrtSession? = null
    private var samUnavailable = false
    private var samImageBitmap: Bitmap? = null
    private var samPixels: IntArray? = null
    private var samChannels: FloatBuffer? = null
    private var cachedSamPhotoKey: String? = null
    private var cachedSamEmbedding: FloatArray? = null

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    val isSelfieMulticlassAvailable: Boolean by lazy {
        hasAsset(SELFIE_MODEL_ASSET_NAME)
    }

    val isEdgeSamAvailable: Boolean by lazy {
        hasAsset(EDGESAM_ENCODER_ASSET_NAME) && hasAsset(EDGESAM_DECODER_ASSET_NAME)
    }

    val activeModelAssetNames: Set<String>
        get() = buildSet {
            if (isEdgeSamAvailable) {
                add(EDGESAM_ENCODER_ASSET_NAME)
                add(EDGESAM_DECODER_ASSET_NAME)
            }
        }

    private fun hasAsset(name: String): Boolean = runCatching {
        context.assets.open(name).use { true }
    }.getOrDefault(false)

    private fun materializeOnnxAsset(assetName: String, minBytes: Long): File? = runCatching {
        val target = File(modelsDir, assetName)
        val expectedSize = runCatching {
            context.assets.openFd(assetName).use { it.length }
        }.getOrDefault(-1L)
        if (target.isFile && target.length() >= minBytes && (expectedSize <= 0L || target.length() == expectedSize)) {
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
        target.takeIf { it.isFile && it.length() >= minBytes }
    }.getOrNull()

    private fun loadTfliteMappedBuffer(assetName: String): ByteBuffer? = runCatching {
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

    private fun ensureSelfieInterpreter(): Interpreter? {
        selfieInterpreter?.let { return it }
        if (selfieUnavailable || !isSelfieMulticlassAvailable) return null
        return try {
            val buf = loadTfliteMappedBuffer(SELFIE_MODEL_ASSET_NAME) ?: run {
                selfieUnavailable = true
                return null
            }
            val opts = Interpreter.Options().apply {
                setNumThreads(2)
                setUseXNNPACK(true)
            }
            Interpreter(buf, opts).also { selfieInterpreter = it }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "Selfie Multiclass OOM — falling back to contour highlight", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "Selfie Multiclass unavailable", e)
            selfieUnavailable = true
            null
        }
    }

    private fun ensureSamSessions(): Pair<OrtSession, OrtSession>? {
        val enc = samEncoder
        val dec = samDecoder
        if (enc != null && dec != null) return enc to dec
        if (samUnavailable || !isEdgeSamAvailable) return null
        return try {
            val encFile = materializeOnnxAsset(EDGESAM_ENCODER_ASSET_NAME, minBytes = 15_000_000L) ?: run {
                samUnavailable = true
                return null
            }
            val decFile = materializeOnnxAsset(EDGESAM_DECODER_ASSET_NAME, minBytes = 10_000_000L) ?: run {
                samUnavailable = true
                return null
            }
            val createdEnc = enc ?: OrtSession.SessionOptions().use { opts ->
                OnnxRuntimeSupport.configureSessionOptions(opts, intraOpThreads = 2, minimizeMemory = true)
                env.createSession(encFile.absolutePath, opts).also { samEncoder = it }
            }
            val createdDec = dec ?: OrtSession.SessionOptions().use { opts ->
                OnnxRuntimeSupport.configureSessionOptions(opts, intraOpThreads = 2, minimizeMemory = true)
                env.createSession(decFile.absolutePath, opts).also { samDecoder = it }
            }
            createdEnc to createdDec
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "EdgeSAM OOM — releasing sessions", oom)
            closeEdgeSamLocked()
            null
        } catch (e: Exception) {
            Log.w(TAG, "EdgeSAM unavailable", e)
            samUnavailable = true
            closeEdgeSamLocked()
            null
        }
    }

    /**
     * Generates a pixel-exact full-head (`face + hair + glasses/hat`) matte for a detected human
     * face via **MediaPipe Selfie Multiclass 256×256**, strictly separated from neighboring faces.
     */
    fun extractHumanHeadMask(
        source: Bitmap,
        faceId: String,
        faceBox: PersonMemoryEngine.FaceBox,
        otherHumanBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): SubjectPixelMask? = synchronized(selfieLock) {
        if (!faceBox.isValidBox || source.width < 32 || source.height < 32) return null
        val interp = ensureSelfieInterpreter() ?: return null
        return try {
            val cropBox = SubjectMaskMath.computeHeadCropBox(faceBox)
            val imgW = source.width
            val imgH = source.height
            val cL = (cropBox.left * imgW).toInt().coerceIn(0, imgW - 2)
            val cT = (cropBox.top * imgH).toInt().coerceIn(0, imgH - 2)
            val cR = (cropBox.right * imgW).toInt().coerceIn(cL + 2, imgW)
            val cB = (cropBox.bottom * imgH).toInt().coerceIn(cT + 2, imgH)
            val actualCropBox = PersonMemoryEngine.FaceBox(
                left = cL.toFloat() / imgW,
                top = cT.toFloat() / imgH,
                right = cR.toFloat() / imgW,
                bottom = cB.toFloat() / imgH
            )
            val cropW = (actualCropBox.right - actualCropBox.left).coerceAtLeast(1e-4f)
            val cropH = (actualCropBox.bottom - actualCropBox.top).coerceAtLeast(1e-4f)

            val workBmp = selfieBitmap ?: Bitmap.createBitmap(SELFIE_SIZE, SELFIE_SIZE, Bitmap.Config.ARGB_8888)
                .also { selfieBitmap = it }
            val paint = Paint(Paint.FILTER_BITMAP_FLAG)
            Canvas(workBmp).drawBitmap(
                source,
                Rect(cL, cT, cR, cB),
                Rect(0, 0, SELFIE_SIZE, SELFIE_SIZE),
                paint
            )
            val px = selfiePixels ?: IntArray(SELFIE_SIZE * SELFIE_SIZE).also { selfiePixels = it }
            workBmp.getPixels(px, 0, SELFIE_SIZE, 0, 0, SELFIE_SIZE, SELFIE_SIZE)

            val inBuf = selfieInputBuf ?: ByteBuffer.allocateDirect(SELFIE_SIZE * SELFIE_SIZE * 3 * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).also { selfieInputBuf = it }
            inBuf.rewind()
            val inv255 = 1f / 255f
            for (rgb in px) {
                inBuf.putFloat(((rgb ushr 16) and 0xFF) * inv255)
                inBuf.putFloat(((rgb ushr 8) and 0xFF) * inv255)
                inBuf.putFloat((rgb and 0xFF) * inv255)
            }
            inBuf.rewind()

            val outArr = selfieOutputBuf ?: Array(1) {
                Array(SELFIE_SIZE) { Array(SELFIE_SIZE) { FloatArray(6) } }
            }.also { selfieOutputBuf = it }
            interp.run(inBuf, outArr)

            // Flatten [256][256][6] -> FloatArray
            val flat = FloatArray(SELFIE_SIZE * SELFIE_SIZE * 6)
            var dst = 0
            val grid = outArr[0]
            for (y in 0 until SELFIE_SIZE) {
                val row = grid[y]
                for (x in 0 until SELFIE_SIZE) {
                    val ch = row[x]
                    flat[dst++] = ch[0]
                    flat[dst++] = ch[1]
                    flat[dst++] = ch[2]
                    flat[dst++] = ch[3]
                    flat[dst++] = ch[4]
                    flat[dst++] = ch[5]
                }
            }

            fun mapIntoCrop(b: PersonMemoryEngine.FaceBox): PersonMemoryEngine.FaceBox =
                PersonMemoryEngine.FaceBox(
                    left = ((b.left - actualCropBox.left) / cropW).coerceIn(0f, 1f),
                    top = ((b.top - actualCropBox.top) / cropH).coerceIn(0f, 1f),
                    right = ((b.right - actualCropBox.left) / cropW).coerceIn(0f, 1f),
                    bottom = ((b.bottom - actualCropBox.top) / cropH).coerceIn(0f, 1f)
                )

            val targetInCrop = mapIntoCrop(faceBox)
            val othersInCrop = otherHumanBoxes
                .filter { it.isValidBox && PersonMemoryEngine.computeIoU(it, faceBox) < 0.35f }
                .map(::mapIntoCrop)

            val alpha = SubjectMaskMath.extractHeadAlphaFromSelfieLogits(
                logits = flat,
                width = SELFIE_SIZE,
                height = SELFIE_SIZE,
                targetFaceInCrop = targetInCrop,
                otherFacesInCrop = othersInCrop
            )
            // Sanity check: make sure Selfie Multiclass actually found the face/head (at least 3% coverage)
            var fgPixels = 0
            for (v in alpha) if (v >= 0.40f) fgPixels++
            val fgFrac = fgPixels.toFloat() / (SELFIE_SIZE * SELFIE_SIZE).toFloat()
            if (fgFrac < 0.03f || fgFrac > 0.94f) return null

            val edge = SubjectMaskMath.computeSoftEdgeGradient(alpha, SELFIE_SIZE, SELFIE_SIZE)
            val alphaBmp = Bitmap.createBitmap(
                SubjectMaskMath.alphaToWhiteArgbPixels(alpha),
                SELFIE_SIZE,
                SELFIE_SIZE,
                Bitmap.Config.ARGB_8888
            )
            val edgeBmp = Bitmap.createBitmap(
                SubjectMaskMath.alphaToWhiteArgbPixels(edge),
                SELFIE_SIZE,
                SELFIE_SIZE,
                Bitmap.Config.ARGB_8888
            )
            SubjectPixelMask(
                faceId = faceId,
                cropBox = actualCropBox,
                alphaBitmap = alphaBmp,
                edgeBitmap = edgeBmp,
                isPet = false
            )
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "Selfie Multiclass inference OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "Selfie Multiclass inference error", e)
            null
        }
    }

    /**
     * Generates a pixel-exact pet/animal matte via **EdgeSAM 3x** (encodes the full photo ONCE per
     * [photoKey] and decodes each pet box in ~30 ms with fur-, ear-, paw-, and tail-level precision!).
     */
    fun extractPetOrSubjectMask(
        source: Bitmap,
        photoKey: String,
        faceId: String,
        targetBox: PersonMemoryEngine.FaceBox,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        isPet: Boolean = true
    ): SubjectPixelMask? = synchronized(samLock) {
        if (!targetBox.isValidBox || source.width < 32 || source.height < 32) return null
        val (enc, dec) = ensureSamSessions() ?: return null
        return try {
            val emb = ensurePhotoSamEmbeddingLocked(enc, source, photoKey) ?: return null
            val embBuf = FloatBuffer.wrap(emb)

            // Build prompt: [box TL (2), box BR (3), optional negative human face centers (0)]
            val negPoints = humanFaceBoxes.filter { hf ->
                hf.isValidBox && PersonMemoryEngine.computeIoU(hf, targetBox) < 0.50f &&
                    hf.centerX in (targetBox.left - 0.08f)..(targetBox.right + 0.08f) &&
                    hf.centerY in (targetBox.top - 0.08f)..(targetBox.bottom + 0.08f)
            }.take(3)

            val numPts = 2 + negPoints.size
            val coordsArr = FloatArray(numPts * 2)
            val labelsArr = FloatArray(numPts)
            coordsArr[0] = (targetBox.left * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[1] = (targetBox.top * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[0] = 2f
            coordsArr[2] = (targetBox.right * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[3] = (targetBox.bottom * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[1] = 3f
            for ((i, hf) in negPoints.withIndex()) {
                val base = (2 + i) * 2
                coordsArr[base] = (hf.centerX * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
                coordsArr[base + 1] = (hf.centerY * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
                labelsArr[2 + i] = 0f
            }

            OnnxTensor.createTensor(env, embBuf, longArrayOf(1L, 256L, 64L, 64L)).use { embTensor ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(coordsArr), longArrayOf(1L, numPts.toLong(), 2L)).use { coordTensor ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(labelsArr), longArrayOf(1L, numPts.toLong())).use { labelTensor ->
                        dec.run(
                            mapOf(
                                "image_embeddings" to embTensor,
                                "point_coords" to coordTensor,
                                "point_labels" to labelTensor
                            )
                        ).use { result ->
                            val scoresTensor = (result.get("scores").orElse(null) as? OnnxTensor)
                                ?: (result.firstOrNull()?.value as? OnnxTensor) ?: return null
                            val masksTensor = (result.get("masks").orElse(null) as? OnnxTensor)
                                ?: (result.lastOrNull()?.value as? OnnxTensor) ?: return null

                            val scoresFb = scoresTensor.floatBuffer
                            val numMasks = scoresFb.remaining().coerceIn(1, 4)
                            val scores = FloatArray(numMasks)
                            scoresFb.get(scores)

                            val masksFb = masksTensor.floatBuffer
                            val plane = SAM_MASK_SIZE * SAM_MASK_SIZE
                            if (masksFb.remaining() < numMasks * plane) return null
                            val allMasks = FloatArray(numMasks * plane)
                            masksFb.get(allMasks)

                            val bestIdx = SubjectMaskMath.selectBestEdgeSamMaskIndex(
                                scores = scores,
                                masksFlat = allMasks,
                                numMasks = numMasks,
                                maskSize = SAM_MASK_SIZE,
                                targetBox = targetBox
                            )
                            val bestOff = bestIdx * plane
                            val fullAlpha = FloatArray(plane)
                            var minX = SAM_MASK_SIZE
                            var minY = SAM_MASK_SIZE
                            var maxX = -1
                            var maxY = -1
                            var fgCount = 0
                            for (y in 0 until SAM_MASK_SIZE) {
                                val row = y * SAM_MASK_SIZE
                                for (x in 0 until SAM_MASK_SIZE) {
                                    val logit = allMasks[bestOff + row + x]
                                    // Crisp sigmoid around 0-logit boundary (soft 2px feathering, zero blocky artifacts)
                                    val p = (1.0 / (1.0 + exp((-logit.coerceIn(-12f, 12f) * 1.35f).toDouble()))).toFloat()
                                    val cleanP = if (p < 0.08f) 0f else if (p > 0.94f) 1f else p
                                    fullAlpha[row + x] = cleanP
                                    if (cleanP >= 0.45f) {
                                        fgCount++
                                        if (x < minX) minX = x
                                        if (x > maxX) maxX = x
                                        if (y < minY) minY = y
                                        if (y > maxY) maxY = y
                                    }
                                }
                            }
                            if (fgCount < 16 || maxX < minX || maxY < minY) return null

                            // Tightly crop the 256x256 matte (+4px padding for edge glow) so rendering stays ultra-light
                            val pad = 4
                            val cX0 = (minX - pad).coerceAtLeast(0)
                            val cY0 = (minY - pad).coerceAtLeast(0)
                            val cX1 = (maxX + 1 + pad).coerceAtMost(SAM_MASK_SIZE)
                            val cY1 = (maxY + 1 + pad).coerceAtMost(SAM_MASK_SIZE)
                            val cw = (cX1 - cX0).coerceAtLeast(2)
                            val ch = (cY1 - cY0).coerceAtLeast(2)
                            val croppedAlpha = FloatArray(cw * ch)
                            for (y in 0 until ch) {
                                val srcRow = (cY0 + y) * SAM_MASK_SIZE + cX0
                                System.arraycopy(fullAlpha, srcRow, croppedAlpha, y * cw, cw)
                            }
                            val edge = SubjectMaskMath.computeSoftEdgeGradient(croppedAlpha, cw, ch)
                            val alphaBmp = Bitmap.createBitmap(
                                SubjectMaskMath.alphaToWhiteArgbPixels(croppedAlpha),
                                cw,
                                ch,
                                Bitmap.Config.ARGB_8888
                            )
                            val edgeBmp = Bitmap.createBitmap(
                                SubjectMaskMath.alphaToWhiteArgbPixels(edge),
                                cw,
                                ch,
                                Bitmap.Config.ARGB_8888
                            )
                            val invM = 1f / SAM_MASK_SIZE.toFloat()
                            SubjectPixelMask(
                                faceId = faceId,
                                cropBox = PersonMemoryEngine.FaceBox(
                                    left = (cX0 * invM).coerceIn(0f, 1f),
                                    top = (cY0 * invM).coerceIn(0f, 1f),
                                    right = (cX1 * invM).coerceIn(0f, 1f),
                                    bottom = (cY1 * invM).coerceIn(0f, 1f)
                                ),
                                alphaBitmap = alphaBmp,
                                edgeBitmap = edgeBmp,
                                isPet = isPet
                            )
                        }
                    }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "EdgeSAM decode OOM", oom)
            closeEdgeSamLocked()
            null
        } catch (e: Exception) {
            Log.w(TAG, "EdgeSAM decode error", e)
            null
        }
    }

    private fun ensurePhotoSamEmbeddingLocked(
        enc: OrtSession,
        source: Bitmap,
        photoKey: String
    ): FloatArray? {
        if (cachedSamPhotoKey == photoKey && cachedSamEmbedding != null) {
            return cachedSamEmbedding
        }
        val workBmp = samImageBitmap ?: Bitmap.createBitmap(SAM_INPUT_SIZE, SAM_INPUT_SIZE, Bitmap.Config.ARGB_8888)
            .also { samImageBitmap = it }
        Canvas(workBmp).drawBitmap(
            source,
            null,
            Rect(0, 0, SAM_INPUT_SIZE, SAM_INPUT_SIZE),
            Paint(Paint.FILTER_BITMAP_FLAG)
        )
        val px = samPixels ?: IntArray(SAM_INPUT_SIZE * SAM_INPUT_SIZE).also { samPixels = it }
        workBmp.getPixels(px, 0, SAM_INPUT_SIZE, 0, 0, SAM_INPUT_SIZE, SAM_INPUT_SIZE)

        val plane = SAM_INPUT_SIZE * SAM_INPUT_SIZE
        val buf = samChannels ?: ByteBuffer.allocateDirect(plane * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().also { samChannels = it }
        val inv255 = 1f / 255f
        for (i in 0 until plane) {
            val rgb = px[i]
            buf.put(i, ((rgb ushr 16) and 0xFF) * inv255)
            buf.put(i + plane, ((rgb ushr 8) and 0xFF) * inv255)
            buf.put(i + 2 * plane, (rgb and 0xFF) * inv255)
        }
        buf.rewind()

        return OnnxTensor.createTensor(
            env,
            buf,
            longArrayOf(1L, 3L, SAM_INPUT_SIZE.toLong(), SAM_INPUT_SIZE.toLong())
        ).use { tensor ->
            enc.run(mapOf("image" to tensor)).use { result ->
                val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                val fb = outTensor.floatBuffer
                val expected = 256 * 64 * 64
                if (fb.remaining() < expected) return null
                val emb = FloatArray(expected)
                fb.get(emb)
                cachedSamPhotoKey = photoKey
                cachedSamEmbedding = emb
                emb
            }
        }
    }

    private fun closeEdgeSamLocked() {
        runCatching { samEncoder?.close() }
        runCatching { samDecoder?.close() }
        samEncoder = null
        samDecoder = null
        samImageBitmap?.recycle()
        samImageBitmap = null
        samPixels = null
        samChannels = null
        cachedSamPhotoKey = null
        cachedSamEmbedding = null
    }

    fun close() {
        synchronized(selfieLock) {
            runCatching { selfieInterpreter?.close() }
            selfieInterpreter = null
            selfieUnavailable = false
            selfieBitmap?.recycle()
            selfieBitmap = null
            selfiePixels = null
            selfieInputBuf = null
            selfieOutputBuf = null
        }
        synchronized(samLock) {
            closeEdgeSamLocked()
            samUnavailable = false
        }
    }

    companion object {
        private const val TAG = "SubjectHighlightMask"
        const val SELFIE_MODEL_ASSET_NAME = "selfie_multiclass_256x256.tflite"
        const val EDGESAM_ENCODER_ASSET_NAME = "edge_sam_3x_encoder.onnx"
        const val EDGESAM_DECODER_ASSET_NAME = "edge_sam_3x_decoder.onnx"
        private const val SELFIE_SIZE = 256
        private const val SAM_INPUT_SIZE = 1024
        private const val SAM_MASK_SIZE = 256
    }
}
