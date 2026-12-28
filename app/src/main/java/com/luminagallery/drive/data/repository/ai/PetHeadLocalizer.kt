package com.luminagallery.drive.data.repository.ai

import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Zero-cost DINOv2-patch Pet Head Localizer trained on Oxford-IIIT Pet head boxes
 * (`pet_head_probe_v1.bin`: 384 patch weights + 1 bias = 1,540 bytes, < 0.01 ms/crop).
 *
 * Reuses the 16×16 spatial patch tokens already emitted by `pet_embedder_dinov2_small_int8.onnx`
 * during whole-body embedding so horizontal, curled, sitting, and tilted pets all receive an
 * accurate head box with zero extra forward passes.
 */
internal object PetHeadLocalizer {

    private const val DINO_DIM: Int = 384
    private const val GRID_SIDE: Int = 16
    private const val PATCH_COUNT: Int = GRID_SIDE * GRID_SIDE
    private const val MIN_HEAD_CONFIDENCE: Float = 0.35f
    private const val RELATIVE_THRESHOLD_FRAC: Float = 0.52f
    private const val MIN_PATCH_THRESHOLD: Float = 0.28f
    private const val MIN_FOREGROUND_PATCH_ALPHA: Float = 0.12f
    private const val MIN_BOX_SPAN: Float = 0.24f

    data class HeadDetection(
        val box: PersonMemoryEngine.FaceBox,
        val confidence: Float
    )

    private val probeParams: Pair<FloatArray, Float>? by lazy {
        runCatching {
            val totalFloats = DINO_DIM + 1
            val bytes = ByteArray(totalFloats * Float.SIZE_BYTES)
            val stream = PetHeadLocalizer::class.java.getResourceAsStream("/lumina/pet_head_probe_v1.bin")
                ?: return@runCatching null
            DataInputStream(stream).use { it.readFully(bytes) }
            val floats = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val all = FloatArray(totalFloats).also { floats.get(it) }
            all.copyOf(DINO_DIM) to all[DINO_DIM]
        }.getOrNull()
    }

    internal val isAvailable: Boolean
        get() = probeParams != null

    /**
     * Localizes the pet's head in original crop `[0..1]` coordinates directly from raw unflipped
     * DINOv2-Small `224×224` tokens (`[CLS (+4 reg) + 256 patches] × 384`).
     */
    fun localizeFromTokens(
        allTokens: FloatArray,
        numTokens: Int,
        dim: Int,
        patchAlphaWeights: FloatArray,
        contentLeftNorm: Float,
        contentTopNorm: Float,
        contentRightNorm: Float,
        contentBottomNorm: Float,
        minConfidence: Float = MIN_HEAD_CONFIDENCE
    ): HeadDetection? {
        if (dim != DINO_DIM || patchAlphaWeights.size < PATCH_COUNT || numTokens < 1 + PATCH_COUNT) {
            return null
        }
        val (weights, bias) = probeParams ?: return null
        val patchStartToken = (numTokens - PATCH_COUNT).coerceAtLeast(1)
        if (allTokens.size < (patchStartToken + PATCH_COUNT) * dim) return null

        val probs = FloatArray(PATCH_COUNT)
        var peakIdx = -1
        var peakProb = 0f
        for (p in 0 until PATCH_COUNT) {
            if (patchAlphaWeights[p] < MIN_FOREGROUND_PATCH_ALPHA) continue
            val off = (patchStartToken + p) * dim
            var normSq = 0f
            var dot = 0f
            for (d in 0 until dim) {
                val v = allTokens[off + d]
                normSq += v * v
                dot += v * weights[d]
            }
            if (normSq <= 1e-8f) continue
            val logit = ((dot / sqrt(normSq)) + bias).coerceIn(-20f, 20f)
            val prob = (1.0 / (1.0 + exp(-logit.toDouble()))).toFloat()
            probs[p] = prob
            if (prob > peakProb) {
                peakProb = prob
                peakIdx = p
            }
        }
        if (peakIdx < 0 || peakProb < minConfidence) return null

        val cut = max(MIN_PATCH_THRESHOLD, peakProb * RELATIVE_THRESHOLD_FRAC)
        val visited = BooleanArray(PATCH_COUNT)
        val queue = IntArray(PATCH_COUNT)
        var head = 0
        var tail = 0
        queue[tail++] = peakIdx
        visited[peakIdx] = true

        var minGx = GRID_SIDE
        var maxGx = -1
        var minGy = GRID_SIDE
        var maxGy = -1
        while (head < tail) {
            val cur = queue[head++]
            val cy = cur / GRID_SIDE
            val cx = cur % GRID_SIDE
            if (cx < minGx) minGx = cx
            if (cx > maxGx) maxGx = cx
            if (cy < minGy) minGy = cy
            if (cy > maxGy) maxGy = cy
            for (dy in -1..1) {
                val ny = cy + dy
                if (ny !in 0 until GRID_SIDE) continue
                for (dx in -1..1) {
                    if (dx == 0 && dy == 0) continue
                    val nx = cx + dx
                    if (nx !in 0 until GRID_SIDE) continue
                    val nIdx = ny * GRID_SIDE + nx
                    if (!visited[nIdx] && probs[nIdx] >= cut) {
                        visited[nIdx] = true
                        queue[tail++] = nIdx
                    }
                }
            }
        }
        if (maxGx < minGx || maxGy < minGy) return null

        val cSpanW = (contentRightNorm - contentLeftNorm).coerceAtLeast(1e-4f)
        val cSpanH = (contentBottomNorm - contentTopNorm).coerceAtLeast(1e-4f)
        val l224 = minGx / GRID_SIDE.toFloat()
        val r224 = (maxGx + 1) / GRID_SIDE.toFloat()
        val t224 = minGy / GRID_SIDE.toFloat()
        val b224 = (maxGy + 1) / GRID_SIDE.toFloat()

        var nl = ((l224 - contentLeftNorm) / cSpanW).coerceIn(0f, 1f)
        var nr = ((r224 - contentLeftNorm) / cSpanW).coerceIn(0f, 1f)
        var nt = ((t224 - contentTopNorm) / cSpanH).coerceIn(0f, 1f)
        var nb = ((b224 - contentTopNorm) / cSpanH).coerceIn(0f, 1f)

        val bw = nr - nl
        val bh = nb - nt
        // Guard BEFORE expanding to MIN_BOX_SPAN so patches clamped inside letterbox margins
        // never inflate into degenerate synthetic 0.24-wide border strips!
        if (bw <= 0.04f || bh <= 0.04f) return null
        nl = (nl - bw * 0.08f).coerceIn(0f, 1f)
        nr = (nr + bw * 0.08f).coerceIn(0f, 1f)
        nt = (nt - bh * 0.08f).coerceIn(0f, 1f)
        nb = (nb + bh * 0.08f).coerceIn(0f, 1f)

        if (nr - nl < MIN_BOX_SPAN) {
            val cx = (nl + nr) * 0.5f
            nl = (cx - MIN_BOX_SPAN * 0.5f).coerceIn(0f, 1f - MIN_BOX_SPAN)
            nr = min(1f, nl + MIN_BOX_SPAN)
        }
        if (nb - nt < MIN_BOX_SPAN) {
            val cy = (nt + nb) * 0.5f
            nt = (cy - MIN_BOX_SPAN * 0.5f).coerceIn(0f, 1f - MIN_BOX_SPAN)
            nb = min(1f, nt + MIN_BOX_SPAN)
        }
        if (nr <= nl + 0.04f || nb <= nt + 0.04f) return null
        return HeadDetection(
            box = PersonMemoryEngine.FaceBox(left = nl, top = nt, right = nr, bottom = nb),
            confidence = peakProb
        )
    }

    /**
     * Multi-peak DINOv2-patch head localizer handling 2 cuddling/adjacent pets inside one merged
     * YOLO box. Extracts the strongest head peak, masks its neighborhood, and checks for a
     * distinct secondary peak (`>= max(minConfidence, peak1 * 0.68f)`).
     */
    fun localizeMultipleHeadsFromTokens(
        allTokens: FloatArray,
        numTokens: Int,
        dim: Int,
        patchAlphaWeights: FloatArray,
        contentLeftNorm: Float,
        contentTopNorm: Float,
        contentRightNorm: Float,
        contentBottomNorm: Float,
        minConfidence: Float = MIN_HEAD_CONFIDENCE,
        maxHeads: Int = 2,
        minPeakSeparationCells: Int = 4
    ): List<HeadDetection> {
        if (maxHeads <= 0 || dim != DINO_DIM || patchAlphaWeights.size < PATCH_COUNT || numTokens < 1 + PATCH_COUNT) {
            return emptyList()
        }
        val (weights, bias) = probeParams ?: return emptyList()
        val patchStartToken = (numTokens - PATCH_COUNT).coerceAtLeast(1)
        if (allTokens.size < (patchStartToken + PATCH_COUNT) * dim) return emptyList()

        val probs = FloatArray(PATCH_COUNT)
        for (p in 0 until PATCH_COUNT) {
            if (patchAlphaWeights[p] < MIN_FOREGROUND_PATCH_ALPHA) continue
            val off = (patchStartToken + p) * dim
            var normSq = 0f
            var dot = 0f
            for (d in 0 until dim) {
                val v = allTokens[off + d]
                normSq += v * v
                dot += v * weights[d]
            }
            if (normSq <= 1e-8f) continue
            val logit = ((dot / sqrt(normSq)) + bias).coerceIn(-20f, 20f)
            probs[p] = (1.0 / (1.0 + exp(-logit.toDouble()))).toFloat()
        }

        val cSpanW = (contentRightNorm - contentLeftNorm).coerceAtLeast(1e-4f)
        val cSpanH = (contentBottomNorm - contentTopNorm).coerceAtLeast(1e-4f)
        val out = ArrayList<HeadDetection>(maxHeads)
        val suppressed = BooleanArray(PATCH_COUNT)
        var firstPeakProb = 0f

        repeat(maxHeads) { round ->
            var peakIdx = -1
            var peakProb = 0f
            for (p in 0 until PATCH_COUNT) {
                if (!suppressed[p] && probs[p] > peakProb) {
                    peakProb = probs[p]
                    peakIdx = p
                }
            }
            val bar = if (round == 0) minConfidence else max(minConfidence, firstPeakProb * 0.68f)
            if (peakIdx < 0 || peakProb < bar) return out
            if (round == 0) firstPeakProb = peakProb

            val cut = max(MIN_PATCH_THRESHOLD, peakProb * RELATIVE_THRESHOLD_FRAC)
            val visited = BooleanArray(PATCH_COUNT)
            val queue = IntArray(PATCH_COUNT)
            var head = 0
            var tail = 0
            queue[tail++] = peakIdx
            visited[peakIdx] = true
            var minGx = GRID_SIDE; var maxGx = -1; var minGy = GRID_SIDE; var maxGy = -1
            while (head < tail) {
                val cur = queue[head++]
                val cy = cur / GRID_SIDE
                val cx = cur % GRID_SIDE
                if (cx < minGx) minGx = cx
                if (cx > maxGx) maxGx = cx
                if (cy < minGy) minGy = cy
                if (cy > maxGy) maxGy = cy
                for (dy in -1..1) {
                    val ny = cy + dy
                    if (ny !in 0 until GRID_SIDE) continue
                    for (dx in -1..1) {
                        if (dx == 0 && dy == 0) continue
                        val nx = cx + dx
                        if (nx !in 0 until GRID_SIDE) continue
                        val nIdx = ny * GRID_SIDE + nx
                        if (!visited[nIdx] && !suppressed[nIdx] && probs[nIdx] >= cut) {
                            visited[nIdx] = true
                            queue[tail++] = nIdx
                        }
                    }
                }
            }
            val peakY = peakIdx / GRID_SIDE
            val peakX = peakIdx % GRID_SIDE
            for (gy in 0 until GRID_SIDE) {
                for (gx in 0 until GRID_SIDE) {
                    val idx = gy * GRID_SIDE + gx
                    if (visited[idx] || (kotlin.math.abs(gx - peakX) <= minPeakSeparationCells &&
                            kotlin.math.abs(gy - peakY) <= minPeakSeparationCells)
                    ) {
                        suppressed[idx] = true
                    }
                }
            }
            if (maxGx < minGx || maxGy < minGy) return@repeat

            var nl = (((minGx / GRID_SIDE.toFloat()) - contentLeftNorm) / cSpanW).coerceIn(0f, 1f)
            var nr = ((((maxGx + 1) / GRID_SIDE.toFloat()) - contentLeftNorm) / cSpanW).coerceIn(0f, 1f)
            var nt = (((minGy / GRID_SIDE.toFloat()) - contentTopNorm) / cSpanH).coerceIn(0f, 1f)
            var nb = ((((maxGy + 1) / GRID_SIDE.toFloat()) - contentTopNorm) / cSpanH).coerceIn(0f, 1f)
            val bw = nr - nl; val bh = nb - nt
            if (bw <= 0.04f || bh <= 0.04f) return@repeat
            nl = (nl - bw * 0.08f).coerceIn(0f, 1f)
            nr = (nr + bw * 0.08f).coerceIn(0f, 1f)
            nt = (nt - bh * 0.08f).coerceIn(0f, 1f)
            nb = (nb + bh * 0.08f).coerceIn(0f, 1f)
            if (nr - nl < MIN_BOX_SPAN) {
                val cx = (nl + nr) * 0.5f
                nl = (cx - MIN_BOX_SPAN * 0.5f).coerceIn(0f, 1f - MIN_BOX_SPAN)
                nr = min(1f, nl + MIN_BOX_SPAN)
            }
            if (nb - nt < MIN_BOX_SPAN) {
                val cy = (nt + nb) * 0.5f
                nt = (cy - MIN_BOX_SPAN * 0.5f).coerceIn(0f, 1f - MIN_BOX_SPAN)
                nb = min(1f, nt + MIN_BOX_SPAN)
            }
            if (nr > nl + 0.04f && nb > nt + 0.04f) {
                out.add(HeadDetection(PersonMemoryEngine.FaceBox(nl, nt, nr, nb), peakProb))
            }
        }
        return out
    }
}
