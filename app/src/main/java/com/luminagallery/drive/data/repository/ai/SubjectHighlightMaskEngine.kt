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
     * Expands a detected human [faceBox] into a balanced head-and-hair crop box (generous enough
     * for full hair/hats/ears while staying tight enough to prevent dark ceilings or lower torso
     * shadows from bleeding into the head matte).
     */
    fun computeHeadCropBox(faceBox: PersonMemoryEngine.FaceBox): PersonMemoryEngine.FaceBox {
        val bw = faceBox.width.coerceAtLeast(0.02f)
        val bh = faceBox.height.coerceAtLeast(0.02f)
        val left = (faceBox.left - bw * 0.65f).coerceIn(0f, 1f)
        val right = (faceBox.right + bw * 0.65f).coerceIn(left + 0.02f, 1f)
        val top = (faceBox.top - bh * 0.68f).coerceIn(0f, 1f)
        val bottom = (faceBox.bottom + bh * 0.38f).coerceIn(top + 0.02f, 1f)
        return PersonMemoryEngine.FaceBox(left = left, top = top, right = right, bottom = bottom)
    }

    /**
     * Converts raw `[size × size × 6]` MediaPipe Selfie Multiclass logits
     * (`0=bg, 1=hair, 2=body_skin, 3=face_skin, 4=clothes, 5=accessories`) into a clean `[0..1]`
     * head-only probability matte (`face_skin + hair + head accessories`) strictly isolated to
     * [targetFaceInCrop] using Voronoi separation from [otherFacesInCrop], dark-shadow hair
     * gating (preventing dim ceilings/backgrounds from forming spires above the head), and
     * center-anchored connected-component pruning.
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
        val fRx = (targetFaceInCrop.width * 1.15f).coerceAtLeast(0.14f)
        val fRyUp = (targetFaceInCrop.height * 1.02f).coerceAtLeast(0.15f)
        val fRyDown = (targetFaceInCrop.height * 0.82f).coerceAtLeast(0.12f)
        val invW = 1f / width.coerceAtLeast(1)
        val invH = 1f / height.coerceAtLeast(1)

        for (y in 0 until height) {
            val ny = (y + 0.5f) * invH
            val dy = ny - fcy
            val ry = if (dy < 0f) fRyUp else fRyDown
            val aboveForehead = ny < targetFaceInCrop.top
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
                val e0 = exp((logits[base] - maxL).toDouble()).toFloat()     // background
                val e1 = exp((logits[base + 1] - maxL).toDouble()).toFloat() // hair
                val e2 = exp((logits[base + 2] - maxL).toDouble()).toFloat() // body_skin
                val e3 = exp((logits[base + 3] - maxL).toDouble()).toFloat() // face_skin
                val e4 = exp((logits[base + 4] - maxL).toDouble()).toFloat() // clothes
                val e5 = exp((logits[base + 5] - maxL).toDouble()).toFloat() // accessories
                val invSum = 1f / (e0 + e1 + e2 + e3 + e4 + e5).coerceAtLeast(1e-6f)

                val pBg = e0 * invSum
                val pHair = e1 * invSum
                val pFace = e3 * invSum
                val pAcc = e5 * invSum

                // Tight, anatomically realistic elliptical head envelope (prevents ceiling/wall leaks)
                val ellDist = hypot(dx / fRx, dy / ry)
                val headWeight = when {
                    ellDist <= 0.78f -> 1f
                    ellDist >= 1.12f -> 0f
                    else -> AiCreativeMath.smoothstep(1.12f, 0.78f, ellDist)
                }

                // Dark-room hair leak guard: require stronger hair certainty above the forehead so
                // dark walls/windows behind dark hair never balloon into a ghost spire above the head.
                val gatedHair = if (aboveForehead) {
                    val conf = AiCreativeMath.smoothstep(0.46f, 0.80f, pHair)
                    val marginOverBg = if (pHair > pBg * 1.25f) 1f else AiCreativeMath.smoothstep(0.75f, 1.25f, pHair / pBg.coerceAtLeast(1e-3f))
                    pHair * conf * marginOverBg
                } else {
                    pHair * AiCreativeMath.smoothstep(0.24f, 0.58f, pHair)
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
                val accWeight = if (ellDist <= 1.00f && ny <= targetFaceInCrop.bottom + targetFaceInCrop.height * 0.12f) {
                    1f
                } else {
                    0f
                }
                val rawHead = (pFace + gatedHair * headWeight + pAcc * accWeight * headWeight).coerceIn(0f, 1f)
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
     * Picks the best mask candidate (`0..numMasks-1`) from EdgeSAM 3x's multi-granularity
     * point-prompt decoder output for a finger hold at normalized `([tapNormX], [tapNormY])`.
     *
     * EdgeSAM 3x returns 4 masks: `k = 0` (single-mask token) and `k = 1..3` (SAM's 3
     * multi-granularity tokens: part, whole object, group/scene). This scorer:
     *  1. Requires foreground coverage right at (or within 2px of) the held point.
     *  2. Rejects whole-background masks and microscopic noise speckles.
     *  3. Balances EdgeSAM's predicted IoU score with clean whole-object preference so holding a
     *     person/pet lifts the whole person/pet while holding a distinct cup/car/bag lifts only
     *     that exact object.
     *  4. Returns `-1` if no candidate represents a valid foreground object at the tap point.
     */
    fun selectBestPointSamMaskIndex(
        scores: FloatArray,
        masksFlat: FloatArray,
        numMasks: Int,
        maskSize: Int,
        tapNormX: Float,
        tapNormY: Float,
        hintBox: PersonMemoryEngine.FaceBox? = null
    ): Int {
        if (numMasks <= 0 || maskSize <= 0) return -1
        val plane = maskSize * maskSize
        if (masksFlat.size < numMasks * plane) return -1

        val tapX = (tapNormX.coerceIn(0f, 1f) * (maskSize - 1)).roundToInt().coerceIn(0, maskSize - 1)
        val tapY = (tapNormY.coerceIn(0f, 1f) * (maskSize - 1)).roundToInt().coerceIn(0, maskSize - 1)
        val invSize = 1f / maskSize.toFloat()

        var bestIdx = -1
        var bestRank = Float.NEGATIVE_INFINITY

        for (k in 0 until numMasks) {
            val off = k * plane
            val centerLogit = masksFlat[off + tapY * maskSize + tapX]
            var patchMaxLogit = centerLogit
            var patchFg = 0
            var patchTotal = 0
            val py0 = (tapY - 2).coerceAtLeast(0)
            val py1 = (tapY + 2).coerceAtMost(maskSize - 1)
            val px0 = (tapX - 2).coerceAtLeast(0)
            val px1 = (tapX + 2).coerceAtMost(maskSize - 1)
            for (y in py0..py1) {
                val row = off + y * maskSize
                for (x in px0..px1) {
                    val v = masksFlat[row + x]
                    if (v > patchMaxLogit) patchMaxLogit = v
                    if (v > 0f) patchFg++
                    patchTotal++
                }
            }
            // Candidate must actually cover the tapped object
            if (centerLogit < -0.5f && patchMaxLogit < 0.25f) continue

            var minX = maskSize
            var minY = maskSize
            var maxX = -1
            var maxY = -1
            var fgCount = 0
            var borderFg = 0
            var borderTotal = 0
            for (y in 0 until maskSize) {
                val row = off + y * maskSize
                val isBorderY = y <= 1 || y >= maskSize - 2
                for (x in 0 until maskSize) {
                    val isFg = masksFlat[row + x] > 0f
                    if (isBorderY || x <= 1 || x >= maskSize - 2) {
                        borderTotal++
                        if (isFg) borderFg++
                    }
                    if (isFg) {
                        fgCount++
                        if (x < minX) minX = x
                        if (x > maxX) maxX = x
                        if (y < minY) minY = y
                        if (y > maxY) maxY = y
                    }
                }
            }
            val fgFrac = fgCount.toFloat() / plane.toFloat()
            if (fgFrac < 0.0025f || fgFrac > 0.86f || maxX < minX || maxY < minY) continue

            // Check how many of the 4 image corners are foreground (strong indicator of background/sky/wall)
            val cPad = (maskSize / 32).coerceIn(2, 6)
            val cornerCoords = arrayOf(
                cPad to cPad,
                (maskSize - 1 - cPad) to cPad,
                cPad to (maskSize - 1 - cPad),
                (maskSize - 1 - cPad) to (maskSize - 1 - cPad)
            )
            var cornersHit = 0
            for ((cx, cy) in cornerCoords) {
                if (masksFlat[off + cy * maskSize + cx] > 0f) cornersHit++
            }
            val borderFrac = if (borderTotal > 0) borderFg.toFloat() / borderTotal.toFloat() else 0f
            val isLikelyBackground = (cornersHit >= 3 && borderFrac > 0.56f && fgFrac > 0.34f) ||
                (cornersHit == 4 && fgFrac > 0.26f) ||
                (fgFrac > 0.72f && borderFrac > 0.45f)

            val predScore = (scores.getOrNull(k) ?: 0.5f).coerceIn(0f, 1.15f)
            val patchFgFrac = if (patchTotal > 0) patchFg.toFloat() / patchTotal.toFloat() else 0f
            val tapBonus = when {
                centerLogit > 0.35f -> 0.06f
                centerLogit > 0f -> 0.04f
                patchFgFrac >= 0.25f -> 0.01f
                else -> -0.09f
            }
            // Favor clean single-object granularity (whole object over tiny sub-parts when scores tie)
            val granularityBonus = when {
                isLikelyBackground -> -0.50f
                fgFrac in 0.018f..0.55f -> 0.045f
                fgFrac < 0.009f -> -0.04f
                fgFrac > 0.68f -> -0.18f
                else -> 0.01f
            }
            // SAM multimask tokens are k = 1..3; gently favor k = 2 (whole object) on close ties and
            // keep k = 0 as slight fallback when multimask tokens are available.
            val tokenAdjust = when {
                numMasks >= 4 && k == 0 -> -0.045f
                k == 2 && !isLikelyBackground && fgFrac in 0.025f..0.58f -> 0.035f
                else -> 0f
            }
            // Optional gentle boost when the mask cleanly encompasses a known face/pet at the tap point
            val hintBonus = if (hintBox != null && hintBox.isValidBox && !isLikelyBackground) {
                val mBox = PersonMemoryEngine.FaceBox(
                    left = (minX * invSize).coerceIn(0f, 1f),
                    top = (minY * invSize).coerceIn(0f, 1f),
                    right = ((maxX + 1) * invSize).coerceIn(0f, 1f),
                    bottom = ((maxY + 1) * invSize).coerceIn(0f, 1f)
                )
                val iL = max(mBox.left, hintBox.left)
                val iT = max(mBox.top, hintBox.top)
                val iR = min(mBox.right, hintBox.right)
                val iB = min(mBox.bottom, hintBox.bottom)
                val inter = (iR - iL).coerceAtLeast(0f) * (iB - iT).coerceAtLeast(0f)
                val coverage = (inter / hintBox.area.coerceAtLeast(1e-4f)).coerceIn(0f, 1f)
                if (coverage >= 0.60f) coverage * 0.06f else -0.03f
            } else {
                0f
            }

            val rank = predScore + tapBonus + granularityBonus + tokenAdjust + hintBonus
            if (rank > bestRank) {
                bestRank = rank
                bestIdx = k
            }
        }
        return bestIdx
    }

    /**
     * Computes a rotation-invariant, whisper-thin anti-aliased edge intensity map (`[0..1]`) via
     * isotropic Sobel gradient magnitude directly from a smooth `[0..1]` alpha matte — eliminating
     * blocky staircase pixels along diagonal curves (cat ears, backs, hair, cheeks)!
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
                val xLt = (x - 1).coerceAtLeast(0)
                val xRt = (x + 1).coerceAtMost(width - 1)
                val tl = alpha[yUp + xLt]
                val tc = alpha[yUp + x]
                val tr = alpha[yUp + xRt]
                val ml = alpha[row + xLt]
                val mr = alpha[row + xRt]
                val bl = alpha[yDn + xLt]
                val bc = alpha[yDn + x]
                val br = alpha[yDn + xRt]
                val gx = (tr + 2f * mr + br) - (tl + 2f * ml + bl)
                val gy = (bl + 2f * bc + br) - (tl + 2f * tc + tr)
                // Isotropic Sobel magnitude (max 4.0 on a crisp 0->1 step; smooth ~1.2-2.8 on anti-aliased rims)
                val mag = (hypot(gx.toDouble(), gy.toDouble()).toFloat() / 2.65f).coerceIn(0f, 1f)
                edge[row + x] = if (mag > 0.06f) {
                    AiCreativeMath.smoothstep(0.06f, 0.78f, mag)
                } else {
                    0f
                }
            }
        }
        return edge
    }

    /**
     * O(W*H) separable box-blur smoothing pass for float alpha mattes (2 passes approximate a silky
     * Gaussian kernel that rounds off jagged low-res staircase edges into fluid organic curves).
     */
    fun smoothAlphaInPlace(
        alpha: FloatArray,
        width: Int,
        height: Int,
        radius: Int,
        passes: Int = 2
    ) {
        val total = width * height
        if (radius <= 0 || passes <= 0 || width < 3 || height < 3 || alpha.size < total) return
        val temp = FloatArray(total)
        val invSpan = 1f / (radius * 2 + 1).toFloat()
        repeat(passes) {
            for (y in 0 until height) {
                val row = y * width
                var sum = 0f
                for (k in -radius..radius) {
                    sum += alpha[row + k.coerceIn(0, width - 1)]
                }
                for (x in 0 until width) {
                    temp[row + x] = (sum * invSpan).coerceIn(0f, 1f)
                    val outIdx = (x - radius).coerceIn(0, width - 1)
                    val inIdx = (x + radius + 1).coerceIn(0, width - 1)
                    sum += alpha[row + inIdx] - alpha[row + outIdx]
                }
            }
            for (x in 0 until width) {
                var sum = 0f
                for (k in -radius..radius) {
                    sum += temp[k.coerceIn(0, height - 1) * width + x]
                }
                for (y in 0 until height) {
                    alpha[y * width + x] = (sum * invSpan).coerceIn(0f, 1f)
                    val outIdx = (y - radius).coerceIn(0, height - 1)
                    val inIdx = (y + radius + 1).coerceIn(0, height - 1)
                    sum += temp[inIdx * width + x] - temp[outIdx * width + x]
                }
            }
        }
    }

    /**
     * Smoothly dissolves interior crop borders (edges where [cropBox] does NOT touch the actual
     * outer boundary of the photo) so long hair/shoulders extending past a head crop fade softly
     * instead of ending on a hard flat horizontal or vertical cutoff shelf!
     */
    fun featherInteriorCropEdgesInPlace(
        alpha: FloatArray,
        width: Int,
        height: Int,
        cropBox: PersonMemoryEngine.FaceBox,
        featherFrac: Float = 0.08f
    ) {
        if (width < 8 || height < 8 || alpha.size < width * height) return
        val fadeL = if (cropBox.left > 0.015f) (width * featherFrac).roundToInt().coerceAtLeast(2) else 0
        val fadeR = if (cropBox.right < 0.985f) (width * featherFrac).roundToInt().coerceAtLeast(2) else 0
        val fadeT = if (cropBox.top > 0.015f) (height * featherFrac).roundToInt().coerceAtLeast(2) else 0
        val fadeB = if (cropBox.bottom < 0.985f) (height * (featherFrac * 1.4f)).roundToInt().coerceAtLeast(3) else 0
        if (fadeL == 0 && fadeR == 0 && fadeT == 0 && fadeB == 0) return

        for (y in 0 until height) {
            var wy = 1f
            if (fadeT > 0 && y < fadeT) {
                wy = min(wy, AiCreativeMath.smoothstep(0f, fadeT.toFloat(), y.toFloat()))
            }
            val distB = height - 1 - y
            if (fadeB > 0 && distB < fadeB) {
                wy = min(wy, AiCreativeMath.smoothstep(0f, fadeB.toFloat(), distB.toFloat()))
            }
            val row = y * width
            for (x in 0 until width) {
                var w = wy
                if (fadeL > 0 && x < fadeL) {
                    w = min(w, AiCreativeMath.smoothstep(0f, fadeL.toFloat(), x.toFloat()))
                }
                val distR = width - 1 - x
                if (fadeR > 0 && distR < fadeR) {
                    w = min(w, AiCreativeMath.smoothstep(0f, fadeR.toFloat(), distR.toFloat()))
                }
                if (w < 0.999f) {
                    alpha[row + x] *= w
                }
            }
        }
    }

    /**
     * Upsamples a coarse neural matte (`srcW × srcH`) to crisp display resolution (`dstW × dstH`)
     * using smooth bilinear sampling followed by organic curve rounding (`smoothAlphaInPlace` +
     * gentle S-curve) so low-res 90px–256px neural grids never produce blocky pixel staircases!
     */
    fun upsampleAndSmoothAlpha(
        srcAlpha: FloatArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int,
        smoothRadius: Int = 3
    ): FloatArray {
        val out = FloatArray(dstW * dstH)
        if (srcW < 2 || srcH < 2 || dstW < 2 || dstH < 2 || srcAlpha.size < srcW * srcH) return out
        val invW = 1f / (dstW - 1).toFloat()
        val invH = 1f / (dstH - 1).toFloat()
        for (y in 0 until dstH) {
            val v = y * invH
            val row = y * dstW
            for (x in 0 until dstW) {
                out[row + x] = AiCreativeMath.bilinearSample(srcAlpha, srcW, srcH, x * invW, v)
            }
        }
        if (smoothRadius > 0) {
            smoothAlphaInPlace(out, dstW, dstH, radius = smoothRadius, passes = 2)
        }
        for (i in out.indices) {
            out[i] = AiCreativeMath.smoothstep(0.24f, 0.76f, out[i])
        }
        return out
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

    val isSelfieMulticlassAvailable: Boolean
        get() = hasAsset(SELFIE_MODEL_ASSET_NAME)

    val isEdgeSamAvailable: Boolean
        get() = hasAsset(EDGESAM_ENCODER_ASSET_NAME) && hasAsset(EDGESAM_DECODER_ASSET_NAME)

    val activeModelAssetNames: Set<String>
        get() = buildSet {
            if (isSelfieMulticlassAvailable) add(SELFIE_MODEL_ASSET_NAME)
            if (isEdgeSamAvailable) {
                add(EDGESAM_ENCODER_ASSET_NAME)
                add(EDGESAM_DECODER_ASSET_NAME)
            }
        }

    fun onModelPackUpdated() {
        synchronized(selfieLock) {
            if (selfieInterpreter == null) selfieUnavailable = false
        }
        synchronized(samLock) {
            if (samEncoder == null || samDecoder == null) samUnavailable = false
        }
    }

    private fun hasAsset(name: String): Boolean =
        AiModelStorage.hasModel(context, name, minBytes = 1_000_000L)

    private fun materializeOnnxAsset(assetName: String, minBytes: Long): File? =
        AiModelStorage.resolveModelFile(context, assetName, minBytes = minBytes)

    private fun loadTfliteMappedBuffer(assetName: String): ByteBuffer? =
        AiModelStorage.loadMappedByteBuffer(context, assetName, minBytes = 1_000_000L)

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

            val (alphaBmp, edgeBmp) = buildSmoothHighlightBitmaps(
                source = source,
                cropBox = actualCropBox,
                rawAlpha = alpha,
                rawW = SELFIE_SIZE,
                rawH = SELFIE_SIZE,
                featherInteriorCrop = true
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
     * Generates a full-person `[0..1]` matte (`hair + face + body + clothes + accessories = 1 - pBg`)
     * inside [cropBox] via **MediaPipe Selfie Multiclass 256×256** (~35 ms) to enrich Lift Subject
     * cutouts with strand-level hair, ear, and collar precision!
     */
    fun extractFullPersonAlphaInCrop(
        source: Bitmap,
        cropBox: PersonMemoryEngine.FaceBox
    ): FloatArray? = synchronized(selfieLock) {
        if (!cropBox.isValidBox || source.width < 32 || source.height < 32) return null
        val interp = ensureSelfieInterpreter() ?: return null
        return try {
            val imgW = source.width
            val imgH = source.height
            val cL = (cropBox.left * imgW).toInt().coerceIn(0, imgW - 2)
            val cT = (cropBox.top * imgH).toInt().coerceIn(0, imgH - 2)
            val cR = (cropBox.right * imgW).toInt().coerceIn(cL + 2, imgW)
            val cB = (cropBox.bottom * imgH).toInt().coerceIn(cT + 2, imgH)

            val workBmp = selfieBitmap ?: Bitmap.createBitmap(SELFIE_SIZE, SELFIE_SIZE, Bitmap.Config.ARGB_8888)
                .also { selfieBitmap = it }
            Canvas(workBmp).drawBitmap(
                source,
                Rect(cL, cT, cR, cB),
                Rect(0, 0, SELFIE_SIZE, SELFIE_SIZE),
                Paint(Paint.FILTER_BITMAP_FLAG)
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

            val alpha = FloatArray(SELFIE_SIZE * SELFIE_SIZE)
            val grid = outArr[0]
            var dst = 0
            for (y in 0 until SELFIE_SIZE) {
                val row = grid[y]
                for (x in 0 until SELFIE_SIZE) {
                    val ch = row[x]
                    var maxL = ch[0]
                    for (c in 1 until 6) if (ch[c] > maxL) maxL = ch[c]
                    val e0 = exp((ch[0] - maxL).toDouble()).toFloat() // background
                    var sum = e0
                    for (c in 1 until 6) sum += exp((ch[c] - maxL).toDouble()).toFloat()
                    val pBg = e0 / sum.coerceAtLeast(1e-6f)
                    alpha[dst++] = (1f - pBg).coerceIn(0f, 1f)
                }
            }
            alpha
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "Selfie Multiclass full-person OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "Selfie Multiclass full-person error", e)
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
            // Tiny 2.5% breathing margin around YOLO pet boxes so ear tips, paws & tails never get clipped
            val boxPadX = targetBox.width * 0.025f
            val boxPadY = targetBox.height * 0.025f
            coordsArr[0] = ((targetBox.left - boxPadX) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[1] = ((targetBox.top - boxPadY) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[0] = 2f
            coordsArr[2] = ((targetBox.right + boxPadX) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[3] = ((targetBox.bottom + boxPadY) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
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
                            for (i in 0 until plane) {
                                val logit = allMasks[bestOff + i]
                                val p = (1.0 / (1.0 + exp((-logit.coerceIn(-12f, 12f) * 1.35f).toDouble()))).toFloat()
                                fullAlpha[i] = if (p < 0.06f) 0f else if (p > 0.95f) 1f else p
                            }
                            // Remove any detached stray islands outside the pet/subject
                            val seedX = (targetBox.centerX * (SAM_MASK_SIZE - 1)).roundToInt().coerceIn(0, SAM_MASK_SIZE - 1)
                            val seedY = (targetBox.centerY * (SAM_MASK_SIZE - 1)).roundToInt().coerceIn(0, SAM_MASK_SIZE - 1)
                            SubjectMaskMath.keepCenterConnectedComponentInPlace(
                                alpha = fullAlpha,
                                width = SAM_MASK_SIZE,
                                height = SAM_MASK_SIZE,
                                seedX = seedX,
                                seedY = seedY,
                                searchRadius = max(10, (min(targetBox.width, targetBox.height) * SAM_MASK_SIZE * 0.35f).toInt())
                            )

                            var minX = SAM_MASK_SIZE
                            var minY = SAM_MASK_SIZE
                            var maxX = -1
                            var maxY = -1
                            var fgCount = 0
                            for (y in 0 until SAM_MASK_SIZE) {
                                val row = y * SAM_MASK_SIZE
                                for (x in 0 until SAM_MASK_SIZE) {
                                    if (fullAlpha[row + x] >= 0.45f) {
                                        fgCount++
                                        if (x < minX) minX = x
                                        if (x > maxX) maxX = x
                                        if (y < minY) minY = y
                                        if (y > maxY) maxY = y
                                    }
                                }
                            }
                            if (fgCount < 16 || maxX < minX || maxY < minY) return null

                            // Tightly crop the 256x256 matte (+6px padding so smooth rim glow never clips!)
                            val pad = 6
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
                            val invM = 1f / SAM_MASK_SIZE.toFloat()
                            val maskCropBox = PersonMemoryEngine.FaceBox(
                                left = (cX0 * invM).coerceIn(0f, 1f),
                                top = (cY0 * invM).coerceIn(0f, 1f),
                                right = (cX1 * invM).coerceIn(0f, 1f),
                                bottom = (cY1 * invM).coerceIn(0f, 1f)
                            )
                            val (alphaBmp, edgeBmp) = buildSmoothHighlightBitmaps(
                                source = source,
                                cropBox = maskCropBox,
                                rawAlpha = croppedAlpha,
                                rawW = cw,
                                rawH = ch,
                                featherInteriorCrop = false
                            )
                            SubjectPixelMask(
                                faceId = faceId,
                                cropBox = maskCropBox,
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

    /**
     * Raw `width × height` normalized `[0..1]` alpha matte extracted by EdgeSAM 3x for a user
     * hold point, mapped directly to [maskCropBox] (either full-frame `[0..1]` or a zoomed-in
     * high-resolution crop around the lifted object for 3×–5× finer detail!).
     */
    data class PointAlphaMaskResult(
        val alpha: FloatArray,
        val width: Int,
        val height: Int,
        val maskCropBox: PersonMemoryEngine.FaceBox = PersonMemoryEngine.FaceBox(0f, 0f, 1f, 1f)
    )

    /**
     * Two-Stage **Grounded + High-Res Zoomed EdgeSAM 3x** Lift Subject extractor:
     *  - **Stage 1 (Global Grounded Pass):** If YOLOv8n-seg detected an 80-class instance under
     *    the user's finger ([guidedBox]), prompts EdgeSAM with `[box TL, box BR, positive tap,
     *    neighbor negative points]` so holding a person's shirt/face lifts the WHOLE person while
     *    holding a cup or pet lifts only that exact object. Otherwise runs EdgeSAM point-prompt
     *    at `([tapNormX], [tapNormY])` using the cached full-photo embedding (~30 ms).
     *  - **Stage 2 (High-Res Zoomed Re-Segmentation):** Whenever the detected object spans `< 65%`
     *    of the frame width or height, crops a tight padded window around the object from the
     *    full-resolution photo and re-runs EdgeSAM 3x directly on that zoom crop with box + core
     *    positive points + outer background negative points — dedicating all `256×256` neural
     *    pixels exclusively to that single object (3×–5× sharper ears, fingers, hair & handles!).
     */
    fun extractPointSubjectAlphaMap(
        source: Bitmap,
        photoKey: String,
        tapNormX: Float,
        tapNormY: Float,
        hintBox: PersonMemoryEngine.FaceBox? = null,
        guidedBox: PersonMemoryEngine.FaceBox? = null,
        neighborBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): PointAlphaMaskResult? = synchronized(samLock) {
        if (source.width < 32 || source.height < 32) return null
        val (enc, dec) = ensureSamSessions() ?: return null
        return try {
            val emb = ensurePhotoSamEmbeddingLocked(enc, source, photoKey) ?: return null
            val nx = tapNormX.coerceIn(0f, 1f)
            val ny = tapNormY.coerceIn(0f, 1f)

            // Stage 1: Global Grounded (box+point+negatives) OR open-vocabulary point prompt
            val pass1Alpha: FloatArray = run {
                val grounded = if (guidedBox != null && guidedBox.isValidBox) {
                    decodeSamMaskLocked(
                        dec = dec,
                        emb = emb,
                        boxPrompt = guidedBox,
                        positivePoints = listOf(nx to ny),
                        negativePoints = neighborBoxes.take(3).mapNotNull { nb ->
                            val cx = nb.centerX
                            val cy = nb.centerY
                            if (hypot(cx - nx, cy - ny) >= 0.05f) cx to cy else null
                        },
                        tapNormX = nx,
                        tapNormY = ny,
                        hintBox = guidedBox
                    )
                } else {
                    null
                }
                grounded ?: decodeSamMaskLocked(
                    dec = dec,
                    emb = emb,
                    boxPrompt = null,
                    positivePoints = listOf(nx to ny),
                    negativePoints = emptyList(),
                    tapNormX = nx,
                    tapNormY = ny,
                    hintBox = hintBox
                )
            } ?: return null

            // Isolate connected component under user's finger
            val seedX = (nx * (SAM_MASK_SIZE - 1)).roundToInt().coerceIn(0, SAM_MASK_SIZE - 1)
            val seedY = (ny * (SAM_MASK_SIZE - 1)).roundToInt().coerceIn(0, SAM_MASK_SIZE - 1)
            SubjectMaskMath.keepCenterConnectedComponentInPlace(
                alpha = pass1Alpha,
                width = SAM_MASK_SIZE,
                height = SAM_MASK_SIZE,
                seedX = seedX,
                seedY = seedY,
                searchRadius = 12
            )

            // Measure tight object bounding box in Pass 1
            var minX = SAM_MASK_SIZE
            var minY = SAM_MASK_SIZE
            var maxX = -1
            var maxY = -1
            var fgCount = 0
            for (y in 0 until SAM_MASK_SIZE) {
                val row = y * SAM_MASK_SIZE
                for (x in 0 until SAM_MASK_SIZE) {
                    if (pass1Alpha[row + x] >= 0.45f) {
                        fgCount++
                        if (x < minX) minX = x
                        if (x > maxX) maxX = x
                        if (y < minY) minY = y
                        if (y > maxY) maxY = y
                    }
                }
            }
            val plane = SAM_MASK_SIZE * SAM_MASK_SIZE
            val fgFrac = fgCount.toFloat() / plane.toFloat()
            if (fgCount < 16 || fgFrac < 0.002f || fgFrac > 0.88f || maxX < minX || maxY < minY) {
                return null
            }

            val invM = 1f / SAM_MASK_SIZE.toFloat()
            val objBox = PersonMemoryEngine.FaceBox(
                left = (minX * invM).coerceIn(0f, 1f),
                top = (minY * invM).coerceIn(0f, 1f),
                right = ((maxX + 1) * invM).coerceIn(0f, 1f),
                bottom = ((maxY + 1) * invM).coerceIn(0f, 1f)
            )

            // Stage 2: High-Res Zoomed-Crop EdgeSAM Re-Segmentation when the object occupies < 65%
            // of the frame on either axis (delivers 3x–5x sharper native neural resolution!)
            if ((objBox.width < 0.65f || objBox.height < 0.65f) && objBox.width >= 0.04f && objBox.height >= 0.04f) {
                val zoomed = runZoomedHighResSamPassLocked(
                    enc = enc,
                    dec = dec,
                    source = source,
                    pass1Alpha = pass1Alpha,
                    objBox = objBox,
                    tapNormX = nx,
                    tapNormY = ny,
                    neighborBoxes = neighborBoxes
                )
                if (zoomed != null) return zoomed
            }

            PointAlphaMaskResult(
                alpha = pass1Alpha,
                width = SAM_MASK_SIZE,
                height = SAM_MASK_SIZE,
                maskCropBox = PersonMemoryEngine.FaceBox(0f, 0f, 1f, 1f)
            )
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "EdgeSAM point decode OOM", oom)
            closeEdgeSamLocked()
            null
        } catch (e: Exception) {
            Log.w(TAG, "EdgeSAM point decode error", e)
            null
        }
    }

    private fun runZoomedHighResSamPassLocked(
        enc: OrtSession,
        dec: OrtSession,
        source: Bitmap,
        pass1Alpha: FloatArray,
        objBox: PersonMemoryEngine.FaceBox,
        tapNormX: Float,
        tapNormY: Float,
        neighborBoxes: List<PersonMemoryEngine.FaceBox>
    ): PointAlphaMaskResult? {
        val imgW = source.width
        val imgH = source.height
        val padX = max(objBox.width * 0.24f, 0.06f)
        val padY = max(objBox.height * 0.24f, 0.06f)
        val cL = ((objBox.left - padX).coerceIn(0f, 1f) * imgW).toInt().coerceIn(0, imgW - 2)
        val cT = ((objBox.top - padY).coerceIn(0f, 1f) * imgH).toInt().coerceIn(0, imgH - 2)
        val cR = ((objBox.right + padX).coerceIn(0f, 1f) * imgW).toInt().coerceIn(cL + 2, imgW)
        val cB = ((objBox.bottom + padY).coerceIn(0f, 1f) * imgH).toInt().coerceIn(cT + 2, imgH)
        val cropPxW = cR - cL
        val cropPxH = cB - cT
        // Skip zoom pass if the crop already covers almost the entire photo (no meaningful resolution gain)
        if (cropPxW < 48 || cropPxH < 48 || (cropPxW >= imgW * 0.86f && cropPxH >= imgH * 0.86f)) {
            return null
        }

        val zoomBox = PersonMemoryEngine.FaceBox(
            left = cL.toFloat() / imgW.toFloat(),
            top = cT.toFloat() / imgH.toFloat(),
            right = cR.toFloat() / imgW.toFloat(),
            bottom = cB.toFloat() / imgH.toFloat()
        )
        val zW = (zoomBox.right - zoomBox.left).coerceAtLeast(1e-4f)
        val zH = (zoomBox.bottom - zoomBox.top).coerceAtLeast(1e-4f)
        fun toZoomX(x: Float): Float = ((x - zoomBox.left) / zW).coerceIn(0f, 1f)
        fun toZoomY(y: Float): Float = ((y - zoomBox.top) / zH).coerceIn(0f, 1f)

        val zoomEmb = encodeCropSamEmbeddingLocked(enc, source, Rect(cL, cT, cR, cB)) ?: return null

        val objInZoom = PersonMemoryEngine.FaceBox(
            left = toZoomX(objBox.left),
            top = toZoomY(objBox.top),
            right = toZoomX(objBox.right),
            bottom = toZoomY(objBox.bottom)
        )
        val tapZx = toZoomX(tapNormX)
        val tapZy = toZoomY(tapNormY)

        // Sample up to 2 strong interior core points from Pass 1 (upper & lower halves) + tap point
        val posPts = ArrayList<Pair<Float, Float>>(3)
        posPts.add(tapZx to tapZy)
        val coreCandidates = arrayOf(
            (objBox.left + objBox.width * 0.50f) to (objBox.top + objBox.height * 0.30f),
            (objBox.left + objBox.width * 0.50f) to (objBox.top + objBox.height * 0.70f),
            (objBox.left + objBox.width * 0.32f) to (objBox.top + objBox.height * 0.50f),
            (objBox.left + objBox.width * 0.68f) to (objBox.top + objBox.height * 0.50f)
        )
        for ((gx, gy) in coreCandidates) {
            if (posPts.size >= 3) break
            val p1 = AiCreativeMath.bilinearSample(pass1Alpha, SAM_MASK_SIZE, SAM_MASK_SIZE, gx, gy)
            if (p1 >= 0.85f) {
                val zx = toZoomX(gx)
                val zy = toZoomY(gy)
                if (posPts.all { hypot(it.first - zx, it.second - zy) >= 0.10f }) {
                    posPts.add(zx to zy)
                }
            }
        }

        // Sample clean background negative points in the zoom margin ring + any neighboring instance
        val negPts = ArrayList<Pair<Float, Float>>(5)
        for (nb in neighborBoxes) {
            if (negPts.size >= 2) break
            val cx = nb.centerX
            val cy = nb.centerY
            if (cx in zoomBox.left..zoomBox.right && cy in zoomBox.top..zoomBox.bottom) {
                val p1 = AiCreativeMath.bilinearSample(pass1Alpha, SAM_MASK_SIZE, SAM_MASK_SIZE, cx, cy)
                if (p1 < 0.15f) {
                    negPts.add(toZoomX(cx) to toZoomY(cy))
                }
            }
        }
        val ringProbes = arrayOf(
            0.05f to 0.05f,
            0.95f to 0.05f,
            0.05f to 0.95f,
            0.95f to 0.95f,
            0.50f to 0.04f,
            0.04f to 0.50f,
            0.96f to 0.50f
        )
        for ((rx, ry) in ringProbes) {
            if (negPts.size >= 4) break
            val gx = zoomBox.left + rx * zW
            val gy = zoomBox.top + ry * zH
            val p1 = AiCreativeMath.bilinearSample(pass1Alpha, SAM_MASK_SIZE, SAM_MASK_SIZE, gx, gy)
            if (p1 < 0.04f) {
                negPts.add(rx to ry)
            }
        }

        val zoomedAlpha = decodeSamMaskLocked(
            dec = dec,
            emb = zoomEmb,
            boxPrompt = objInZoom,
            positivePoints = posPts,
            negativePoints = negPts,
            tapNormX = tapZx,
            tapNormY = tapZy,
            hintBox = objInZoom
        ) ?: return null

        val zSeedX = (tapZx * (SAM_MASK_SIZE - 1)).roundToInt().coerceIn(0, SAM_MASK_SIZE - 1)
        val zSeedY = (tapZy * (SAM_MASK_SIZE - 1)).roundToInt().coerceIn(0, SAM_MASK_SIZE - 1)
        SubjectMaskMath.keepCenterConnectedComponentInPlace(
            alpha = zoomedAlpha,
            width = SAM_MASK_SIZE,
            height = SAM_MASK_SIZE,
            seedX = zSeedX,
            seedY = zSeedY,
            searchRadius = 14
        )

        // Verify zoomed mask agrees substantially with Pass 1 (IoU >= 0.42) so it can never flip to background
        var inter = 0
        var union = 0
        val step = 2
        val invM = 1f / (SAM_MASK_SIZE - 1).toFloat()
        for (y in 0 until SAM_MASK_SIZE step step) {
            val gy = zoomBox.top + (y * invM) * zH
            val row = y * SAM_MASK_SIZE
            for (x in 0 until SAM_MASK_SIZE step step) {
                val gx = zoomBox.left + (x * invM) * zW
                val aZoom = zoomedAlpha[row + x] >= 0.45f
                val aP1 = AiCreativeMath.bilinearSample(pass1Alpha, SAM_MASK_SIZE, SAM_MASK_SIZE, gx, gy) >= 0.45f
                if (aZoom && aP1) inter++
                if (aZoom || aP1) union++
            }
        }
        val iou = if (union > 0) inter.toFloat() / union.toFloat() else 0f
        if (iou < 0.42f) return null

        return PointAlphaMaskResult(
            alpha = zoomedAlpha,
            width = SAM_MASK_SIZE,
            height = SAM_MASK_SIZE,
            maskCropBox = zoomBox
        )
    }

    private fun decodeSamMaskLocked(
        dec: OrtSession,
        emb: FloatArray,
        boxPrompt: PersonMemoryEngine.FaceBox?,
        positivePoints: List<Pair<Float, Float>>,
        negativePoints: List<Pair<Float, Float>>,
        tapNormX: Float,
        tapNormY: Float,
        hintBox: PersonMemoryEngine.FaceBox?
    ): FloatArray? {
        val validBox = boxPrompt?.takeIf { it.isValidBox }
        val padNeeded = validBox == null && negativePoints.isEmpty() && positivePoints.size == 1
        val numPts = (if (validBox != null) 2 else 0) + positivePoints.size + negativePoints.size + (if (padNeeded) 1 else 0)
        if (numPts <= 0) return null

        val coordsArr = FloatArray(numPts * 2)
        val labelsArr = FloatArray(numPts)
        var p = 0
        if (validBox != null) {
            val bPadX = validBox.width * 0.025f
            val bPadY = validBox.height * 0.025f
            coordsArr[p * 2] = ((validBox.left - bPadX) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[p * 2 + 1] = ((validBox.top - bPadY) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[p++] = 2f
            coordsArr[p * 2] = ((validBox.right + bPadX) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[p * 2 + 1] = ((validBox.bottom + bPadY) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[p++] = 3f
        }
        for ((px, py) in positivePoints) {
            coordsArr[p * 2] = (px.coerceIn(0f, 1f) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[p * 2 + 1] = (py.coerceIn(0f, 1f) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[p++] = 1f
        }
        for ((nxPt, nyPt) in negativePoints) {
            coordsArr[p * 2] = (nxPt.coerceIn(0f, 1f) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            coordsArr[p * 2 + 1] = (nyPt.coerceIn(0f, 1f) * SAM_INPUT_SIZE).coerceIn(0f, SAM_INPUT_SIZE.toFloat())
            labelsArr[p++] = 0f
        }
        if (padNeeded) {
            coordsArr[p * 2] = 0f
            coordsArr[p * 2 + 1] = 0f
            labelsArr[p++] = -1f
        }

        return OnnxTensor.createTensor(env, FloatBuffer.wrap(emb), longArrayOf(1L, 256L, 64L, 64L)).use { embTensor ->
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

                        val bestIdx = if (validBox != null) {
                            SubjectMaskMath.selectBestEdgeSamMaskIndex(
                                scores = scores,
                                masksFlat = allMasks,
                                numMasks = numMasks,
                                maskSize = SAM_MASK_SIZE,
                                targetBox = validBox
                            )
                        } else {
                            SubjectMaskMath.selectBestPointSamMaskIndex(
                                scores = scores,
                                masksFlat = allMasks,
                                numMasks = numMasks,
                                maskSize = SAM_MASK_SIZE,
                                tapNormX = tapNormX,
                                tapNormY = tapNormY,
                                hintBox = hintBox
                            )
                        }
                        if (bestIdx < 0) return null

                        val bestOff = bestIdx * plane
                        val alpha = FloatArray(plane)
                        for (i in 0 until plane) {
                            val logit = allMasks[bestOff + i]
                            val prob = (1.0 / (1.0 + exp((-logit.coerceIn(-12f, 12f) * 1.25f).toDouble()))).toFloat()
                            alpha[i] = if (prob < 0.04f) 0f else if (prob > 0.97f) 1f else prob
                        }
                        alpha
                    }
                }
            }
        }
    }

    /** Encodes an arbitrary crop rect into a fresh EdgeSAM embedding without clobbering the full-photo cache. */
    private fun encodeCropSamEmbeddingLocked(
        enc: OrtSession,
        source: Bitmap,
        srcRect: Rect
    ): FloatArray? {
        val workBmp = samImageBitmap ?: Bitmap.createBitmap(SAM_INPUT_SIZE, SAM_INPUT_SIZE, Bitmap.Config.ARGB_8888)
            .also { samImageBitmap = it }
        Canvas(workBmp).drawBitmap(
            source,
            srcRect,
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
                emb
            }
        }
    }

    /**
     * Upsamples a coarse neural matte (`rawW × rawH`) to true isotropic screen-aspect display
     * resolution (`<= 416px` long side), snaps soft contours onto the high-res RGB photo pixels,
     * applies gentle Gaussian anti-aliasing to eliminate staircase pixels, and computes a smooth
     * rotation-invariant Sobel rim glow!
     */
    private fun buildSmoothHighlightBitmaps(
        source: Bitmap,
        cropBox: PersonMemoryEngine.FaceBox,
        rawAlpha: FloatArray,
        rawW: Int,
        rawH: Int,
        featherInteriorCrop: Boolean
    ): Pair<Bitmap, Bitmap> {
        val imgW = source.width
        val imgH = source.height
        val srcL = (cropBox.left * imgW).roundToInt().coerceIn(0, imgW - 2)
        val srcT = (cropBox.top * imgH).roundToInt().coerceIn(0, imgH - 2)
        val srcR = (cropBox.right * imgW).roundToInt().coerceIn(srcL + 2, imgW)
        val srcB = (cropBox.bottom * imgH).roundToInt().coerceIn(srcT + 2, imgH)
        val srcW = (srcR - srcL).coerceAtLeast(2)
        val srcH = (srcB - srcT).coerceAtLeast(2)

        // Preserve exact physical aspect ratio at crisp display resolution (~416px long side)
        val targetLong = 416f
        val aspect = srcW.toFloat() / srcH.toFloat()
        val dstW: Int
        val dstH: Int
        if (aspect >= 1f) {
            dstW = targetLong.roundToInt()
            dstH = (targetLong / aspect).roundToInt().coerceIn(48, targetLong.roundToInt())
        } else {
            dstH = targetLong.roundToInt()
            dstW = (targetLong * aspect).roundToInt().coerceIn(48, targetLong.roundToInt())
        }

        val scaleRatio = max(dstW.toFloat() / rawW.coerceAtLeast(1), dstH.toFloat() / rawH.coerceAtLeast(1))
        val preSmoothRadius = if (scaleRatio >= 2.2f) 3 else 2
        val upAlpha = SubjectMaskMath.upsampleAndSmoothAlpha(
            srcAlpha = rawAlpha,
            srcW = rawW,
            srcH = rawH,
            dstW = dstW,
            dstH = dstH,
            smoothRadius = preSmoothRadius
        )

        // Snap the smooth upsampled contour accurately onto real photo RGB edges (< 4 ms)
        val rgbCrop = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
        val refined = try {
            Canvas(rgbCrop).drawBitmap(
                source,
                Rect(srcL, srcT, srcR, srcB),
                Rect(0, 0, dstW, dstH),
                Paint(Paint.FILTER_BITMAP_FLAG)
            )
            val rgbPx = IntArray(dstW * dstH)
            rgbCrop.getPixels(rgbPx, 0, dstW, 0, 0, dstW, dstH)
            AiCreativeMath.refineAlphaBoundaryWithRgb(
                alpha = upAlpha,
                rgbPixels = rgbPx,
                width = dstW,
                height = dstH,
                radius = 2,
                sigmaColor = 26f
            )
        } finally {
            rgbCrop.recycle()
        }

        // Final gentle anti-aliasing polish so diagonal curves (ears, fur, cheeks) stay vector-smooth
        SubjectMaskMath.smoothAlphaInPlace(refined, dstW, dstH, radius = 2, passes = 1)
        if (featherInteriorCrop) {
            SubjectMaskMath.featherInteriorCropEdgesInPlace(refined, dstW, dstH, cropBox, featherFrac = 0.08f)
        }

        val edge = SubjectMaskMath.computeSoftEdgeGradient(refined, dstW, dstH)
        val alphaBmp = Bitmap.createBitmap(
            SubjectMaskMath.alphaToWhiteArgbPixels(refined),
            dstW,
            dstH,
            Bitmap.Config.ARGB_8888
        )
        val edgeBmp = Bitmap.createBitmap(
            SubjectMaskMath.alphaToWhiteArgbPixels(edge),
            dstW,
            dstH,
            Bitmap.Config.ARGB_8888
        )
        return alphaBmp to edgeBmp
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
