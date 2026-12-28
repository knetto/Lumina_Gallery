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
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Kotlin saliency mask normalization and face/torso foreground scoring helper, separated from
 * Android/ORT classes for deterministic JVM unit testing.
 */
internal object SubjectSaliencyScorer {

    const val INPUT_SIZE: Int = 320

    /**
     * Calibrated on 200 real WIDER posed groups (`min = 0.866`, `p05 = 0.987`, `median = 1.000`)
     * vs pure wide convention/street crowd halls (`rawMax = 0.065..0.23`): any raw U2-Net-P map
     * whose peak stays below `0.28f` has NO intentional foreground subject and MUST NOT be
     * min-max stretched into fake `1.0` noise peaks or discarded as `null`.
     */
    const val NO_FOREGROUND_SUBJECT_MAX_PEAK: Float = 0.28f

    enum class MaskNormalizationStatus {
        HAS_SUBJECT,
        NO_FOREGROUND_SUBJECT,
        INVALID
    }

    /**
     * Normalizes a raw `width × height` saliency probability map in-place into `[0f..1f]`.
     * - Returns [MaskNormalizationStatus.HAS_SUBJECT] when a real foreground subject exists.
     * - Fills [mask] with `0f` and returns [MaskNormalizationStatus.NO_FOREGROUND_SUBJECT] on
     *   pure wide crowd/scenery scenes (`maxVal < 0.28f` or flat map) so callers know explicitly
     *   that ZERO foreground subject is present instead of amplifying background noise 10×!
     * - Returns [MaskNormalizationStatus.INVALID] only for empty or non-finite tensors.
     */
    fun normalizeMaskWithSubjectCheck(mask: FloatArray): MaskNormalizationStatus {
        if (mask.isEmpty()) return MaskNormalizationStatus.INVALID
        var minVal = Float.POSITIVE_INFINITY
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in mask) {
            if (!v.isFinite()) continue
            if (v < minVal) minVal = v
            if (v > maxVal) maxVal = v
        }
        if (!minVal.isFinite() || !maxVal.isFinite()) return MaskNormalizationStatus.INVALID
        val span = maxVal - minVal
        if (!span.isFinite() || span < 0.05f || maxVal < NO_FOREGROUND_SUBJECT_MAX_PEAK) {
            mask.fill(0f)
            return MaskNormalizationStatus.NO_FOREGROUND_SUBJECT
        }
        val invSpan = 1f / span
        for (i in mask.indices) {
            val v = mask[i]
            mask[i] = if (v.isFinite()) ((v - minVal) * invSpan).coerceIn(0f, 1f) else 0f
        }
        return MaskNormalizationStatus.HAS_SUBJECT
    }

    /**
     * Min-max normalizes a raw `width × height` saliency probability map in-place into `[0f..1f]`.
     * Returns `false` (and zeroes [mask]) if the map has no foreground subject or is flat/invalid.
     */
    fun normalizeMaskInPlace(mask: FloatArray): Boolean =
        normalizeMaskWithSubjectCheck(mask) == MaskNormalizationStatus.HAS_SUBJECT

    /**
     * Scores how strongly a detected face (and the torso directly beneath it) belongs to the
     * photo's intentional foreground subject(s) vs background crowd/scenery (`0f..1f`).
     */
    fun scoreFaceSubjectSaliency(
        mask: FloatArray,
        maskWidth: Int,
        maskHeight: Int,
        box: PersonMemoryEngine.FaceBox
    ): Float {
        if (maskWidth <= 0 || maskHeight <= 0 || mask.size < maskWidth * maskHeight || !box.isValidBox) {
            return -1f
        }
        val faceMean = meanInRect(
            mask = mask,
            mw = maskWidth,
            mh = maskHeight,
            left = box.left,
            top = box.top,
            right = box.right,
            bottom = box.bottom
        )
        val bw = box.width
        val bh = box.height
        val torsoTop = box.bottom
        val torsoBottom = (box.bottom + bh * 2.2f).coerceAtMost(1f)
        val torsoMean = if (torsoBottom - torsoTop >= 0.02f) {
            meanInRect(
                mask = mask,
                mw = maskWidth,
                mh = maskHeight,
                left = (box.left - bw * 0.40f).coerceIn(0f, 1f),
                top = torsoTop.coerceIn(0f, 1f),
                right = (box.right + bw * 0.40f).coerceIn(0f, 1f),
                bottom = torsoBottom.coerceIn(0f, 1f)
            )
        } else {
            faceMean
        }
        // Only let torso saliency lift a face that ALREADY sits on the foreground mask (>= 0.22),
        // preventing a tiny background crowd head peeking over a foreground subject's shoulder/head
        // from falsely inheriting the foreground subject's saliency!
        val torsoContribution = if (faceMean >= 0.22f) {
            torsoMean * 0.92f
        } else {
            minOf(torsoMean * 0.45f, faceMean * 2.0f + 0.08f)
        }
        return maxOf(faceMean, torsoContribution).coerceIn(0f, 1f)
    }

    data class FaceSaliencyMetrics(
        val combined: Float,
        val faceOnly: Float,
        val localContrast: Float
    )

    /**
     * Depth-gated + mask-clipped subject saliency returning `(combined, faceOnly, localContrast)`:
     * - Rejects foreground-object `U2-Net-P` bleed (pets, vehicles, foreground backs/arms) by
     *   tightening the depth cutoff to `faceDepth + 0.08f` (ramp `0.10f`).
     * - Excludes pixels belonging to closer overlapping non-person [foregroundObjects] masks
     *   (e.g. a giant LEGO Bugatti car roof right beneath a spectator's chin!).
     * - Computes `localContrast = faceOnly - surroundingRingMean` (`[-1..1]`).
     */
    fun scoreFaceSaliencyDetailed(
        mask: FloatArray,
        maskWidth: Int,
        maskHeight: Int,
        box: PersonMemoryEngine.FaceBox,
        person: SemanticSegmentationEngine.ScenePerson?,
        depthMap: FloatArray?,
        depthWidth: Int,
        depthHeight: Int,
        foregroundObjects: List<SemanticSegmentationEngine.SceneForegroundObject> = emptyList(),
        foregroundObjectDepths: FloatArray? = null
    ): FaceSaliencyMetrics {
        if (maskWidth <= 0 || maskHeight <= 0 || mask.size < maskWidth * maskHeight || !box.isValidBox) {
            return FaceSaliencyMetrics(-1f, -1f, 0f)
        }
        val hasDepth = depthMap != null && depthWidth >= 8 && depthHeight >= 8 && depthMap.size >= depthWidth * depthHeight
        val bw = box.width
        val bh = box.height

        var faceDepth = -1f
        if (hasDepth && depthMap != null) {
            val cx0 = ((box.left + bw * 0.20f) * depthWidth).toInt().coerceIn(0, depthWidth - 1)
            val cx1 = ((box.right - bw * 0.20f) * depthWidth).toInt().coerceIn(cx0 + 1, depthWidth)
            val cy0 = ((box.top + bh * 0.20f) * depthHeight).toInt().coerceIn(0, depthHeight - 1)
            val cy1 = ((box.bottom - bh * 0.20f) * depthHeight).toInt().coerceIn(cy0 + 1, depthHeight)
            val faceSamples = FloatArray((cx1 - cx0) * (cy1 - cy0))
            var fc = 0
            for (y in cy0 until cy1) {
                val row = y * depthWidth
                for (x in cx0 until cx1) {
                    val d = depthMap[row + x]
                    if (d.isFinite()) faceSamples[fc++] = d
                }
            }
            if (fc > 0) {
                faceSamples.sort(0, fc)
                faceDepth = faceSamples[((fc - 1) * 0.45f).toInt().coerceIn(0, fc - 1)]
            }
        }

        // Pre-filter only closer overlapping non-person foreground object masks to exclude from torso/face bleed.
        val blockers = if (foregroundObjects.isNotEmpty() && faceDepth >= 0f) {
            foregroundObjects.mapIndexedNotNull { idx, obj ->
                val objM = obj.mask ?: return@mapIndexedNotNull null
                if (obj.maskW < 4 || obj.maskH < 4 || objM.size < obj.maskW * obj.maskH) return@mapIndexedNotNull null
                val od = foregroundObjectDepths?.getOrNull(idx) ?: -1f
                if (od < faceDepth + 0.08f) return@mapIndexedNotNull null
                obj
            }
        } else emptyList()

        fun isBlockedByCloserObject(nx: Float, ny: Float): Boolean {
            for (b in blockers) {
                val bb = b.box
                if (nx < bb.left || nx > bb.right || ny < bb.top || ny > bb.bottom) continue
                val mx = (((nx - bb.left) / bb.width.coerceAtLeast(1e-4f)) * b.maskW).toInt().coerceIn(0, b.maskW - 1)
                val my = (((ny - bb.top) / bb.height.coerceAtLeast(1e-4f)) * b.maskH).toInt().coerceIn(0, b.maskH - 1)
                if ((b.mask ?: continue)[my * b.maskW + mx] >= 0.45f) return true
            }
            return false
        }

        fun sampleRectMean(rl: Float, rt: Float, rr: Float, rb: Float): Float {
            val sx0 = (rl * maskWidth).toInt().coerceIn(0, maskWidth - 1)
            val sy0 = (rt * maskHeight).toInt().coerceIn(0, maskHeight - 1)
            val sx1 = (rr * maskWidth).toInt().coerceIn(sx0 + 1, maskWidth)
            val sy1 = (rb * maskHeight).toInt().coerceIn(sy0 + 1, maskHeight)
            val depthCutoff = faceDepth + 0.08f
            val invDepthRamp = 1f / 0.10f
            var sum = 0.0
            var cnt = 0
            for (sy in sy0 until sy1) {
                val ny = (sy + 0.5f) / maskHeight
                val dy = if (hasDepth) (ny * depthHeight).toInt().coerceIn(0, depthHeight - 1) else 0
                val sRow = sy * maskWidth
                val dRow = dy * depthWidth
                for (sx in sx0 until sx1) {
                    val nx = (sx + 0.5f) / maskWidth
                    if (blockers.isNotEmpty() && isBlockedByCloserObject(nx, ny)) {
                        cnt++
                        continue
                    }
                    val compat = if (hasDepth && depthMap != null && faceDepth >= 0f) {
                        val dx = (nx * depthWidth).toInt().coerceIn(0, depthWidth - 1)
                        val pxD = depthMap[dRow + dx]
                        if (pxD.isFinite()) 1f - ((pxD - depthCutoff) * invDepthRamp).coerceIn(0f, 1f) else 1f
                    } else 1f
                    sum += (mask[sRow + sx] * compat).toDouble()
                    cnt++
                }
            }
            return if (cnt > 0) (sum / cnt).toFloat() else 0f
        }

        // Strict face-only box (~1.05x expanded)
        val fPadX = bw * 0.025f
        val fPadY = bh * 0.025f
        val faceOnly = sampleRectMean(
            (box.left - fPadX).coerceIn(0f, 1f),
            (box.top - fPadY).coerceIn(0f, 1f),
            (box.right + fPadX).coerceIn(0f, 1f),
            (box.bottom + fPadY).coerceIn(0f, 1f)
        ).coerceIn(0f, 1f)

        // Surrounding ring mean (for local saliency contrast)
        val outerMean = sampleRectMean(
            (box.left - bw * 0.9f).coerceIn(0f, 1f),
            (box.top - bh * 0.9f).coerceIn(0f, 1f),
            (box.right + bw * 0.9f).coerceIn(0f, 1f),
            (box.bottom + bh * 0.9f).coerceIn(0f, 1f)
        )
        val localContrast = (faceOnly - outerMean).coerceIn(-1f, 1f)

        val isLeftBorder = box.left <= 0.055f
        val isRightBorder = box.right >= 0.945f
        val isBorderZone = isLeftBorder || isRightBorder || box.top <= 0.045f
        val verifiedMaskOwner = isBorderZone &&
            person != null &&
            person.mask != null &&
            person.maskWidth >= 4 &&
            person.maskHeight >= 4 &&
            person.maskCoverageInBox(box) >= 0.35f &&
            ((isLeftBorder && person.box.left <= 0.055f) || (isRightBorder && person.box.right >= 0.945f) || box.top <= 0.045f)
        // Phase 3: Fix self-erasing depth cutoff! On a border-clipped face with verified 1-to-1
        // YOLO mask ownership, anchor depth compatibility on the interior eroded torso plane
        // instead of the corrupted column-0 face depth patch!
        val bodyAnchorDepth = if (verifiedMaskOwner && hasDepth && depthMap != null && person != null) {
            DepthSubjectScorer.scoreFaceDepthWithMask(depthMap, depthWidth, depthHeight, box, person)
                .takeIf { it in 0f..1f } ?: faceDepth
        } else faceDepth

        val torsoMean = if (person != null && person.mask != null && person.maskWidth >= 4 && person.maskHeight >= 4) {
            val pMask = person.mask
            val pmW = person.maskWidth
            val pmH = person.maskHeight
            val pBox = person.box
            val depthCutoff = bodyAnchorDepth + 0.08f
            val invDepthRamp = 1f / 0.10f
            var sum = 0.0
            var wSum = 0.0
            var interiorSum = 0.0
            var interiorWSum = 0.0
            val torsoMaxY = (box.bottom + bh * 2.6f).coerceAtMost(1f)
            for (my in 0 until pmH) {
                val ny = pBox.top + ((my + 0.5f) / pmH) * pBox.height
                if (ny < box.bottom || ny > torsoMaxY) continue
                val sy = (ny * maskHeight).toInt().coerceIn(0, maskHeight - 1)
                val dy = if (hasDepth) (ny * depthHeight).toInt().coerceIn(0, depthHeight - 1) else 0
                val sRow = sy * maskWidth
                val dRow = dy * depthWidth
                val mRow = my * pmW
                for (mx in 0 until pmW) {
                    val prob = pMask[mRow + mx]
                    if (prob < 0.45f) continue
                    val nx = pBox.left + ((mx + 0.5f) / pmW) * pBox.width
                    if (blockers.isNotEmpty() && isBlockedByCloserObject(nx, ny)) continue
                    val sx = (nx * maskWidth).toInt().coerceIn(0, maskWidth - 1)
                    val compat = if (hasDepth && depthMap != null && bodyAnchorDepth >= 0f) {
                        val dx = (nx * depthWidth).toInt().coerceIn(0, depthWidth - 1)
                        val pxD = depthMap[dRow + dx]
                        if (pxD.isFinite()) 1f - ((pxD - depthCutoff) * invDepthRamp).coerceIn(0f, 1f) else 1f
                    } else 1f
                    val sv = mask[sRow + sx].toDouble() * prob.toDouble() * compat.toDouble()
                    sum += sv
                    wSum += prob.toDouble()
                    if (verifiedMaskOwner && mx in 1 until (pmW - 1) && my in 1 until (pmH - 1)) {
                        val awayFromClipped = (!isLeftBorder || nx >= 0.055f) && (!isRightBorder || nx <= 0.945f)
                        if (awayFromClipped && prob >= 0.50f &&
                            pMask[mRow + mx - 1] >= 0.40f && pMask[mRow + mx + 1] >= 0.40f &&
                            pMask[mRow - pmW + mx] >= 0.40f && pMask[mRow + pmW + mx] >= 0.40f
                        ) {
                            interiorSum += sv
                            interiorWSum += prob.toDouble()
                        }
                    }
                }
            }
            if (verifiedMaskOwner && interiorWSum >= 3.0) {
                (interiorSum / interiorWSum).toFloat()
            } else if (wSum >= 3.0) {
                (sum / wSum).toFloat()
            } else faceOnly
        } else {
            val torsoTop = box.bottom
            val torsoBottom = (box.bottom + bh * 2.2f).coerceAtMost(1f)
            if (torsoBottom - torsoTop >= 0.02f) {
                sampleRectMean(
                    (box.left - bw * 0.40f).coerceIn(0f, 1f),
                    torsoTop.coerceIn(0f, 1f),
                    (box.right + bw * 0.40f).coerceIn(0f, 1f),
                    torsoBottom.coerceIn(0f, 1f)
                )
            } else faceOnly
        }

        val torsoContribution = if (faceOnly >= 0.22f || verifiedMaskOwner) {
            torsoMean * 0.92f
        } else {
            kotlin.math.min(torsoMean * 0.45f, faceOnly * 2.0f + 0.08f)
        }
        val combined = kotlin.math.max(faceOnly, torsoContribution).coerceIn(0f, 1f)
        return FaceSaliencyMetrics(combined = combined, faceOnly = faceOnly, localContrast = localContrast)
    }

    /**
     * Depth-gated subject saliency: rejects foreground-object `U2-Net-P` bleed (pets, birds,
     * foreground people's backs/arms) by zeroing saliency pixels whose relative 3D depth sits
     * physically closer (`> faceDepth + 0.08f`) than the face's own plane (`0.45` quantile in
     * central 60% of the face box). Zero impact when no [depthMap] is supplied.
     */
    fun scoreFaceSubjectSaliencyWithDepth(
        mask: FloatArray,
        maskWidth: Int,
        maskHeight: Int,
        box: PersonMemoryEngine.FaceBox,
        person: SemanticSegmentationEngine.ScenePerson?,
        depthMap: FloatArray?,
        depthWidth: Int,
        depthHeight: Int,
        foregroundObjects: List<SemanticSegmentationEngine.SceneForegroundObject> = emptyList(),
        foregroundObjectDepths: FloatArray? = null
    ): Float = scoreFaceSaliencyDetailed(
        mask = mask,
        maskWidth = maskWidth,
        maskHeight = maskHeight,
        box = box,
        person = person,
        depthMap = depthMap,
        depthWidth = depthWidth,
        depthHeight = depthHeight,
        foregroundObjects = foregroundObjects,
        foregroundObjectDepths = foregroundObjectDepths
    ).combined

    /**
     * Mask-verified face + torso saliency: when YOLO11-seg supplies an instance pixel mask for the
     * face's matched person, samples torso saliency strictly inside the person's own pixel mask
     * rather than a fixed rectangle below the chin, eliminating shoulder-bleed from foreground peers!
     */
    fun scoreFaceSubjectSaliencyWithMask(
        mask: FloatArray,
        maskWidth: Int,
        maskHeight: Int,
        box: PersonMemoryEngine.FaceBox,
        person: SemanticSegmentationEngine.ScenePerson?
    ): Float {
        if (person == null || person.mask == null || person.maskWidth < 4 || person.maskHeight < 4) {
            return scoreFaceSubjectSaliency(mask, maskWidth, maskHeight, box)
        }
        if (maskWidth <= 0 || maskHeight <= 0 || mask.size < maskWidth * maskHeight || !box.isValidBox) {
            return -1f
        }
        val faceMean = meanInRect(mask, maskWidth, maskHeight, box.left, box.top, box.right, box.bottom)
        val pMask = person.mask
        val pmW = person.maskWidth
        val pmH = person.maskHeight
        val pBox = person.box
        var sum = 0.0
        var wSum = 0.0
        for (my in 0 until pmH) {
            val ny = pBox.top + ((my + 0.5f) / pmH) * pBox.height
            if (ny < box.bottom || ny > (box.bottom + box.height * 2.6f).coerceAtMost(1f)) continue
            val sy = (ny * maskHeight).toInt().coerceIn(0, maskHeight - 1)
            val sRow = sy * maskWidth
            val mRow = my * pmW
            for (mx in 0 until pmW) {
                val prob = pMask[mRow + mx]
                if (prob < 0.45f) continue
                val nx = pBox.left + ((mx + 0.5f) / pmW) * pBox.width
                val sx = (nx * maskWidth).toInt().coerceIn(0, maskWidth - 1)
                sum += mask[sRow + sx].toDouble() * prob.toDouble()
                wSum += prob.toDouble()
            }
        }
        val torsoMean = if (wSum >= 3.0) (sum / wSum).toFloat() else faceMean
        val torsoContribution = if (faceMean >= 0.22f) {
            torsoMean * 0.92f
        } else {
            minOf(torsoMean * 0.45f, faceMean * 2.0f + 0.08f)
        }
        return maxOf(faceMean, torsoContribution).coerceIn(0f, 1f)
    }

    /** Fraction of pixels in a normalized `[0..1]` saliency mask that belong to the salient foreground (`>= 0.50`). */
    fun foregroundCoverageFraction(mask: FloatArray): Float {
        if (mask.isEmpty()) return 0f
        var count = 0
        for (v in mask) {
            if (v >= 0.50f) count++
        }
        return count.toFloat() / mask.size.toFloat()
    }

    private fun meanInRect(
        mask: FloatArray,
        mw: Int,
        mh: Int,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float
    ): Float {
        val x0 = (left * mw).toInt().coerceIn(0, mw - 1)
        val y0 = (top * mh).toInt().coerceIn(0, mh - 1)
        val x1 = (right * mw).toInt().coerceIn(x0 + 1, mw)
        val y1 = (bottom * mh).toInt().coerceIn(y0 + 1, mh)
        var sum = 0.0
        var count = 0
        for (y in y0 until y1) {
            val rowOff = y * mw
            for (x in x0 until x1) {
                sum += mask[rowOff + x].toDouble()
                count++
            }
        }
        return if (count > 0) (sum / count).toFloat() else 0f
    }
}

/**
 * 100% offline AI Foreground Subject Saliency detector powered by U2-Net-P (`u2netp.onnx`, 4.7 MB)
 * on ONNX Runtime CPU:
 *  - Runs ONLY on multi-face or small-face crowd photos (0 ms overhead on solo portraits, selfies,
 *    pets, landscapes, and documents!).
 *  - Separates intentional foreground photo subjects (`~0.85–1.00`, e.g., a couple posing in a
 *    crowded convention hall or friends in a group photo) from background crowd passersby (`~0.00`),
 *    so background strangers never spawn random People clusters while known friends in the
 *    background can still be linked cleanly via high-confidence ArcFace matching!
 */
internal class SubjectSaliencyEngine(private val context: Context) {

    data class SaliencyMap(
        val values: FloatArray,
        val width: Int,
        val height: Int,
        val foregroundCoverage: Float = SubjectSaliencyScorer.foregroundCoverageFraction(values),
        val hasNoForegroundSubject: Boolean = false
    ) {
        fun meanInNormBox(box: PersonMemoryEngine.FaceBox): Float {
            if (hasNoForegroundSubject || !box.isValidBox || width <= 0 || height <= 0) return 0f
            val x0 = (box.left * width).toInt().coerceIn(0, width - 1)
            val y0 = (box.top * height).toInt().coerceIn(0, height - 1)
            val x1 = (box.right * width).toInt().coerceIn(x0 + 1, width)
            val y1 = (box.bottom * height).toInt().coerceIn(y0 + 1, height)
            var sum = 0.0
            var cnt = 0
            for (y in y0 until y1) {
                val off = y * width
                for (x in x0 until x1) {
                    sum += values[off + x]
                    cnt++
                }
            }
            return if (cnt > 0) (sum / cnt).toFloat() else 0f
        }

        private val binGrid80: Pair<BooleanArray, Int>? by lazy {
            if (hasNoForegroundSubject || width < 8 || height < 8) return@lazy null
            val g = 80
            val bin = BooleanArray(g * g)
            var peakIdx = -1
            var peakVal = 0.34f
            for (gy in 0 until g) {
                val sy0 = gy * height / g
                val sy1 = ((gy + 1) * height / g).coerceAtLeast(sy0 + 1).coerceAtMost(height)
                for (gx in 0 until g) {
                    val sx0 = gx * width / g
                    val sx1 = ((gx + 1) * width / g).coerceAtLeast(sx0 + 1).coerceAtMost(width)
                    var sum = 0f
                    var cnt = 0
                    for (y in sy0 until sy1) {
                        val off = y * width
                        for (x in sx0 until sx1) {
                            sum += values[off + x]
                            cnt++
                        }
                    }
                    val mean = if (cnt > 0) sum / cnt else 0f
                    if (mean >= 0.35f) {
                        val idx = gy * g + gx
                        bin[idx] = true
                        if (mean > peakVal) {
                            peakVal = mean
                            peakIdx = idx
                        }
                    }
                }
            }
            if (peakIdx < 0) return@lazy null
            bin to peakIdx
        }

        private fun floodFillMask80(bin: BooleanArray, seedIndices: IntArray): BooleanArray {
            val g = 80
            val out = BooleanArray(g * g)
            val q = IntArray(g * g)
            var head = 0
            var tail = 0
            for (s in seedIndices) {
                if (s in bin.indices && bin[s] && !out[s]) {
                    out[s] = true
                    q[tail++] = s
                }
            }
            while (head < tail) {
                val cur = q[head++]
                val cx = cur % g
                val cy = cur / g
                if (cx > 0) { val n = cur - 1; if (bin[n] && !out[n]) { out[n] = true; q[tail++] = n } }
                if (cx + 1 < g) { val n = cur + 1; if (bin[n] && !out[n]) { out[n] = true; q[tail++] = n } }
                if (cy > 0) { val n = cur - g; if (bin[n] && !out[n]) { out[n] = true; q[tail++] = n } }
                if (cy + 1 < g) { val n = cur + g; if (bin[n] && !out[n]) { out[n] = true; q[tail++] = n } }
            }
            return out
        }

        private val anchorMask80: BooleanArray? by lazy {
            val (bin, peakIdx) = binGrid80 ?: return@lazy null
            floodFillMask80(bin, intArrayOf(peakIdx))
        }

        fun buildFaceAnchorMask80(anchorFaceBox: PersonMemoryEngine.FaceBox?): BooleanArray? {
            if (anchorFaceBox == null || !anchorFaceBox.isValidBox) return anchorMask80
            val (bin, _) = binGrid80 ?: return null
            val g = 80
            val bodyBottom = (anchorFaceBox.bottom + anchorFaceBox.height * 1.4f).coerceAtMost(1f)
            val x0 = (anchorFaceBox.left * g).toInt().coerceIn(0, g - 1)
            val y0 = (anchorFaceBox.top * g).toInt().coerceIn(0, g - 1)
            val x1 = (anchorFaceBox.right * g).toInt().coerceIn(x0 + 1, g)
            val y1 = (bodyBottom * g).toInt().coerceIn(y0 + 1, g)
            val seeds = ArrayList<Int>(32)
            for (y in y0 until y1) {
                val off = y * g
                for (x in x0 until x1) if (bin[off + x]) seeds.add(off + x)
            }
            return if (seeds.isNotEmpty()) floodFillMask80(bin, seeds.toIntArray()) else anchorMask80
        }

        fun isConnectedToMask(box: PersonMemoryEngine.FaceBox, mask: BooleanArray?, includeUpperTorso: Boolean = true): Boolean {
            if (mask == null || !box.isValidBox) return false
            val g = 80
            val bottom = if (includeUpperTorso) (box.bottom + box.height * 1.4f).coerceAtMost(1f) else box.bottom
            val x0 = (box.left * g).toInt().coerceIn(0, g - 1)
            val y0 = (box.top * g).toInt().coerceIn(0, g - 1)
            val x1 = (box.right * g).toInt().coerceIn(x0 + 1, g)
            val y1 = (bottom * g).toInt().coerceIn(y0 + 1, g)
            for (y in y0 until y1) {
                val off = y * g
                for (x in x0 until x1) if (mask[off + x]) return true
            }
            return false
        }

        fun isConnectedToAnchor(box: PersonMemoryEngine.FaceBox): Boolean =
            isConnectedToMask(box, anchorMask80, includeUpperTorso = true)

        fun scoreFace(box: PersonMemoryEngine.FaceBox): Float =
            if (hasNoForegroundSubject) 0f
            else SubjectSaliencyScorer.scoreFaceSubjectSaliency(values, width, height, box)

        fun scoreFaceWithPerson(
            box: PersonMemoryEngine.FaceBox,
            person: SemanticSegmentationEngine.ScenePerson?
        ): Float =
            if (hasNoForegroundSubject) 0f
            else SubjectSaliencyScorer.scoreFaceSubjectSaliencyWithMask(values, width, height, box, person)

        fun scoreFaceWithPersonAndDepth(
            box: PersonMemoryEngine.FaceBox,
            person: SemanticSegmentationEngine.ScenePerson?,
            depthMap: DepthSubjectEngine.DepthMap?,
            foregroundObjects: List<SemanticSegmentationEngine.SceneForegroundObject> = emptyList(),
            foregroundObjectDepths: FloatArray? = null
        ): Float =
            if (hasNoForegroundSubject) 0f
            else SubjectSaliencyScorer.scoreFaceSubjectSaliencyWithDepth(
                mask = values,
                maskWidth = width,
                maskHeight = height,
                box = box,
                person = person,
                depthMap = depthMap?.values,
                depthWidth = depthMap?.width ?: 0,
                depthHeight = depthMap?.height ?: 0,
                foregroundObjects = foregroundObjects,
                foregroundObjectDepths = foregroundObjectDepths
            )

        fun scoreFaceDetailedWithPersonAndDepth(
            box: PersonMemoryEngine.FaceBox,
            person: SemanticSegmentationEngine.ScenePerson?,
            depthMap: DepthSubjectEngine.DepthMap?,
            foregroundObjects: List<SemanticSegmentationEngine.SceneForegroundObject> = emptyList(),
            foregroundObjectDepths: FloatArray? = null
        ): SubjectSaliencyScorer.FaceSaliencyMetrics =
            if (hasNoForegroundSubject) SubjectSaliencyScorer.FaceSaliencyMetrics(0f, 0f, 0f)
            else SubjectSaliencyScorer.scoreFaceSaliencyDetailed(
                mask = values,
                maskWidth = width,
                maskHeight = height,
                box = box,
                person = person,
                depthMap = depthMap?.values,
                depthWidth = depthMap?.width ?: 0,
                depthHeight = depthMap?.height ?: 0,
                foregroundObjects = foregroundObjects,
                foregroundObjectDepths = foregroundObjectDepths
            )

        companion object {
            /**
             * Box-averages a high-resolution `[0..1]` BRIA RMBG-1.4 alpha matte (`768×768` or
             * `1024×1024`) down to a compact `targetSize × targetSize` `SaliencyMap` (`< 2 ms` CPU).
             */
            fun fromHighResMatte(
                alpha: FloatArray,
                width: Int,
                height: Int,
                targetSize: Int = 256
            ): SaliencyMap {
                val tw = targetSize.coerceIn(16, width.coerceAtLeast(16))
                val th = targetSize.coerceIn(16, height.coerceAtLeast(16))
                val out = FloatArray(tw * th)
                if (width <= 0 || height <= 0 || alpha.size < width * height) {
                    return SaliencyMap(out, tw, th, 0f, hasNoForegroundSubject = true)
                }
                for (ty in 0 until th) {
                    val sy0 = (ty * height) / th
                    val sy1 = (((ty + 1) * height) / th).coerceAtLeast(sy0 + 1).coerceAtMost(height)
                    val outRow = ty * tw
                    for (tx in 0 until tw) {
                        val sx0 = (tx * width) / tw
                        val sx1 = (((tx + 1) * width) / tw).coerceAtLeast(sx0 + 1).coerceAtMost(width)
                        var sum = 0.0
                        var cnt = 0
                        for (sy in sy0 until sy1) {
                            val sRow = sy * width
                            for (sx in sx0 until sx1) {
                                val v = alpha[sRow + sx]
                                if (v.isFinite()) {
                                    sum += v.coerceIn(0f, 1f).toDouble()
                                    cnt++
                                }
                            }
                        }
                        out[outRow + tx] = if (cnt > 0) (sum / cnt.toDouble()).toFloat() else 0f
                    }
                }
                val cov = SubjectSaliencyScorer.foregroundCoverageFraction(out)
                return SaliencyMap(out, tw, th, cov, hasNoForegroundSubject = cov < 0.004f)
            }
        }
    }

    private val env get() = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "input.1"
    private var unavailable = false

    val isAvailable: Boolean
        get() = !unavailable && (session != null || hasAsset(MODEL_ASSET_NAME))

    val isUsingWebGpu: Boolean
        get() = OnnxRuntimeSupport.isWebGpuActiveFor(MODEL_ASSET_NAME)

    private fun hasAsset(name: String): Boolean = runCatching {
        context.assets.open(name).use { true }
    }.getOrDefault(false)

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private class InputBuffers {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val pixels = IntArray(SIZE * SIZE)
        val channelArr = FloatArray(SIZE * SIZE * 3)
        val channels = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect = Rect(0, 0, SIZE, SIZE)
    }

    private var inputBuffers: InputBuffers? = null
    private var cachedBitmapRef: java.lang.ref.WeakReference<Bitmap>? = null
    private var cachedGenId: Int = -1
    private var cachedW: Int = -1
    private var cachedH: Int = -1
    private var cachedMap: SaliencyMap? = null

    private fun materializeModelFile(): File? = runCatching {
        val target = File(modelsDir, MODEL_ASSET_NAME)
        val expectedSize = runCatching {
            context.assets.openFd(MODEL_ASSET_NAME).use { it.length }
        }.getOrDefault(-1L)
        if (target.isFile && target.length() > 1_000_000L && (expectedSize <= 0L || target.length() == expectedSize)) {
            return@runCatching target
        }
        val tmp = File(modelsDir, "$MODEL_ASSET_NAME.tmp")
        context.assets.open(MODEL_ASSET_NAME).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        target.takeIf { it.isFile && it.length() > 1_000_000L }
    }.getOrNull()

    private fun ensureSession(): OrtSession? {
        session?.let { return it }
        if (unavailable) return null
        return try {
            val file = materializeModelFile() ?: run {
                unavailable = true
                return null
            }
            val probeBuf = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
            val plane = SIZE * SIZE
            val probeArr = FloatArray(plane * 3)
            for (y in 0 until SIZE) {
                val dy = (y - SIZE * 0.5f) / (SIZE * 0.30f)
                val rowOff = y * SIZE
                for (x in 0 until SIZE) {
                    val dx = (x - SIZE * 0.5f) / (SIZE * 0.25f)
                    val fg = dx * dx + dy * dy <= 1f
                    val idx = rowOff + x
                    probeArr[idx] = if (fg) 1.4f else -1.5f
                    probeArr[idx + plane] = if (fg) 0.9f else -1.3f
                    probeArr[idx + 2 * plane] = if (fg) 0.3f else -1.1f
                }
            }
            probeBuf.put(probeArr)
            probeBuf.rewind()
            val probeShape = longArrayOf(1L, 3L, SIZE.toLong(), SIZE.toLong())
            fun extractU2NetProbe(sess: OrtSession): FloatArray? {
                val inName = sess.inputNames.firstOrNull() ?: "input.1"
                probeBuf.rewind()
                return OnnxTensor.createTensor(env, probeBuf, probeShape).use { t ->
                    sess.run(mapOf(inName to t)).use { res ->
                        val outTensor = res.firstOrNull()?.value as? OnnxTensor ?: return@use null
                        val fb = outTensor.floatBuffer
                        val n = fb.remaining()
                        if (n < 1024) return@use null
                        FloatArray(n).also { fb.get(it) }
                    }
                }
            }
            // Prefer verified Qualcomm QNN HTP NPU (Snapdragon arm64) -> WebGPU Vulkan -> CPU MLAS,
            // offloading all 119 FP32 Convs off CPU so U2-Net-P overlaps DepthAnything V2 cleanly!
            val created = OnnxRuntimeSupport.createSessionWithFallback(
                env = env,
                modelPath = file.absolutePath,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                enableXnnpack = false,
                enableNnapi = false,
                isQuantizedInt8 = false,
                hasStaticShape = true,
                minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                enableWebGpu = true,
                context = context,
                modelKey = MODEL_ASSET_NAME,
                gpuVerifier = { gpuSess ->
                    OnnxRuntimeSupport.verifySessionParityAgainstCpu(
                        env = env,
                        modelPath = file.absolutePath,
                        gpuSession = gpuSess,
                        extractVector = ::extractU2NetProbe,
                        minCosine = 0.995f,
                        maxNormRelDiff = 0.03f
                    )
                },
                enableQnnHtp = true,
                qnnVerifier = { qnnSess ->
                    OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
                        env = env,
                        modelPath = file.absolutePath,
                        accelSession = qnnSess,
                        extractVector = ::extractU2NetProbe,
                        minCosine = 0.995f,
                        maxNormRelDiff = 0.03f
                    )
                }
            )
            inputName = created.inputNames.firstOrNull() ?: "input.1"
            session = created
            created
        } catch (oom: OutOfMemoryError) {
            Log.w("SubjectSaliency", "U2NetP OOM — falling back to geometric salience", oom)
            null
        } catch (e: Exception) {
            Log.w("SubjectSaliency", "U2NetP unavailable, falling back to geometric salience", e)
            unavailable = true
            null
        }
    }

    @Synchronized
    fun computeSaliencyMap(source: Bitmap): SaliencyMap? =
        computeSaliencyMapInternal(source, srcRect = null)

    /**
     * Runs U2-Net-P directly on a normalized `[0..1]` crop region of [source] with ZERO intermediate
     * bitmap allocation — ideal for parallel fluffy-fur / ear-tip enrichment on zoomed pet cutouts
     * and highlight masks (~30 ms).
     */
    @Synchronized
    fun computeSaliencyMapInCrop(
        source: Bitmap,
        cropBox: PersonMemoryEngine.FaceBox
    ): SaliencyMap? {
        if (!cropBox.isValidBox || source.width < 16 || source.height < 16) return null
        val cL = (cropBox.left * source.width).toInt().coerceIn(0, source.width - 2)
        val cT = (cropBox.top * source.height).toInt().coerceIn(0, source.height - 2)
        val cR = (cropBox.right * source.width).toInt().coerceIn(cL + 2, source.width)
        val cB = (cropBox.bottom * source.height).toInt().coerceIn(cT + 2, source.height)
        return computeSaliencyMapInternal(source, srcRect = Rect(cL, cT, cR, cB))
    }

    private fun computeSaliencyMapInternal(source: Bitmap, srcRect: Rect?): SaliencyMap? {
        if (srcRect == null) {
            val prev = cachedMap
            if (prev != null &&
                cachedBitmapRef?.get() === source &&
                cachedGenId == source.generationId &&
                cachedW == source.width &&
                cachedH == source.height
            ) {
                return prev
            }
        }
        val detector = ensureSession() ?: return null
        return try {
            val work = inputBuffers ?: InputBuffers().also { inputBuffers = it }
            work.canvas.drawBitmap(source, srcRect, work.dstRect, work.paint)
            work.bitmap.getPixels(work.pixels, 0, SIZE, 0, 0, SIZE, SIZE)

            val plane = SIZE * SIZE
            val plane2 = plane * 2
            val inv255 = 1f / 255f
            val pixels = work.pixels
            val arr = work.channelArr
            for (i in pixels.indices) {
                val rgb = pixels[i]
                val r = ((rgb ushr 16) and 0xFF) * inv255
                val g = ((rgb ushr 8) and 0xFF) * inv255
                val b = (rgb and 0xFF) * inv255
                arr[i] = (r - MEAN_R) * INV_STD_R
                arr[i + plane] = (g - MEAN_G) * INV_STD_G
                arr[i + plane2] = (b - MEAN_B) * INV_STD_B
            }
            work.channels.clear()
            work.channels.put(arr)
            work.channels.rewind()

            OnnxTensor.createTensor(env, work.channels, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { tensor ->
                detector.run(mapOf(inputName to tensor)).use { result ->
                    val firstTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                    val shape = firstTensor.info.shape
                    val outH = if (shape.size >= 4) shape[2].toInt().coerceAtLeast(1) else SIZE
                    val outW = if (shape.size >= 4) shape[3].toInt().coerceAtLeast(1) else SIZE
                    val fb = firstTensor.floatBuffer
                    val expected = outW * outH
                    if (fb.remaining() < expected) return null
                    val arr = FloatArray(expected)
                    fb.get(arr)
                    val outMap = when (SubjectSaliencyScorer.normalizeMaskWithSubjectCheck(arr)) {
                        SubjectSaliencyScorer.MaskNormalizationStatus.INVALID -> null
                        SubjectSaliencyScorer.MaskNormalizationStatus.NO_FOREGROUND_SUBJECT -> SaliencyMap(
                            values = arr,
                            width = outW,
                            height = outH,
                            foregroundCoverage = 0f,
                            hasNoForegroundSubject = true
                        )
                        SubjectSaliencyScorer.MaskNormalizationStatus.HAS_SUBJECT -> SaliencyMap(
                            values = arr,
                            width = outW,
                            height = outH
                        )
                    }
                    if (srcRect == null && outMap != null) {
                        cachedBitmapRef = java.lang.ref.WeakReference(source)
                        cachedGenId = source.generationId
                        cachedW = source.width
                        cachedH = source.height
                        cachedMap = outMap
                    }
                    outMap
                }
            }
        } catch (e: Exception) {
            Log.w("SubjectSaliency", "Subject saliency inference error", e)
            null
        }
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        unavailable = false
        inputBuffers?.bitmap?.recycle()
        inputBuffers = null
        cachedBitmapRef = null
        cachedGenId = -1
        cachedW = -1
        cachedH = -1
        cachedMap = null
    }

    companion object {
        const val MODEL_ASSET_NAME = "subject_saliency_u2netp.onnx"
        private const val SIZE = SubjectSaliencyScorer.INPUT_SIZE
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f
    }
}
