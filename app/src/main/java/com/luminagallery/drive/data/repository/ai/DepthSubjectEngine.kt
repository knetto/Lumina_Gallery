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
 * Pure-Kotlin 3D relative depth normalization and foreground-vs-background face scoring helper
 * for Depth Anything V2 Small INT8, separated from Android/ORT classes for JVM unit testing.
 *
 * Depth Anything V2 outputs relative inverse depth (larger values = physically closer to camera).
 */
internal object DepthSubjectScorer {

    /** 18 × 14 ViT-S/14 input grid: crisp 3D scene separation at low on-device CPU latency. */
    const val INPUT_SIZE: Int = 252

    /**
     * Robustly normalizes a raw inverse-depth map into `[0f..1f]` in-place using its 2nd and 98th
     * percentiles (preventing single outlier pixels from compressing foreground/background depth).
     * Returns `false` if the map is empty, non-finite, or completely flat.
     */
    fun normalizeDepthMapInPlace(depth: FloatArray): Boolean {
        if (depth.isEmpty()) return false
        // Sample up to ~2048 evenly-spaced pixels for O(1) percentile estimation
        val step = (depth.size / 2048).coerceAtLeast(1)
        val sample = FloatArray((depth.size + step - 1) / step)
        var n = 0
        var i = 0
        while (i < depth.size && n < sample.size) {
            val v = depth[i]
            if (v.isFinite()) sample[n++] = v
            i += step
        }
        if (n < 8) return false
        sample.sort(0, n)
        val p2 = sample[((n - 1) * 0.02f).toInt().coerceIn(0, n - 1)]
        val p98 = sample[((n - 1) * 0.98f).toInt().coerceIn(0, n - 1)]
        val span = p98 - p2
        if (!span.isFinite() || span < 1e-4f) {
            depth.fill(0f)
            return false
        }
        val invSpan = 1f / span
        for (idx in depth.indices) {
            val v = depth[idx]
            depth[idx] = if (v.isFinite()) ((v - p2) * invSpan).coerceIn(0f, 1f) else 0f
        }
        return true
    }

    /**
     * Face-only 0.65-quantile 3D depth (strictly inside [box] without torso lift), matching
     * SRS5 training's `face_only_depth` feature (`extract_role_features.py`).
     */
    fun scoreFaceOnlyDepth(
        depthMap: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        box: PersonMemoryEngine.FaceBox
    ): Float {
        if (mapWidth <= 0 || mapHeight <= 0 || depthMap.size < mapWidth * mapHeight || !box.isValidBox) {
            return -1f
        }
        return quantileInRect(
            map = depthMap,
            mw = mapWidth,
            mh = mapHeight,
            left = box.left,
            top = box.top,
            right = box.right,
            bottom = box.bottom,
            quantile = 0.65f
        ).coerceIn(0f, 1f)
    }

    /**
     * Scores how physically close a face (and its attached torso) is to the camera in `[0f..1f]`
     * (`1.0` = nearest foreground plane, `0.0` = distant background).
     *
     * Crucially caps torso lift to `faceDepth + 0.12f` so a distant background head peeking above
     * a close foreground person's shoulder NEVER inherits the foreground person's close 3D depth!
     */
    fun scoreFaceDepth(
        depthMap: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        box: PersonMemoryEngine.FaceBox
    ): Float {
        if (mapWidth <= 0 || mapHeight <= 0 || depthMap.size < mapWidth * mapHeight || !box.isValidBox) {
            return -1f
        }
        val faceDepth = quantileInRect(
            map = depthMap,
            mw = mapWidth,
            mh = mapHeight,
            left = box.left,
            top = box.top,
            right = box.right,
            bottom = box.bottom,
            quantile = 0.65f
        )
        val bw = box.width
        val bh = box.height
        val torsoTop = box.bottom
        val torsoBottom = (box.bottom + bh * 1.8f).coerceAtMost(1f)
        val torsoDepth = if (torsoBottom - torsoTop >= 0.02f) {
            quantileInRect(
                map = depthMap,
                mw = mapWidth,
                mh = mapHeight,
                left = (box.left - bw * 0.25f).coerceIn(0f, 1f),
                top = torsoTop.coerceIn(0f, 1f),
                right = (box.right + bw * 0.25f).coerceIn(0f, 1f),
                bottom = torsoBottom.coerceIn(0f, 1f),
                quantile = 0.65f
            )
        } else {
            faceDepth
        }
        return maxOf(faceDepth, minOf(torsoDepth, faceDepth + 0.12f)).coerceIn(0f, 1f)
    }

    /**
     * Mask-verified 3D depth score for a face + its own YOLO11-seg person mask: samples the torso
     * strictly inside `person.mask >= 0.45f` so a background head behind a foreground shoulder
     * never inherits the foreground person's close depth.
     */
    fun scoreFaceDepthWithMask(
        depthMap: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        box: PersonMemoryEngine.FaceBox,
        person: SemanticSegmentationEngine.ScenePerson?
    ): Float {
        if (person == null || person.mask == null || person.maskWidth < 4 || person.maskHeight < 4) {
            return scoreFaceDepth(depthMap, mapWidth, mapHeight, box)
        }
        if (mapWidth <= 0 || mapHeight <= 0 || depthMap.size < mapWidth * mapHeight || !box.isValidBox) {
            return -1f
        }
        val faceDepth = quantileInRect(
            map = depthMap,
            mw = mapWidth,
            mh = mapHeight,
            left = box.left,
            top = box.top,
            right = box.right,
            bottom = box.bottom,
            quantile = 0.65f
        )
        val pMask = person.mask
        val pmW = person.maskWidth
        val pmH = person.maskHeight
        val pBox = person.box
        val isLeftBorder = box.left <= 0.055f
        val isRightBorder = box.right >= 0.945f
        val isBorderZone = isLeftBorder || isRightBorder || box.top <= 0.045f
        val samples = FloatArray(pmW * pmH)
        var count = 0
        val interiorSamples = if (isBorderZone) FloatArray(pmW * pmH) else null
        var interiorCount = 0
        val torsoMaxY = if (isBorderZone) {
            (box.bottom + box.height * 2.4f).coerceAtMost(pBox.bottom.coerceAtMost(1f))
        } else {
            (box.bottom + box.height * 2.2f).coerceAtMost(1f)
        }
        for (my in 0 until pmH) {
            val ny = pBox.top + ((my + 0.5f) / pmH) * pBox.height
            if (ny < box.bottom || ny > torsoMaxY) continue
            val dy = (ny * mapHeight).toInt().coerceIn(0, mapHeight - 1)
            val dRow = dy * mapWidth
            val mRow = my * pmW
            for (mx in 0 until pmW) {
                if (pMask[mRow + mx] < 0.45f) continue
                val nx = pBox.left + ((mx + 0.5f) / pmW) * pBox.width
                val dx = (nx * mapWidth).toInt().coerceIn(0, mapWidth - 1)
                val v = depthMap[dRow + dx]
                if (!v.isFinite()) continue
                samples[count++] = v
                // Phase 3: interior-eroded torso sample strictly away from the clipped edge
                // (bypassing ViT-S/14 column-0 border blending!) when mask ownership is verified.
                if (interiorSamples != null && mx in 1 until (pmW - 1) && my in 1 until (pmH - 1)) {
                    val awayFromClipped = (!isLeftBorder || nx >= 0.055f) && (!isRightBorder || nx <= 0.945f)
                    if (awayFromClipped && pMask[mRow + mx] >= 0.50f &&
                        pMask[mRow + mx - 1] >= 0.40f && pMask[mRow + mx + 1] >= 0.40f &&
                        pMask[mRow - pmW + mx] >= 0.40f && pMask[mRow + pmW + mx] >= 0.40f
                    ) {
                        interiorSamples[interiorCount++] = v
                    }
                }
            }
        }
        val torsoDepth = if (count >= 4) {
            samples.sort(0, count)
            samples[((count - 1) * 0.65f).toInt().coerceIn(0, count - 1)]
        } else {
            faceDepth
        }
        val verifiedMaskOwner = isBorderZone && person.maskCoverageInBox(box) >= 0.35f &&
            ((isLeftBorder && pBox.left <= 0.055f) || (isRightBorder && pBox.right >= 0.945f) || box.top <= 0.045f)
        if (verifiedMaskOwner && interiorSamples != null && interiorCount >= 4) {
            interiorSamples.sort(0, interiorCount)
            val bodyDepth = interiorSamples[((interiorCount - 1) * 0.55f).toInt().coerceIn(0, interiorCount - 1)]
            return maxOf(faceDepth, bodyDepth).coerceIn(0f, 1f)
        }
        return maxOf(faceDepth, minOf(torsoDepth, faceDepth + 0.12f)).coerceIn(0f, 1f)
    }

    /**
     * Person-relative 3D depth plane analysis across all detected faces in a photo.
     *
     * Eliminates global `[p2..p98]` depth compression caused by a close foreground table, railing,
     * wine glass, or sky: when all group members sit on a tight depth plane (`span <= 0.18f`),
     * `relativeDepths` stays high (`~0.85..1.0`) and `planeGap` stays small even if raw absolute
     * depth was compressed down to `0.10..0.24`! When a photo genuinely splits into foreground
     * subjects vs distant background passersby, 1D Otsu variance maximization locates the exact
     * depth split plane and reports `planeGap = meanFg - meanBg`.
     */
    data class PersonRelativeDepthAnalysis(
        val relativeDepths: FloatArray,
        val inForegroundPlane: BooleanArray,
        val planeGap: Float,
        val splitThreshold: Float,
        val depthSpan: Float
    )

    fun analyzePersonRelativeDepthPlanes(faceDepths: FloatArray): PersonRelativeDepthAnalysis {
        val n = faceDepths.size
        val rel = FloatArray(n) { -1f }
        val inFg = BooleanArray(n) { true }
        if (n == 0) return PersonRelativeDepthAnalysis(rel, inFg, 0f, 0f, 0f)
        var minD = Float.POSITIVE_INFINITY
        var maxD = Float.NEGATIVE_INFINITY
        var validCount = 0
        for (d in faceDepths) {
            if (d in 0f..1f) {
                if (d < minD) minD = d
                if (d > maxD) maxD = d
                validCount++
            }
        }
        if (validCount == 0) return PersonRelativeDepthAnalysis(rel, inFg, 0f, 0f, 0f)
        val span = (maxD - minD).coerceAtLeast(0f)
        if (validCount == 1 || span < 0.08f) {
            for (i in 0 until n) if (faceDepths[i] in 0f..1f) rel[i] = 1f
            return PersonRelativeDepthAnalysis(rel, inFg, 0f, minD, span)
        }
        // Normalize face depths across people (`[0..1]` when span is large; compressed smoothly when
        // everyone shares the same tight plane so a 0.14 span isn't stretched into fake background!)
        val effectiveSpan = maxOf(span, 0.24f)
        for (i in 0 until n) {
            val d = faceDepths[i]
            if (d in 0f..1f) {
                rel[i] = (1f - ((maxD - d) / effectiveSpan)).coerceIn(0f, 1f)
            }
        }
        // 1D Otsu split across sorted valid face depths to find the sharpest foreground/background plane gap
        val sorted = FloatArray(validCount)
        var k = 0
        for (d in faceDepths) if (d in 0f..1f) sorted[k++] = d
        sorted.sort()
        var totalSum = 0.0
        for (d in sorted) totalSum += d.toDouble()
        var bestBetweenVar = -1.0
        var bestSplitIdx = -1
        var prefixSum = 0.0
        for (i in 0 until validCount - 1) {
            prefixSum += sorted[i].toDouble()
            if (sorted[i + 1] - sorted[i] < 1e-4f) continue
            val wBg = (i + 1).toDouble() / validCount.toDouble()
            val wFg = 1.0 - wBg
            val meanBg = prefixSum / (i + 1).toDouble()
            val meanFg = (totalSum - prefixSum) / (validCount - i - 1).toDouble()
            val diff = meanFg - meanBg
            val betweenVar = wBg * wFg * diff * diff
            if (betweenVar > bestBetweenVar) {
                bestBetweenVar = betweenVar
                bestSplitIdx = i
            }
        }
        if (bestSplitIdx < 0) {
            return PersonRelativeDepthAnalysis(rel, inFg, 0f, minD, span)
        }
        var bgSum = 0.0
        for (i in 0..bestSplitIdx) bgSum += sorted[i].toDouble()
        val meanBg = (bgSum / (bestSplitIdx + 1).toDouble()).toFloat()
        val meanFg = ((totalSum - bgSum) / (validCount - bestSplitIdx - 1).toDouble()).toFloat()
        val gap = (meanFg - meanBg).coerceAtLeast(0f)
        val splitTh = 0.5f * (sorted[bestSplitIdx] + sorted[bestSplitIdx + 1])
        // For 2-person selfies, two foreground faces at arm's length routinely differ by 0.20..0.28;
        // require a genuine foreground/background separation (`gap >= 0.32f && minD <= 0.42f`) so
        // the slightly farther selfie friend isn't falsely dropped from the foreground plane!
        val bimodal = if (validCount == 2) {
            gap >= 0.32f && minD <= 0.42f
        } else {
            gap >= 0.18f && (sorted[bestSplitIdx + 1] - sorted[bestSplitIdx]) >= 0.05f
        }
        if (bimodal) {
            for (i in 0 until n) {
                val d = faceDepths[i]
                if (d in 0f..1f && d < splitTh) {
                    inFg[i] = false
                }
            }
        }
        return PersonRelativeDepthAnalysis(
            relativeDepths = rel,
            inForegroundPlane = inFg,
            planeGap = if (bimodal) gap else 0f,
            splitThreshold = splitTh,
            depthSpan = span
        )
    }

    /**
     * Pure-Kotlin optical focus plane estimator: correlates a downsampled grayscale tile Laplacian
     * sharpness grid with Depth Anything V2 inverse depth to locate `zFocus` (`0..1`) and a
     * sharpness-depth consistency `confidence` (`0..1`).
     */
    /**
     * Computes native optical bokeh sharpness ratio for a single face `[0..4]` comparing mean
     * Laplacian energy inside `faceBox` vs its surrounding `1.8×` background ring (excluding pixels
     * at similar 3D depth `|d - faceD| < 0.12` when `depthMap != null`).
     *
     * - Ratio `> 1.35f` proves a crisp in-focus subject against real optical bokeh.
     * - Ratio `< 0.65f` proves a soft out-of-focus background face behind sharper foreground planes.
     */
    fun computeFaceLocalBokehRatio(
        lumaGrid: FloatArray,
        gridW: Int,
        gridH: Int,
        faceBox: PersonMemoryEngine.FaceBox,
        depthValues: FloatArray? = null,
        depthWidth: Int = 0,
        depthHeight: Int = 0
    ): Float {
        if (gridW < 8 || gridH < 8 || lumaGrid.size < gridW * gridH || !faceBox.isValidBox) return 1f
        val hasDepth = depthValues != null && depthWidth >= 4 && depthHeight >= 4 && depthValues.size >= depthWidth * depthHeight
        val faceD = if (hasDepth && depthValues != null) {
            quantileInRect(depthValues, depthWidth, depthHeight, faceBox.left, faceBox.top, faceBox.right, faceBox.bottom, 0.65f)
        } else -1f

        val ix0 = (faceBox.left * gridW).toInt().coerceIn(1, gridW - 2)
        val iy0 = (faceBox.top * gridH).toInt().coerceIn(1, gridH - 2)
        val ix1 = (faceBox.right * gridW).toInt().coerceIn(ix0, gridW - 2)
        val iy1 = (faceBox.bottom * gridH).toInt().coerceIn(iy0, gridH - 2)

        val padW = (faceBox.width * 0.45f * gridW).toInt().coerceAtLeast(3)
        val padH = (faceBox.height * 0.45f * gridH).toInt().coerceAtLeast(3)
        val ox0 = (ix0 - padW).coerceIn(1, gridW - 2)
        val oy0 = (iy0 - padH).coerceIn(1, gridH - 2)
        val ox1 = (ix1 + padW).coerceIn(ox0, gridW - 2)
        val oy1 = (iy1 + padH).coerceIn(oy0, gridH - 2)

        var innerSum = 0.0
        var innerN = 0
        var ringSum = 0.0
        var ringN = 0
        for (y in oy0..oy1) {
            val row = y * gridW
            val dy = if (hasDepth) (y * depthHeight / gridH).coerceIn(0, depthHeight - 1) else 0
            val dRow = dy * depthWidth
            for (x in ox0..ox1) {
                val c = lumaGrid[row + x]
                val lap = kotlin.math.abs(
                    4f * c - lumaGrid[row + x - 1] - lumaGrid[row + x + 1] -
                        lumaGrid[row - gridW + x] - lumaGrid[row + gridW + x]
                )
                if (x in ix0..ix1 && y in iy0..iy1) {
                    innerSum += lap.toDouble()
                    innerN++
                } else {
                    if (hasDepth && depthValues != null && faceD in 0f..1f) {
                        val dx = (x * depthWidth / gridW).coerceIn(0, depthWidth - 1)
                        val d = depthValues[dRow + dx]
                        if (d.isFinite() && kotlin.math.abs(d - faceD) < 0.12f) continue
                    }
                    ringSum += lap.toDouble()
                    ringN++
                }
            }
        }
        if (innerN < 4 || ringN < 8) return 1f
        val innerMean = innerSum / innerN.toDouble()
        val ringMean = ringSum / ringN.toDouble()
        if (ringMean < 0.5) return if (innerMean >= 2.0) 2.5f else 1f
        return (innerMean / ringMean).toFloat().coerceIn(0.2f, 4.0f)
    }

    data class OpticalFocusPlane(
        val zFocus: Float,
        val confidence: Float
    )

    fun estimateOpticalFocusPlane(
        depthMap: FloatArray,
        depthWidth: Int,
        depthHeight: Int,
        lumaGrid: FloatArray,
        gridW: Int,
        gridH: Int
    ): OpticalFocusPlane {
        if (depthWidth < 4 || depthHeight < 4 || depthMap.size < depthWidth * depthHeight ||
            gridW < 6 || gridH < 6 || lumaGrid.size < gridW * gridH
        ) {
            return OpticalFocusPlane(zFocus = -1f, confidence = 0f)
        }
        val tileW = (gridW / 8).coerceAtLeast(2)
        val tileH = (gridH / 8).coerceAtLeast(2)
        val tilesX = gridW / tileW
        val tilesY = gridH / tileH
        val maxTiles = tilesX * tilesY
        if (maxTiles < 4) return OpticalFocusPlane(zFocus = -1f, confidence = 0f)

        val tileSharp = FloatArray(maxTiles)
        val tileDepth = FloatArray(maxTiles)
        var count = 0
        for (ty in 0 until tilesY) {
            val yStart = (ty * tileH).coerceAtLeast(1)
            val yEnd = ((ty + 1) * tileH).coerceAtMost(gridH - 1)
            if (yEnd <= yStart) continue
            for (tx in 0 until tilesX) {
                val xStart = (tx * tileW).coerceAtLeast(1)
                val xEnd = ((tx + 1) * tileW).coerceAtMost(gridW - 1)
                if (xEnd <= xStart) continue
                var lapSum = 0.0
                var dSum = 0.0
                var n = 0
                for (y in yStart until yEnd) {
                    val row = y * gridW
                    val dy = (y * depthHeight / gridH).coerceIn(0, depthHeight - 1)
                    val dRow = dy * depthWidth
                    for (x in xStart until xEnd) {
                        val c = lumaGrid[row + x]
                        val lap = kotlin.math.abs(
                            4f * c - lumaGrid[row + x - 1] - lumaGrid[row + x + 1] -
                                lumaGrid[row - gridW + x] - lumaGrid[row + gridW + x]
                        )
                        val dx = (x * depthWidth / gridW).coerceIn(0, depthWidth - 1)
                        val d = depthMap[dRow + dx]
                        if (d.isFinite()) {
                            lapSum += lap.toDouble()
                            dSum += d.toDouble()
                            n++
                        }
                    }
                }
                if (n >= 2) {
                    tileSharp[count] = (lapSum / n).toFloat()
                    tileDepth[count] = (dSum / n).toFloat()
                    count++
                }
            }
        }
        if (count < 4) return OpticalFocusPlane(zFocus = -1f, confidence = 0f)

        // Sort tile indices by sharpness descending and keep top ~25% sharpest high-texture tiles
        val order = Array(count) { it }
        order.sortByDescending { tileSharp[it] }
        val topK = (count / 4).coerceIn(2, 12)
        var wSum = 0.0
        var wdSum = 0.0
        var maxSharp = tileSharp[order[0]]
        if (maxSharp < 2.0f) return OpticalFocusPlane(zFocus = -1f, confidence = 0f)
        val topDepths = FloatArray(topK)
        for (i in 0 until topK) {
            val idx = order[i]
            val wt = tileSharp[idx].coerceAtLeast(0f).toDouble()
            val d = tileDepth[idx]
            topDepths[i] = d
            wSum += wt
            wdSum += wt * d.toDouble()
        }
        if (wSum <= 1e-6) return OpticalFocusPlane(zFocus = -1f, confidence = 0f)
        val zFocus = (wdSum / wSum).toFloat().coerceIn(0f, 1f)

        // Tight depth variance among top-sharpest tiles + higher sharpness than far-off tiles = high confidence
        var varSum = 0.0
        for (i in 0 until topK) {
            val diff = (topDepths[i] - zFocus).toDouble()
            varSum += diff * diff
        }
        val stdTop = kotlin.math.sqrt(varSum / topK.toDouble()).toFloat()
        val concentration = (1f - (stdTop / 0.28f)).coerceIn(0f, 1f)

        var offPlaneSharpSum = 0.0
        var offPlaneCount = 0
        for (i in 0 until count) {
            if (kotlin.math.abs(tileDepth[i] - zFocus) >= 0.22f) {
                offPlaneSharpSum += tileSharp[i].toDouble()
                offPlaneCount++
            }
        }
        val sharpRatioConf = if (offPlaneCount >= 3) {
            val topMean = (wSum / topK.toDouble()).toFloat()
            val offMean = (offPlaneSharpSum / offPlaneCount.toDouble()).toFloat()
            val drop = (topMean - offMean) / topMean.coerceAtLeast(1f)
            ((drop - 0.15f) / 0.55f).coerceIn(0f, 1f)
        } else {
            concentration * 0.4f
        }
        val confidence = (0.55f * concentration + 0.45f * sharpRatioConf).coerceIn(0f, 1f)
        return OpticalFocusPlane(zFocus = zFocus, confidence = confidence)
    }

    /** Estimates the median depth inside a YOLO person's pixel mask (or upper torso fallback). */
    fun estimatePersonMaskDepth(
        depthMap: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        person: SemanticSegmentationEngine.ScenePerson
    ): Float {
        if (mapWidth <= 0 || mapHeight <= 0 || depthMap.size < mapWidth * mapHeight || !person.box.isValidBox) {
            return -1f
        }
        val pMask = person.mask
        val pmW = person.maskWidth
        val pmH = person.maskHeight
        if (pMask != null && pmW >= 4 && pmH >= 4 && pMask.size >= pmW * pmH) {
            val samples = FloatArray(pmW * pmH)
            var count = 0
            val b = person.box
            for (my in 0 until pmH) {
                val ny = b.top + ((my + 0.5f) / pmH) * b.height
                val dy = (ny * mapHeight).toInt().coerceIn(0, mapHeight - 1)
                val dRow = dy * mapWidth
                val mRow = my * pmW
                for (mx in 0 until pmW) {
                    if (pMask[mRow + mx] < 0.45f) continue
                    val nx = b.left + ((mx + 0.5f) / pmW) * b.width
                    val dx = (nx * mapWidth).toInt().coerceIn(0, mapWidth - 1)
                    val v = depthMap[dRow + dx]
                    if (v.isFinite()) samples[count++] = v
                }
            }
            if (count >= 4) {
                samples.sort(0, count)
                return samples[((count - 1) * 0.60f).toInt().coerceIn(0, count - 1)].coerceIn(0f, 1f)
            }
        }
        return quantileInRect(
            map = depthMap,
            mw = mapWidth,
            mh = mapHeight,
            left = person.box.left,
            top = person.box.top,
            right = person.box.right,
            bottom = (person.box.top + person.box.height * 0.65f).coerceAtMost(person.box.bottom),
            quantile = 0.60f
        )
    }

    /**
     * Estimates the 3D depth of the main non-face foreground subject (e.g., foreground pets, birds,
     * hands, or held objects) by taking the 65th percentile of depth pixels where the AI saliency
     * mask exceeds `0.55f`. Returns `-1f` if fewer than 12 salient foreground samples exist or inputs
     * are unavailable.
     */
    fun estimateSalientForegroundDepth(
        depthMap: FloatArray,
        depthW: Int,
        depthH: Int,
        saliencyMask: FloatArray,
        saliencyW: Int,
        saliencyH: Int
    ): Float {
        if (depthW <= 0 || depthH <= 0 || depthMap.size < depthW * depthH ||
            saliencyW <= 0 || saliencyH <= 0 || saliencyMask.size < saliencyW * saliencyH
        ) {
            return -1f
        }
        val grid = 48
        val samples = FloatArray(grid * grid)
        var count = 0
        for (gy in 0 until grid) {
            val v = (gy + 0.5f) / grid
            val sy = (v * (saliencyH - 1)).toInt().coerceIn(0, saliencyH - 1)
            val dy = (v * (depthH - 1)).toInt().coerceIn(0, depthH - 1)
            val salRow = sy * saliencyW
            val depthRow = dy * depthW
            for (gx in 0 until grid) {
                val u = (gx + 0.5f) / grid
                val sx = (u * (saliencyW - 1)).toInt().coerceIn(0, saliencyW - 1)
                if (saliencyMask[salRow + sx] >= 0.55f) {
                    val dx = (u * (depthW - 1)).toInt().coerceIn(0, depthW - 1)
                    val d = depthMap[depthRow + dx]
                    if (d.isFinite()) {
                        samples[count++] = d
                    }
                }
            }
        }
        if (count < 12) return -1f
        samples.sort(0, count)
        val idx = ((count - 1) * 0.65f).toInt().coerceIn(0, count - 1)
        return samples[idx].coerceIn(0f, 1f)
    }

    /**
     * 3D flat-plane surface metrics for a candidate face box vs its surrounding ring:
     * printed storefront window ads, wall posters, and flat displays lie flush or slightly recessed
     * inside their surrounding surface (`depthJump <= 0.008`, `innerStdDev <= 0.012`), whereas real
     * living 3D human heads stand out in depth relief (`depthJump >> 0.02`, `innerStdDev >> 0.02`).
     */
    data class DepthFlatnessMetrics(
        val innerMedian: Float,
        val ringMedian: Float,
        val depthJump: Float,
        val innerStdDev: Float,
        val planeResidualRms: Float = 1f,
        val planeR2: Float = 0f,
        val centerConvexity: Float = 1f,
        val protrusionAboveWallPlane: Float = depthJump,
        val minBoxDimPx: Int = 24,
        val minRelDim: Float = 0.25f
    ) {
        // Depth Anything V2 ViT-S/14 runs on a 252×252 grid (14px patches = 5.56% of width): faces
        // smaller than ~5.2% or 10px span < 1 ViT patch where bilinear upsampling flattens real 3D noses!
        private val hasEnoughDepthResolution: Boolean
            get() = minRelDim >= 0.052f && minBoxDimPx >= 10

        val isLikelyFlatPrintedPlane: Boolean
            get() = hasEnoughDepthResolution && innerMedian >= 0.20f && (
                (depthJump <= 0.008f && innerStdDev <= 0.012f) ||
                    // Slanted flat poster/billboard/TV screen: linear depth ramp absorbed by OLS plane!
                    (planeResidualRms <= 0.0085f && planeR2 >= 0.84f && protrusionAboveWallPlane <= 0.010f) ||
                    // Handheld phone/tablet/printed photo held forward of a wall: flat interior + zero nose-dome!
                    // Uses `minBoxDimPx >= 18 && minRelDim >= 0.070f` (0.072*252=18.1px on QNN 252x252!)
                    // so QNN matches CPU while tiny 10x10px distant real heads are never misflagged!
                    (((minBoxDimPx >= 18 && minRelDim >= 0.070f) || minRelDim >= 0.25f) &&
                        planeResidualRms <= 0.0065f && centerConvexity <= 0.0030f && innerStdDev <= 0.024f)
                )

        /**
         * Angled/curved flat wall or glass storefront display surface: perspective slant across a
         * window/billboard creates a small linear depth ramp (`innerStdDev <= 0.040`), while the
         * printed face itself sits flush or recessed behind its extrapolated surrounding wall plane,
         * unlike a real 3D human head which protrudes forward (`depthJump >> 0.02`, `centerConvexity > 0.006`).
         */
        val isFlushOrRecessedInWall: Boolean
            get() = hasEnoughDepthResolution && innerMedian >= 0.15f && (
                (depthJump <= 0.006f && innerStdDev <= 0.040f) ||
                    (protrusionAboveWallPlane <= 0.007f && planeResidualRms <= 0.014f && centerConvexity <= 0.0045f)
                )
    }

    /**
     * Exact 3×3 symmetric normal-equation OLS plane solver for `z_hat(u, v) = a*u + b*v + c`.
     * Returns `Triple(a, b, c)` or `null` if points are collinear/degenerate.
     */
    private fun fitDepthPlane3x3(
        us: FloatArray,
        vs: FloatArray,
        zs: FloatArray,
        count: Int
    ): Triple<Double, Double, Double>? {
        if (count < 4) return null
        var sUU = 0.0; var sUV = 0.0; var sU = 0.0
        var sVV = 0.0; var sV = 0.0
        var sUZ = 0.0; var sVZ = 0.0; var sZ = 0.0
        for (i in 0 until count) {
            val u = us[i].toDouble()
            val v = vs[i].toDouble()
            val z = zs[i].toDouble()
            sUU += u * u; sUV += u * v; sU += u
            sVV += v * v; sV += v
            sUZ += u * z; sVZ += v * z; sZ += z
        }
        val n = count.toDouble()
        val c00 = sVV * n - sV * sV
        val c01 = sV * sU - sUV * n
        val c02 = sUV * sV - sVV * sU
        val c11 = sUU * n - sU * sU
        val c12 = sU * sUV - sUU * sV
        val c22 = sUU * sVV - sUV * sUV
        val det = sUU * c00 + sUV * c01 + sU * c02
        if (kotlin.math.abs(det) < 1e-10) return null
        val inv = 1.0 / det
        val a = (c00 * sUZ + c01 * sVZ + c02 * sZ) * inv
        val b = (c01 * sUZ + c11 * sVZ + c12 * sZ) * inv
        val c = (c02 * sUZ + c12 * sVZ + c22 * sZ) * inv
        return Triple(a, b, c)
    }

    fun measureFaceFlatness(
        depthMap: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        box: PersonMemoryEngine.FaceBox
    ): DepthFlatnessMetrics? {
        if (mapWidth <= 0 || mapHeight <= 0 || depthMap.size < mapWidth * mapHeight || !box.isValidBox) {
            return null
        }
        val x0 = (box.left * mapWidth).toInt().coerceIn(0, mapWidth - 1)
        val y0 = (box.top * mapHeight).toInt().coerceIn(0, mapHeight - 1)
        val x1 = (box.right * mapWidth).toInt().coerceIn(x0 + 1, mapWidth)
        val y1 = (box.bottom * mapHeight).toInt().coerceIn(y0 + 1, mapHeight)
        val bw = (x1 - x0).coerceAtLeast(1)
        val bh = (y1 - y0).coerceAtLeast(1)
        val cx = (x0 + x1) * 0.5f
        val cy = (y0 + y1) * 0.5f
        val invHalfW = 2f / bw.toFloat()
        val invHalfH = 2f / bh.toFloat()

        val innerList = FloatArray(bw * bh)
        val innerUs = FloatArray(bw * bh)
        val innerVs = FloatArray(bw * bh)
        var innerCount = 0
        var innerSum = 0.0
        for (y in y0 until y1) {
            val rowOff = y * mapWidth
            val nv = (y + 0.5f - cy) * invHalfH
            for (x in x0 until x1) {
                val v = depthMap[rowOff + x]
                if (v.isFinite()) {
                    innerList[innerCount] = v
                    innerUs[innerCount] = (x + 0.5f - cx) * invHalfW
                    innerVs[innerCount] = nv
                    innerCount++
                    innerSum += v.toDouble()
                }
            }
        }
        if (innerCount < 4) return null
        val innerMean = innerSum / innerCount
        var varSum = 0.0
        for (i in 0 until innerCount) {
            val d = innerList[i] - innerMean
            varSum += d * d
        }
        val innerVar = varSum / innerCount
        val innerStd = kotlin.math.sqrt(innerVar).toFloat()

        // 3D OLS plane fit + detrended convex nose-dome relief across face interior
        var planeRms = innerStd
        var planeR2 = 0f
        var centerConvexity = 0.02f
        val facePlane = fitDepthPlane3x3(innerUs, innerVs, innerList, innerCount)
        if (facePlane != null) {
            val (pa, pb, pc) = facePlane
            var resSqSum = 0.0
            val coreRes = FloatArray(innerCount)
            val rimRes = FloatArray(innerCount)
            var coreN = 0
            var rimN = 0
            for (i in 0 until innerCount) {
                val u = innerUs[i]
                val v = innerVs[i]
                val r = (innerList[i] - (pa * u + pb * v + pc)).toFloat()
                resSqSum += r.toDouble() * r.toDouble()
                if (kotlin.math.abs(u) <= 0.45f && kotlin.math.abs(v) <= 0.45f) {
                    coreRes[coreN++] = r
                } else {
                    rimRes[rimN++] = r
                }
            }
            val resVar = resSqSum / innerCount
            planeRms = kotlin.math.sqrt(resVar).toFloat()
            planeR2 = if (innerVar > 1e-8) (1.0 - resVar / innerVar).toFloat().coerceIn(0f, 1f) else 1f
            if (coreN >= 2 && rimN >= 4) {
                coreRes.sort(0, coreN)
                rimRes.sort(0, rimN)
                centerConvexity = coreRes[coreN / 2] - rimRes[rimN / 2]
            }
        }

        val sortedInner = innerList.copyOf(innerCount).also { it.sort() }
        val innerMed = sortedInner[innerCount / 2]

        val rx0 = (x0 - bw).coerceAtLeast(0)
        val ry0 = (y0 - bh).coerceAtLeast(0)
        val rx1 = (x1 + bw).coerceAtMost(mapWidth)
        val ry1 = (y1 + bh).coerceAtMost(mapHeight)
        val ringArea = ((rx1 - rx0) * (ry1 - ry0) - bw * bh).coerceAtLeast(0)
        if (ringArea < 4) return null
        val stride = if (ringArea > 320) (ringArea / 320).coerceAtLeast(1) else 1
        val maxRing = (ringArea + stride - 1) / stride
        val ringVals = FloatArray(maxRing)
        val ringValsNoTorso = FloatArray(maxRing)
        val ringUsNoTorso = FloatArray(maxRing)
        val ringVsNoTorso = FloatArray(maxRing)
        var ringCount = 0
        var ringNoTorsoCount = 0
        var lin = 0
        for (y in ry0 until ry1) {
            val rowOff = y * mapWidth
            val isBelowFace = y >= y1
            val nv = (y + 0.5f - cy) * invHalfH
            for (x in rx0 until rx1) {
                if (x in x0 until x1 && y in y0 until y1) continue
                if (lin % stride == 0 && ringCount < ringVals.size) {
                    val v = depthMap[rowOff + x]
                    if (v.isFinite()) {
                        ringVals[ringCount++] = v
                        if (!(isBelowFace && x in x0 until x1) && ringNoTorsoCount < ringValsNoTorso.size) {
                            ringValsNoTorso[ringNoTorsoCount] = v
                            ringUsNoTorso[ringNoTorsoCount] = (x + 0.5f - cx) * invHalfW
                            ringVsNoTorso[ringNoTorsoCount] = nv
                            ringNoTorsoCount++
                        }
                    }
                }
                lin++
            }
        }
        val useNoTorso = ringNoTorsoCount >= 4
        val activeCount = if (useNoTorso) ringNoTorsoCount else ringCount
        if (activeCount < 4) return null
        val activeArr = (if (useNoTorso) ringValsNoTorso else ringVals).copyOf(activeCount).also { it.sort() }
        val ringMed = activeArr[activeCount / 2]
        val rawJump = innerMed - ringMed

        // Fit surrounding wall plane to cancel perspective tilt on slanted storefronts/bus ads!
        var wallProtrusion = rawJump
        if (useNoTorso) {
            val wallPlane = fitDepthPlane3x3(ringUsNoTorso, ringVsNoTorso, ringValsNoTorso, ringNoTorsoCount)
            if (wallPlane != null) {
                val (wa, wb, wc) = wallPlane
                val diffs = FloatArray(innerCount) { i ->
                    (innerList[i] - (wa * innerUs[i] + wb * innerVs[i] + wc)).toFloat()
                }
                diffs.sort()
                wallProtrusion = diffs[innerCount / 2]
            }
        }

        return DepthFlatnessMetrics(
            innerMedian = innerMed,
            ringMedian = ringMed,
            depthJump = rawJump,
            innerStdDev = innerStd,
            planeResidualRms = planeRms,
            planeR2 = planeR2,
            centerConvexity = centerConvexity,
            protrusionAboveWallPlane = wallProtrusion,
            minBoxDimPx = minOf(bw, bh),
            minRelDim = minOf(box.width, box.height)
        )
    }

    /**
     * Unified perspective-invariant pet surface flatness check with 3D relief override:
     * Returns `(isPetDepthFlat, isConfirmedPrintSurface)`.
     *
     * When a living cat/dog sits IN FRONT of a TV, monitor, or laptop (`isYoloPrintSurface == true`),
     * Depth Anything V2's 3D OLS plane relief (`protrusionAboveWallPlane >= 0.045f && !isPetDepthFlat`)
     * overrides the 2D box overlap so the living pet is never falsely discarded as a screen image!
     */
    fun evaluatePetSurfaceFlatness(
        metrics: DepthFlatnessMetrics?,
        isYoloPrintSurface: Boolean
    ): Pair<Boolean, Boolean> {
        if (metrics == null) {
            return false to isYoloPrintSurface
        }
        val hasRes = metrics.minRelDim >= 0.06f && metrics.minBoxDimPx >= 8
        val isPetDepthFlat = hasRes && metrics.innerMedian >= 0.18f && (
            (metrics.depthJump <= 0.010f && metrics.innerStdDev <= 0.014f) ||
                (metrics.planeResidualRms <= 0.010f && metrics.planeR2 >= 0.85f && metrics.protrusionAboveWallPlane <= 0.012f)
            )
        val hasStrong3DReliefOverride = hasRes && !isPetDepthFlat &&
            metrics.protrusionAboveWallPlane >= 0.045f &&
            metrics.innerStdDev >= 0.020f
        val isConfirmedPrintSurface = if (isYoloPrintSurface && hasStrong3DReliefOverride) {
            false
        } else {
            isYoloPrintSurface || isPetDepthFlat
        }
        return isPetDepthFlat to isConfirmedPrintSurface
    }

    private fun quantileInRect(
        map: FloatArray,
        mw: Int,
        mh: Int,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        quantile: Float
    ): Float {
        val x0 = (left * mw).toInt().coerceIn(0, mw - 1)
        val y0 = (top * mh).toInt().coerceIn(0, mh - 1)
        val x1 = (right * mw).toInt().coerceIn(x0 + 1, mw)
        val y1 = (bottom * mh).toInt().coerceIn(y0 + 1, mh)
        val area = (x1 - x0) * (y1 - y0)
        if (area <= 0) return 0f
        val stride = if (area > 256) (area / 256).coerceAtLeast(1) else 1
        val vals = FloatArray((area + stride - 1) / stride)
        var count = 0
        var linear = 0
        for (y in y0 until y1) {
            val rowOff = y * mw
            for (x in x0 until x1) {
                if (linear % stride == 0 && count < vals.size) {
                    vals[count++] = map[rowOff + x]
                }
                linear++
            }
        }
        if (count == 0) return 0f
        vals.sort(0, count)
        val idx = ((count - 1) * quantile).toInt().coerceIn(0, count - 1)
        return vals[idx]
    }

    /**
     * Optical focal-plane curve fit (`Sharpness` as a function of `Depth`) — brand-agnostic,
     * works identically on Apple/Xiaomi/Pixel/Samsung/DSLR/WhatsApp photos even with stripped EXIF.
     */
    data class FocalPlaneCurve(
        val peakFocalDepth: Float,
        val peakSharpness: Float,
        val minBinSharpness: Float,
        val dofSharpnessRatio: Float,
        val hasOpticalDof: Boolean
    )

    fun analyzeFocalPlaneCurve(
        depthValues: FloatArray,
        depthWidth: Int,
        depthHeight: Int,
        gridSharpness: FloatArray,
        gridCols: Int = 6,
        gridRows: Int = 6
    ): FocalPlaneCurve {
        val totalCells = gridCols * gridRows
        if (depthWidth <= 0 || depthHeight <= 0 || depthValues.size < depthWidth * depthHeight ||
            gridCols <= 0 || gridRows <= 0 || gridSharpness.size < totalCells
        ) {
            return FocalPlaneCurve(0.5f, 0f, 0f, 1f, false)
        }
        val cellDepths = FloatArray(totalCells)
        val cellSharp = FloatArray(totalCells)
        var validCells = 0
        for (ry in 0 until gridRows) {
            val top = ry.toFloat() / gridRows
            val bot = (ry + 1).toFloat() / gridRows
            for (rx in 0 until gridCols) {
                val sharp = gridSharpness[ry * gridCols + rx]
                if (!sharp.isFinite() || sharp <= 0f) continue
                val left = rx.toFloat() / gridCols
                val right = (rx + 1).toFloat() / gridCols
                val medDepth = quantileInRect(depthValues, depthWidth, depthHeight, left, top, right, bot, 0.50f)
                if (!medDepth.isFinite() || medDepth !in 0f..1f) continue
                cellDepths[validCells] = medDepth
                cellSharp[validCells] = sharp
                validCells++
            }
        }
        if (validCells < 6) {
            return FocalPlaneCurve(0.5f, 0f, 0f, 1f, false)
        }
        val binLo = floatArrayOf(0.00f, 0.20f, 0.40f, 0.60f, 0.72f)
        val binHi = floatArrayOf(0.28f, 0.48f, 0.68f, 0.88f, 1.00f)
        val binCenters = floatArrayOf(0.14f, 0.34f, 0.54f, 0.74f, 0.86f)
        var peakSharp = 0f
        var peakDepth = 0.5f
        var minBinSharp = Float.POSITIVE_INFINITY
        var populatedBins = 0
        for (b in binLo.indices) {
            var sumW = 0.0
            var sumWS = 0.0
            var cnt = 0
            for (i in 0 until validCells) {
                val d = cellDepths[i]
                if (d in binLo[b]..binHi[b]) {
                    val mid = binCenters[b]
                    val half = ((binHi[b] - binLo[b]) * 0.5f).coerceAtLeast(0.01f)
                    val w = (1f - kotlin.math.abs(d - mid) / (half * 1.25f)).coerceAtLeast(0.2f).toDouble()
                    sumW += w
                    sumWS += w * cellSharp[i].toDouble()
                    cnt++
                }
            }
            if (cnt >= 2 && sumW > 0.0) {
                val meanS = (sumWS / sumW).toFloat()
                populatedBins++
                if (meanS > peakSharp) {
                    peakSharp = meanS
                    peakDepth = binCenters[b]
                }
                if (meanS < minBinSharp) {
                    minBinSharp = meanS
                }
            }
        }
        if (populatedBins < 2 || !minBinSharp.isFinite()) {
            return FocalPlaneCurve(0.5f, peakSharp, 0f, 1f, false)
        }
        val ratio = peakSharp / minBinSharp.coerceAtLeast(1f)
        return FocalPlaneCurve(
            peakFocalDepth = peakDepth,
            peakSharpness = peakSharp,
            minBinSharpness = minBinSharp,
            dofSharpnessRatio = ratio,
            hasOpticalDof = ratio >= 1.65f && peakSharp >= 12f
        )
    }

    /**
     * Bounded role log-odds shift based on where a face sits relative to the optical focal plane.
     * - Behind focal plane & softer than focal peak: up to `-0.22f`
     * - Sitting cleanly on the focal plane & sharp: `+0.12f`
     */
    fun scoreFaceFocalPlaneShift(
        curve: FocalPlaneCurve,
        faceDepth: Float,
        faceSharpness: Float
    ): Float {
        if (!curve.hasOpticalDof || faceDepth !in 0f..1f || faceSharpness <= 0f) return 0f
        val dist = kotlin.math.abs(faceDepth - curve.peakFocalDepth)
        return when {
            faceDepth < curve.peakFocalDepth - 0.16f && dist >= 0.24f && faceSharpness < curve.peakSharpness * 0.48f ->
                -0.22f * ((dist - 0.20f) / 0.30f).coerceIn(0f, 1f)
            dist <= 0.14f && faceSharpness >= curve.peakSharpness * 0.65f -> 0.12f
            else -> 0f
        }
    }
}

/**
 * 100% offline 3D monocular depth estimator powered by Depth Anything V2 Small INT8
 * (`depth_anything_v2_vits_int8.onnx`, 26.0 MB, flagship asset) on ONNX Runtime CPU:
 *  - Selectively runs ONLY on multi-face or small-face crowd photos (`0 ms` overhead on solo
 *    portraits, selfies, pets, landscapes, and documents!).
 *  - Fused with U2-Net-P saliency to separate close foreground subjects (even near frame edges or
 *    in dim bars/restaurants) from physically distant background bystanders & photobombers!
 */
internal class DepthSubjectEngine(private val context: Context) {

    data class DepthMap(
        val values: FloatArray,
        val width: Int,
        val height: Int,
        val isHardwareDepth: Boolean = false
    ) {
        fun scoreFace(box: PersonMemoryEngine.FaceBox): Float =
            DepthSubjectScorer.scoreFaceDepth(values, width, height, box)

        fun scoreFaceOnly(box: PersonMemoryEngine.FaceBox): Float =
            DepthSubjectScorer.scoreFaceOnlyDepth(values, width, height, box)

        fun scoreFaceWithPerson(
            box: PersonMemoryEngine.FaceBox,
            person: SemanticSegmentationEngine.ScenePerson?
        ): Float = DepthSubjectScorer.scoreFaceDepthWithMask(values, width, height, box, person)

        fun estimatePersonDepth(person: SemanticSegmentationEngine.ScenePerson): Float =
            DepthSubjectScorer.estimatePersonMaskDepth(values, width, height, person)

        fun measureFlatness(box: PersonMemoryEngine.FaceBox): DepthSubjectScorer.DepthFlatnessMetrics? =
            DepthSubjectScorer.measureFaceFlatness(values, width, height, box)
    }

    private val env get() = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "pixel_values"
    private var unavailable = false

    val isAvailable: Boolean
        get() = !unavailable && (session != null || hasAsset(MODEL_ASSET_NAME))

    val isUsingQnnNpu: Boolean
        get() = OnnxRuntimeSupport.isQnnHtpActiveFor(MODEL_ASSET_NAME)

    private fun extractDepthProbe(sess: OrtSession): FloatArray? {
        val inKey = sess.inputNames.firstOrNull() ?: "pixel_values"
        val plane = SIZE * SIZE
        val total = 3 * plane
        val buf = ByteBuffer.allocateDirect(total * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (c in 0 until 3) {
            val offset = c * 0.17f
            for (y in 0 until SIZE) {
                val fy = (y.toFloat() / SIZE.toFloat()) - 0.5f
                for (x in 0 until SIZE) {
                    val fx = (x.toFloat() / SIZE.toFloat()) - 0.5f
                    buf.put((fx * 1.4f - fy * 1.1f + offset).coerceIn(-2.0f, 2.0f))
                }
            }
        }
        buf.rewind()
        return OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, SIZE.toLong(), SIZE.toLong())).use { tensor ->
            sess.run(mapOf(inKey to tensor)).use { result ->
                val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return@use null
                val fb = outTensor.floatBuffer
                val count = fb.remaining()
                if (count < 256) return@use null
                val raw = FloatArray(count)
                fb.get(raw)
                if (!DepthSubjectScorer.normalizeDepthMapInPlace(raw)) return@use null
                val stride = (count / 256).coerceAtLeast(1)
                FloatArray(256) { k -> raw[(k * stride).coerceAtMost(count - 1)] }
            }
        }
    }

    private fun hasAsset(assetName: String): Boolean =
        AiModelStorage.hasModel(context, assetName, minBytes = 10_000_000L)

    fun onModelPackUpdated() {
        synchronized(this) {
            if (session == null) {
                unavailable = false
            }
        }
    }

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private class InputBuffers(val width: Int, val height: Int) {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val pixels = IntArray(width * height)
        val channelArr = FloatArray(width * height * 3)
        val channels = ByteBuffer.allocateDirect(width * height * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect = Rect(0, 0, width, height)
    }

    // 2-slot LRU cache eliminates portrait/landscape buffer thrashing across mixed camera rolls.
    private val inputBufferSlots = ArrayList<InputBuffers>(2)
    private var cachedBitmapRef: java.lang.ref.WeakReference<Bitmap>? = null
    private var cachedBitmapGenId: Int = -1
    private var cachedBitmapW: Int = -1
    private var cachedBitmapH: Int = -1
    private var cachedBitmapDepthMap: DepthMap? = null
    private var cachedDepthPhotoKey: String? = null
    private var cachedDepthMap: DepthMap? = null

    private fun materializeModelFile(): File? =
        AiModelStorage.resolveModelFile(context, MODEL_ASSET_NAME, minBytes = 10_000_000L)

    private fun ensureSession(): OrtSession? {
        session?.let { return it }
        if (unavailable) return null
        return try {
            val file = materializeModelFile() ?: run {
                unavailable = true
                return null
            }
            val created = OnnxRuntimeSupport.createSessionWithFallback(
                env = env,
                modelPath = file.absolutePath,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                enableXnnpack = false,
                enableNnapi = false,
                isQuantizedInt8 = true,
                hasStaticShape = false,
                minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
                context = context,
                modelKey = MODEL_ASSET_NAME,
                enableQnnHtp = true,
                qnnSymbolicDims = mapOf(
                    "batch_size" to 1L,
                    "height" to SIZE.toLong(),
                    "width" to SIZE.toLong()
                ),
                qnnVerifier = { qnnSess ->
                    OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
                        env = env,
                        modelPath = file.absolutePath,
                        accelSession = qnnSess,
                        extractVector = ::extractDepthProbe,
                        isQuantizedInt8 = true,
                        minCosine = 0.995f,
                        maxNormRelDiff = 0.03f
                    )
                }
            )
            inputName = created.inputNames.firstOrNull() ?: "pixel_values"
            session = created
            created
        } catch (oom: OutOfMemoryError) {
            Log.w("DepthSubject", "Depth Anything V2 Small OOM — falling back to U2-Net-P", oom)
            null
        } catch (e: Exception) {
            Log.w("DepthSubject", "Depth Anything V2 Small unavailable, falling back to U2-Net-P", e)
            unavailable = true
            null
        }
    }

    @Synchronized
    fun computeDepthMapCached(source: Bitmap, photoKey: String): DepthMap? {
        if (cachedDepthPhotoKey == photoKey && cachedDepthMap != null) {
            return cachedDepthMap
        }
        return computeDepthMap(source)?.also {
            cachedDepthPhotoKey = photoKey
            cachedDepthMap = it
        }
    }

    @Synchronized
    fun computeDepthMap(source: Bitmap): DepthMap? {
        val prev = cachedBitmapDepthMap
        if (prev != null &&
            cachedBitmapRef?.get() === source &&
            cachedBitmapGenId == source.generationId &&
            cachedBitmapW == source.width &&
            cachedBitmapH == source.height
        ) {
            return prev
        }
        val detector = ensureSession() ?: return null
        return try {
            // On Hexagon HTP NPU, use the compiled static 252x252 grid; on CPU, preserve original
            // photo aspect ratio with ViT-Small patch-14 multiples (~252^2 area) without squashing!
            val (targetW, targetH) = computeTargetGridSize(
                srcW = source.width,
                srcH = source.height,
                useStaticQnnGrid = isUsingQnnNpu
            )
            val existingIdx = inputBufferSlots.indexOfFirst { it.width == targetW && it.height == targetH }
            val work = if (existingIdx >= 0) {
                val found = inputBufferSlots[existingIdx]
                if (existingIdx != 0) {
                    inputBufferSlots.removeAt(existingIdx)
                    inputBufferSlots.add(0, found)
                }
                found
            } else {
                if (inputBufferSlots.size >= 2) {
                    inputBufferSlots.removeAt(inputBufferSlots.lastIndex).bitmap.recycle()
                }
                InputBuffers(targetW, targetH).also { inputBufferSlots.add(0, it) }
            }
            work.canvas.drawBitmap(source, null, work.dstRect, work.paint)
            work.bitmap.getPixels(work.pixels, 0, targetW, 0, 0, targetW, targetH)

            val plane = targetW * targetH
            val plane2 = plane * 2
            val inv255 = 1f / 255f
            val pixels = work.pixels
            val arr = work.channelArr
            for (i in 0 until plane) {
                val px = pixels[i]
                val r = ((px shr 16) and 0xFF) * inv255
                val g = ((px shr 8) and 0xFF) * inv255
                val b = (px and 0xFF) * inv255
                arr[i] = (r - MEAN_R) * INV_STD_R
                arr[i + plane] = (g - MEAN_G) * INV_STD_G
                arr[i + plane2] = (b - MEAN_B) * INV_STD_B
            }
            val buf = work.channels
            buf.clear()
            buf.put(arr)
            buf.rewind()

            OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, targetH.toLong(), targetW.toLong())).use { tensor ->
                detector.run(mapOf(inputName to tensor)).use { result ->
                    val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                    val shape = outTensor.info.shape
                    val outH = if (shape.size >= 3) shape[shape.size - 2].toInt() else targetH
                    val outW = if (shape.size >= 2) shape[shape.size - 1].toInt() else targetW
                    if (outW <= 0 || outH <= 0) return null
                    val fb = outTensor.floatBuffer
                    val expected = outW * outH
                    if (fb.remaining() < expected) return null
                    val depth = FloatArray(expected)
                    fb.get(depth)
                    if (!DepthSubjectScorer.normalizeDepthMapInPlace(depth)) return null
                    DepthMap(values = depth, width = outW, height = outH).also { map ->
                        cachedBitmapRef = java.lang.ref.WeakReference(source)
                        cachedBitmapGenId = source.generationId
                        cachedBitmapW = source.width
                        cachedBitmapH = source.height
                        cachedBitmapDepthMap = map
                    }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w("DepthSubject", "Depth Anything V2 OOM — skipping depth pass", oom)
            null
        } catch (e: Exception) {
            Log.w("DepthSubject", "Depth Anything V2 inference failed", e)
            null
        }
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        unavailable = false
        for (slot in inputBufferSlots) {
            slot.bitmap.recycle()
        }
        inputBufferSlots.clear()
        cachedBitmapRef = null
        cachedBitmapGenId = -1
        cachedBitmapW = -1
        cachedBitmapH = -1
        cachedBitmapDepthMap = null
        cachedDepthPhotoKey = null
        cachedDepthMap = null
    }

    companion object {
        const val MODEL_ASSET_NAME = "depth_anything_v2_vits_int8.onnx"
        private const val SIZE = DepthSubjectScorer.INPUT_SIZE
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f
        private const val PATCH_SIZE = 14

        internal fun computeTargetGridSize(srcW: Int, srcH: Int, useStaticQnnGrid: Boolean): Pair<Int, Int> =
            if (useStaticQnnGrid) SIZE to SIZE else computeAspectPreservingGridSize(srcW, srcH)

        /**
         * Computes aspect-preserving ViT-Small patch-14 dimensions targeting `SIZE * SIZE` total
         * pixels (`~63.5k`), keeping vertical/horizontal depth geometry undistorted at the same speed.
         */
        internal fun computeAspectPreservingGridSize(srcW: Int, srcH: Int): Pair<Int, Int> {
            val w = srcW.coerceAtLeast(1).toFloat()
            val h = srcH.coerceAtLeast(1).toFloat()
            val aspect = (w / h).coerceIn(0.42f, 2.38f)
            val targetArea = (SIZE * SIZE).toFloat()
            val rawW = kotlin.math.sqrt(targetArea * aspect)
            val rawH = kotlin.math.sqrt(targetArea / aspect)
            val gridW = (((rawW / PATCH_SIZE) + 0.5f).toInt() * PATCH_SIZE).coerceIn(140, 364)
            val gridH = (((rawH / PATCH_SIZE) + 0.5f).toInt() * PATCH_SIZE).coerceIn(140, 364)
            return gridW to gridH
        }
    }
}
