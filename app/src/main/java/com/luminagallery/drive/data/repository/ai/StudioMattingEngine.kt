package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure-Kotlin matting & multi-AI fusion math for Adobe-grade studio cutouts (**BRIA RMBG-1.4** +
 * **EdgeSAM 3x** + **YOLO11m-seg** + **Selfie Multiclass** + **Depth Anything V2**), separated from
 * Android/ORT classes for deterministic JVM unit testing.
 */
internal object StudioMattingMath {

    /**
     * Normalizes raw BRIA RMBG-1.4 output values in-place into `[0f..1f]`.
     * Rejects flat / no-subject outputs (`maxVal < 0.32f` or span `< 0.08f`) so blank background
     * crops never stretch tiny floating-point noise into fake solid foregrounds.
     */
    fun normalizeRmbgOutputInPlace(values: FloatArray): Boolean {
        if (values.isEmpty()) return false
        var minVal = Float.POSITIVE_INFINITY
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in values) {
            if (!v.isFinite()) continue
            if (v < minVal) minVal = v
            if (v > maxVal) maxVal = v
        }
        if (!minVal.isFinite() || !maxVal.isFinite()) return false
        val span = maxVal - minVal
        if (!span.isFinite() || span < 0.08f || maxVal < 0.32f) {
            values.fill(0f)
            return false
        }
        // RMBG-1.4 outputs sigmoid probabilities in [0..1]; keep calibrated mattes intact ONLY when
        // already bounded near [0..1], so uncalibrated logits (e.g. [-6..+6]) still normalize cleanly!
        if (minVal in -0.02f..0.02f && maxVal in 0.98f..1.02f) {
            for (i in values.indices) {
                val v = values[i]
                values[i] = if (v.isFinite()) v.coerceIn(0f, 1f) else 0f
            }
            return true
        }
        val effMax = maxVal.coerceAtLeast(0.65f)
        val effSpan = (effMax - minVal).coerceAtLeast(0.08f)
        val invSpan = 1f / effSpan
        for (i in values.indices) {
            val v = values[i]
            values[i] = if (v.isFinite()) ((v - minVal) * invSpan).coerceIn(0f, 1f) else 0f
        }
        return true
    }

    /**
     * Result of fusing a high-resolution studio matting alpha ([rmbgAlpha], e.g. 512–1024px from
     * BRIA RMBG-1.4) with an instance-selection mask ([instanceAlpha], e.g. 256px EdgeSAM 3x
     * grounded by YOLO11m-seg) and optional human semantic mask ([humanSemanticAlpha]).
     *
     * Handles BOTH real-world scenarios cleanly without ever aborting when EdgeSAM forgets a sleeve,
     * hair bun, or shadowed leg, AND without leaking onto neighboring people in a group shot:
     *  1. **Isolated subject mode** (RMBG isolates the same single object around the user's tap —
     *     no massive spill onto separate neighbor objects): RMBG-1.4 becomes the authoritative
     *     high-res studio alpha (eliminating plain-color wall/floor shadows and coarse jagged edges),
     *     while gently rescuing any solid core parts confirmed by both instance + semantic masks.
     *  2. **Multi-object / touching-crowd mode** (RMBG highlights multiple touching people/objects
     *     together so its foreground area far exceeds the tapped instance): EdgeSAM + YOLO defines
     *     the inter-instance boundary separating the held person/object from neighbors, while
     *     RMBG-1.4 carves razor-sharp hair strands, clothes edges, and shadow-free background borders
     *     everywhere along the outer silhouette (and recovers forgotten sleeves/hair/shoes inside
     *     the instance's safe non-neighbor zone!).
     */
    data class FusedStudioAlpha(
        val alpha: FloatArray,
        val width: Int,
        val height: Int,
        val usedHighResStudioMatte: Boolean
    )

    fun cropFullFrameMapToBox(
        fullMap: FloatArray,
        fullWidth: Int,
        fullHeight: Int,
        cropBox: PersonMemoryEngine.FaceBox,
        targetWidth: Int,
        targetHeight: Int
    ): FloatArray {
        val tw = targetWidth.coerceAtLeast(1)
        val th = targetHeight.coerceAtLeast(1)
        val out = FloatArray(tw * th)
        if (fullWidth < 2 || fullHeight < 2 || fullMap.size < fullWidth * fullHeight) return out
        val bL = cropBox.left.coerceIn(0f, 1f)
        val bT = cropBox.top.coerceIn(0f, 1f)
        val bW = (cropBox.right - cropBox.left).coerceIn(1e-4f, 1f)
        val bH = (cropBox.bottom - cropBox.top).coerceIn(1e-4f, 1f)
        val invTw = 1f / (tw - 1).coerceAtLeast(1).toFloat()
        val invTh = 1f / (th - 1).coerceAtLeast(1).toFloat()
        for (y in 0 until th) {
            val v = (bT + (y * invTh) * bH).coerceIn(0f, 1f)
            val row = y * tw
            for (x in 0 until tw) {
                val u = (bL + (x * invTw) * bW).coerceIn(0f, 1f)
                out[row + x] = AiCreativeMath.bilinearSample(
                    map = fullMap,
                    mw = fullWidth,
                    mh = fullHeight,
                    u = u,
                    v = v
                )
            }
        }
        return out
    }

    fun doesRmbgDivergeFromInstance(
        rmbgAlpha: FloatArray,
        rmbgWidth: Int,
        rmbgHeight: Int,
        instanceAlpha: FloatArray,
        instanceWidth: Int,
        instanceHeight: Int,
        semanticObjectAlpha: FloatArray? = null,
        semanticObjectWidth: Int = 0,
        semanticObjectHeight: Int = 0
    ): Boolean {
        if (rmbgWidth < 8 || rmbgHeight < 8 || rmbgAlpha.size < rmbgWidth * rmbgHeight) return false
        if (instanceWidth < 8 || instanceHeight < 8 || instanceAlpha.size < instanceWidth * instanceHeight) return false
        val hasSem = semanticObjectAlpha != null && semanticObjectWidth >= 8 && semanticObjectHeight >= 8 &&
            semanticObjectAlpha.size >= semanticObjectWidth * semanticObjectHeight
        val grid = 48
        val inv = 1f / (grid - 1).toFloat()
        var rmbgFg = 0
        var instFg = 0
        var inter = 0
        var semFg = 0
        var rmbgExtraBothReject = 0
        var missedByRmbg = 0
        for (gy in 0 until grid) {
            val v = gy * inv
            for (gx in 0 until grid) {
                val u = gx * inv
                val rHit = AiCreativeMath.bilinearSample(rmbgAlpha, rmbgWidth, rmbgHeight, u, v) >= 0.45f
                val iHit = AiCreativeMath.bilinearSample(instanceAlpha, instanceWidth, instanceHeight, u, v) >= 0.45f
                val semVal = if (hasSem) {
                    AiCreativeMath.bilinearSample(semanticObjectAlpha, semanticObjectWidth, semanticObjectHeight, u, v)
                } else {
                    0f
                }
                if (rHit) rmbgFg++
                if (iHit) instFg++
                if (rHit && iHit) inter++
                if (hasSem && semVal >= 0.50f) {
                    semFg++
                }
                if (rHit && !iHit && (!hasSem || semVal < 0.25f)) {
                    rmbgExtraBothReject++
                }
                if (!rHit && ((hasSem && semVal >= 0.55f) || (iHit && (!hasSem || semVal >= 0.35f)))) {
                    missedByRmbg++
                }
            }
        }
        if (instFg < 12) return true
        val union = (rmbgFg + instFg - inter).coerceAtLeast(1)
        val iou = inter.toFloat() / union.toFloat()
        val rmbgToInstRatio = rmbgFg.toFloat() / instFg.toFloat()
        val rmbgToSemDiverges = hasSem && semFg >= 12 && rmbgFg.toFloat() / semFg.toFloat() > 1.22f
        val extraLobeFrac = rmbgExtraBothReject.toFloat() / instFg.toFloat()
        val missedExtremityFrac = missedByRmbg.toFloat() / instFg.toFloat()
        return iou < 0.80f ||
            rmbgToInstRatio > 1.18f ||
            rmbgToInstRatio < 0.78f ||
            rmbgToSemDiverges ||
            extraLobeFrac >= 0.035f ||
            missedExtremityFrac >= 0.030f
    }

    fun fuseStudioMatteWithInstanceSelection(
        rmbgAlpha: FloatArray,
        rmbgWidth: Int,
        rmbgHeight: Int,
        instanceAlpha: FloatArray?,
        instanceWidth: Int,
        instanceHeight: Int,
        tapCropX: Float,
        tapCropY: Float,
        humanSemanticAlpha: FloatArray? = null,
        humanSemanticWidth: Int = 0,
        humanSemanticHeight: Int = 0,
        neighborBoxesInCrop: List<PersonMemoryEngine.FaceBox> = emptyList(),
        semanticObjectAlpha: FloatArray? = null,
        semanticObjectWidth: Int = 0,
        semanticObjectHeight: Int = 0,
        depthAlpha: FloatArray? = null,
        depthWidth: Int = 0,
        depthHeight: Int = 0
    ): FusedStudioAlpha {
        val total = rmbgWidth * rmbgHeight
        if (total <= 0 || rmbgAlpha.size < total) {
            return FusedStudioAlpha(
                alpha = instanceAlpha?.copyOf() ?: FloatArray(0),
                width = instanceWidth,
                height = instanceHeight,
                usedHighResStudioMatte = false
            )
        }

        // Verify RMBG actually covers the tapped object (within a small neighborhood of tap)
        val tx = (tapCropX.coerceIn(0f, 1f) * (rmbgWidth - 1)).roundToInt().coerceIn(0, rmbgWidth - 1)
        val ty = (tapCropY.coerceIn(0f, 1f) * (rmbgHeight - 1)).roundToInt().coerceIn(0, rmbgHeight - 1)
        val searchR = (min(rmbgWidth, rmbgHeight) * 0.06f).roundToInt().coerceIn(6, 36)
        var tapPeakRmbg = 0f
        for (y in (ty - searchR).coerceAtLeast(0)..(ty + searchR).coerceAtMost(rmbgHeight - 1)) {
            val row = y * rmbgWidth
            for (x in (tx - searchR).coerceAtLeast(0)..(tx + searchR).coerceAtMost(rmbgWidth - 1)) {
                val v = rmbgAlpha[row + x]
                if (v > tapPeakRmbg) tapPeakRmbg = v
            }
        }

        // If user tapped a non-salient background object that RMBG ignored (e.g. a wall painting or
        // tiny mug next to a huge foreground person), keep EdgeSAM's exact point selection!
        if (tapPeakRmbg < 0.35f) {
            if (instanceAlpha != null && instanceWidth > 0 && instanceHeight > 0) {
                return FusedStudioAlpha(
                    alpha = instanceAlpha.copyOf(),
                    width = instanceWidth,
                    height = instanceHeight,
                    usedHighResStudioMatte = false
                )
            }
        }

        // Isolate the RMBG connected component anchored at the user's tap
        val rmbgIsolated = rmbgAlpha.copyOf()
        SubjectMaskMath.keepCenterConnectedComponentInPlace(
            alpha = rmbgIsolated,
            width = rmbgWidth,
            height = rmbgHeight,
            seedX = tx,
            seedY = ty,
            searchRadius = searchR
        )

        // Pure RMBG path when no EdgeSAM instance mask is available
        if (instanceAlpha == null || instanceWidth < 8 || instanceHeight < 8 ||
            instanceAlpha.size < instanceWidth * instanceHeight
        ) {
            if (humanSemanticAlpha != null && humanSemanticWidth >= 8 && humanSemanticHeight >= 8 &&
                humanSemanticAlpha.size >= humanSemanticWidth * humanSemanticHeight
            ) {
                enrichHumanHairAndClothesInPlace(
                    target = rmbgIsolated,
                    width = rmbgWidth,
                    height = rmbgHeight,
                    humanAlpha = humanSemanticAlpha,
                    humanWidth = humanSemanticWidth,
                    humanHeight = humanSemanticHeight,
                    guardMask = null
                )
            }
            AiCreativeMath.fillSmallInteriorHolesInPlace(rmbgIsolated, rmbgWidth, rmbgHeight, maxHoleFraction = 0.014f)
            return FusedStudioAlpha(rmbgIsolated, rmbgWidth, rmbgHeight, usedHighResStudioMatte = true)
        }

        // Upsample EdgeSAM instance alpha (and optional YOLO11m-seg + Depth maps) onto RMBG's grid
        val hasSem = semanticObjectAlpha != null && semanticObjectWidth >= 8 && semanticObjectHeight >= 8 &&
            semanticObjectAlpha.size >= semanticObjectWidth * semanticObjectHeight
        val hasDepth = depthAlpha != null && depthWidth >= 8 && depthHeight >= 8 &&
            depthAlpha.size >= depthWidth * depthHeight
        val instOnRmbg = FloatArray(total)
        val semOnRmbg = if (hasSem) FloatArray(total) else null
        val depthOnRmbg = if (hasDepth) FloatArray(total) else null
        val invW = 1f / (rmbgWidth - 1).coerceAtLeast(1).toFloat()
        val invH = 1f / (rmbgHeight - 1).coerceAtLeast(1).toFloat()
        var rmbgFg = 0
        var instFg = 0
        var interFg = 0
        var semFg = 0
        for (y in 0 until rmbgHeight) {
            val v = y * invH
            val row = y * rmbgWidth
            for (x in 0 until rmbgWidth) {
                val u = x * invW
                val iv = AiCreativeMath.bilinearSample(
                    map = instanceAlpha,
                    mw = instanceWidth,
                    mh = instanceHeight,
                    u = u,
                    v = v
                )
                val idx = row + x
                instOnRmbg[idx] = iv
                if (semOnRmbg != null && semanticObjectAlpha != null) {
                    val sv = AiCreativeMath.bilinearSample(
                        map = semanticObjectAlpha,
                        mw = semanticObjectWidth,
                        mh = semanticObjectHeight,
                        u = u,
                        v = v
                    )
                    semOnRmbg[idx] = sv
                    if (sv >= 0.50f) semFg++
                }
                if (depthOnRmbg != null && depthAlpha != null) {
                    depthOnRmbg[idx] = AiCreativeMath.bilinearSample(
                        map = depthAlpha,
                        mw = depthWidth,
                        mh = depthHeight,
                        u = u,
                        v = v
                    )
                }
                val rHit = rmbgIsolated[idx] >= 0.45f
                val iHit = iv >= 0.45f
                if (rHit) rmbgFg++
                if (iHit) instFg++
                if (rHit && iHit) interFg++
            }
        }
        if (rmbgFg < 24) {
            return FusedStudioAlpha(instanceAlpha.copyOf(), instanceWidth, instanceHeight, usedHighResStudioMatte = false)
        }
        val unionFg = (rmbgFg + instFg - interFg).coerceAtLeast(1)
        val iou = interFg.toFloat() / unionFg.toFloat()
        val rmbgToInstRatio = if (instFg > 0) rmbgFg.toFloat() / instFg.toFloat() else 1f
        val instCoverageByRmbg = if (instFg > 0) interFg.toFloat() / instFg.toFloat() else 0f
        val unguardedBgOverreach = semOnRmbg != null && semFg >= 24 && instFg >= 24 &&
            rmbgFg > semFg * 1.48f && rmbgFg > instFg * 1.48f && depthOnRmbg == null

        // Check whether RMBG spilled significantly onto a distinct neighboring object/person
        var neighborSpill = false
        for (nb in neighborBoxesInCrop) {
            if (!nb.isValidBox) continue
            val nx0 = (nb.left * rmbgWidth).toInt().coerceIn(0, rmbgWidth - 1)
            val nx1 = (nb.right * rmbgWidth).toInt().coerceIn(nx0 + 1, rmbgWidth)
            val ny0 = (nb.top * rmbgHeight).toInt().coerceIn(0, rmbgHeight - 1)
            val ny1 = (nb.bottom * rmbgHeight).toInt().coerceIn(ny0 + 1, rmbgHeight)
            var nbRmbgOnly = 0
            var nbArea = 0
            for (y in ny0 until ny1 step 2) {
                val row = y * rmbgWidth
                for (x in nx0 until nx1 step 2) {
                    nbArea++
                    if (rmbgIsolated[row + x] >= 0.50f && instOnRmbg[row + x] < 0.25f) {
                        nbRmbgOnly++
                    }
                }
            }
            if (nbArea > 16 && nbRmbgOnly.toFloat() / nbArea.toFloat() >= 0.28f) {
                neighborSpill = true
                break
            }
        }

        // Case 1: Isolated subject — RMBG cleanly segments the SAME single subject (and didn't
        // swallow a separate neighbor or a giant 2× wider group). Also handles the exact case
        // where EdgeSAM forgot a shirt/pants/hair (rmbgToInstRatio up to 1.85 when NO neighbor
        // exists and RMBG covers >= 72% of EdgeSAM's core!).
        val isCleanSingleSubject = !neighborSpill && !unguardedBgOverreach && (
            (iou >= 0.58f && rmbgToInstRatio in 0.55f..1.65f) ||
                (neighborBoxesInCrop.isEmpty() && instCoverageByRmbg >= 0.72f && rmbgToInstRatio in 0.55f..2.10f)
            )

        if (isCleanSingleSubject) {
            val out = rmbgIsolated
            if (humanSemanticAlpha != null && humanSemanticWidth >= 8 && humanSemanticHeight >= 8 &&
                humanSemanticAlpha.size >= humanSemanticWidth * humanSemanticHeight
            ) {
                enrichHumanHairAndClothesInPlace(
                    target = out,
                    width = rmbgWidth,
                    height = rmbgHeight,
                    humanAlpha = humanSemanticAlpha,
                    humanWidth = humanSemanticWidth,
                    humanHeight = humanSemanticHeight,
                    guardMask = null
                )
            }
            rescueSemanticLimbsAndEarsInPlace(
                target = out,
                width = rmbgWidth,
                height = rmbgHeight,
                instOnRmbg = instOnRmbg,
                semOnRmbg = semOnRmbg,
                depthOnRmbg = depthOnRmbg,
                guardMask = null
            )
            if (semOnRmbg != null && pruneConsensusBackgroundLobesInPlace(
                    target = out,
                    width = rmbgWidth,
                    height = rmbgHeight,
                    instOnRmbg = instOnRmbg,
                    semOnRmbg = semOnRmbg
                )
            ) {
                SubjectMaskMath.keepCenterConnectedComponentInPlace(
                    alpha = out,
                    width = rmbgWidth,
                    height = rmbgHeight,
                    seedX = tx,
                    seedY = ty,
                    searchRadius = searchR
                )
            }
            if (depthOnRmbg != null && pruneDepthBackgroundLeakInPlace(
                    target = out,
                    width = rmbgWidth,
                    height = rmbgHeight,
                    instOnRmbg = instOnRmbg,
                    semOnRmbg = semOnRmbg,
                    depthOnRmbg = depthOnRmbg,
                    humanAlpha = humanSemanticAlpha,
                    humanWidth = humanSemanticWidth,
                    humanHeight = humanSemanticHeight
                )
            ) {
                SubjectMaskMath.keepCenterConnectedComponentInPlace(
                    alpha = out,
                    width = rmbgWidth,
                    height = rmbgHeight,
                    seedX = tx,
                    seedY = ty,
                    searchRadius = searchR
                )
            }
            AiCreativeMath.fillSmallInteriorHolesInPlace(out, rmbgWidth, rmbgHeight, maxHoleFraction = 0.014f)
            return FusedStudioAlpha(out, rmbgWidth, rmbgHeight, usedHighResStudioMatte = true)
        }

        // Case 2: Multi-object / touching-people scene — EdgeSAM + YOLO11m-seg separates the held
        // instance from touching neighbors and protects outstretched arms/cat ears, while RMBG-1.4
        // delivers razor-sharp hair strands, clothes edges, and shadow-free borders!
        val envRadius = (min(rmbgWidth, rmbgHeight) * 0.055f).roundToInt().coerceIn(10, 36)
        val instBinary = IntArray(total) { i ->
            val semHit = semOnRmbg != null && semOnRmbg[i] >= 0.48f
            if (instOnRmbg[i] >= 0.42f || semHit) 255 else 0
        }
        val dilatedEnv = AiCreativeMath.dilateAlphaMask(instBinary, rmbgWidth, rmbgHeight, envRadius)
        val envFloat = FloatArray(total) { i -> dilatedEnv[i] / 255f }
        AiCreativeMath.smoothFloatGaussianInPlace(envFloat, rmbgWidth, rmbgHeight, radius = max(3, envRadius / 3), passes = 1)

        // Carve smooth neighbor exclusion zones ONLY where a neighbor exists AND neither EdgeSAM nor YOLO says fg
        if (neighborBoxesInCrop.isNotEmpty()) {
            val exclMask = FloatArray(total) { 1f }
            for (nb in neighborBoxesInCrop) {
                if (!nb.isValidBox) continue
                val nx0 = (nb.left * rmbgWidth).toInt().coerceIn(0, rmbgWidth - 1)
                val nx1 = (nb.right * rmbgWidth).toInt().coerceIn(nx0 + 1, rmbgWidth)
                val ny0 = (nb.top * rmbgHeight).toInt().coerceIn(0, rmbgHeight - 1)
                val ny1 = (nb.bottom * rmbgHeight).toInt().coerceIn(ny0 + 1, rmbgHeight)
                for (y in ny0 until ny1) {
                    val row = y * rmbgWidth
                    for (x in nx0 until nx1) {
                        val idx = row + x
                        val semLow = semOnRmbg == null || semOnRmbg[idx] < 0.48f
                        if (instOnRmbg[idx] < 0.30f && semLow) {
                            exclMask[idx] = min(exclMask[idx], instOnRmbg[idx])
                        }
                    }
                }
            }
            AiCreativeMath.smoothFloatGaussianInPlace(exclMask, rmbgWidth, rmbgHeight, radius = 3, passes = 1)
            for (i in 0 until total) {
                envFloat[i] = min(envFloat[i], exclMask[i])
            }
        }

        val fused = FloatArray(total)
        for (i in 0 until total) {
            val r = rmbgIsolated[i]
            val s = instOnRmbg[i]
            val sem = semOnRmbg?.get(i) ?: 0f
            val env = envFloat[i]
            val instanceGatedRmbg = r * env
            val shadowClean = if (r < 0.12f && s < 0.88f) {
                r * 0.5f
            } else if (s >= 0.78f && r >= 0.65f) {
                max(r, s)
            } else {
                instanceGatedRmbg
            }
            val rescuedLimb = if (semOnRmbg != null && r in 0.02f..0.75f &&
                ((s >= 0.60f && sem >= 0.56f) || (sem >= 0.72f && s >= 0.42f)) &&
                env >= 0.50f
            ) {
                max(shadowClean, max(min(s, sem), 0.75f * sem) * 0.90f * env)
            } else {
                shadowClean
            }
            fused[i] = rescuedLimb.coerceIn(0f, 1f)
        }

        if (humanSemanticAlpha != null && humanSemanticWidth >= 8 && humanSemanticHeight >= 8 &&
            humanSemanticAlpha.size >= humanSemanticWidth * humanSemanticHeight
        ) {
            enrichHumanHairAndClothesInPlace(
                target = fused,
                width = rmbgWidth,
                height = rmbgHeight,
                humanAlpha = humanSemanticAlpha,
                humanWidth = humanSemanticWidth,
                humanHeight = humanSemanticHeight,
                guardMask = envFloat
            )
        }
        rescueSemanticLimbsAndEarsInPlace(
            target = fused,
            width = rmbgWidth,
            height = rmbgHeight,
            instOnRmbg = instOnRmbg,
            semOnRmbg = semOnRmbg,
            depthOnRmbg = depthOnRmbg,
            guardMask = envFloat
        )
        if (depthOnRmbg != null) {
            pruneDepthBackgroundLeakInPlace(
                target = fused,
                width = rmbgWidth,
                height = rmbgHeight,
                instOnRmbg = instOnRmbg,
                semOnRmbg = semOnRmbg,
                depthOnRmbg = depthOnRmbg,
                humanAlpha = humanSemanticAlpha,
                humanWidth = humanSemanticWidth,
                humanHeight = humanSemanticHeight
            )
        }

        SubjectMaskMath.keepCenterConnectedComponentInPlace(
            alpha = fused,
            width = rmbgWidth,
            height = rmbgHeight,
            seedX = tx,
            seedY = ty,
            searchRadius = searchR
        )
        AiCreativeMath.fillSmallInteriorHolesInPlace(fused, rmbgWidth, rmbgHeight, maxHoleFraction = 0.014f)
        return FusedStudioAlpha(fused, rmbgWidth, rmbgHeight, usedHighResStudioMatte = true)
    }

    /**
     * Rescues fine semantic extremities (outstretched arms, hands, cat ears, paws, tail) where
     * BRIA RMBG dipped on a dark/shadowed region while BOTH EdgeSAM and YOLO11m-seg agree on
     * foreground (and 3D depth stays consistent when available).
     */
    private fun rescueSemanticLimbsAndEarsInPlace(
        target: FloatArray,
        width: Int,
        height: Int,
        instOnRmbg: FloatArray,
        semOnRmbg: FloatArray?,
        depthOnRmbg: FloatArray?,
        guardMask: FloatArray?
    ) {
        val total = width * height
        if (total <= 0) return
        val step = max(1, min(width, height) / 64)
        var inter = 0
        var union = 0
        for (y in 0 until height step step) {
            val row = y * width
            for (x in 0 until width step step) {
                val idx = row + x
                val tHit = target[idx] >= 0.45f
                val sHit = (semOnRmbg?.get(idx) ?: instOnRmbg[idx]) >= 0.50f
                if (tHit && sHit) inter++
                if (tHit || sHit) union++
            }
        }
        val iou = if (union > 0) inter.toFloat() / union.toFloat() else 0f
        val minIou = if (semOnRmbg != null) 0.42f else 0.48f
        if (iou < minIou) return

        var coreDepthP20 = -1f
        if (depthOnRmbg != null) {
            val hist = IntArray(256)
            var coreCount = 0
            for (i in 0 until total step max(1, total / 4096)) {
                val confirm = semOnRmbg?.get(i) ?: instOnRmbg[i]
                if (target[i] >= 0.70f && confirm >= 0.55f) {
                    val bin = (depthOnRmbg[i].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
                    hist[bin]++
                    coreCount++
                }
            }
            if (coreCount >= 24) {
                val p20Idx = (coreCount * 0.20f).roundToInt().coerceAtLeast(1)
                var cum = 0
                for (b in 0..255) {
                    cum += hist[b]
                    if (cum >= p20Idx) {
                        coreDepthP20 = b / 255f
                        break
                    }
                }
            }
        }

        for (i in 0 until total) {
            val t = target[i]
            if (t >= 0.78f) continue
            val g = guardMask?.get(i) ?: 1f
            if (g < 0.45f) continue
            val s = instOnRmbg[i]
            val sem = semOnRmbg?.get(i) ?: 0f
            val boostCandidate = if (semOnRmbg != null) {
                val depthForegroundMatch = depthOnRmbg != null && coreDepthP20 >= 0f && depthOnRmbg[i] >= coreDepthP20 - 0.15f
                when {
                    s >= 0.52f && sem >= 0.52f -> max(min(s, sem), 0.78f * sem) * 0.92f * g
                    sem >= 0.70f && s >= 0.42f -> 0.78f * sem * 0.92f * g
                    s >= 0.78f && sem >= 0.45f -> 0.80f * s * g
                    sem >= 0.60f && depthForegroundMatch -> 0.85f * sem * g
                    s >= 0.76f && depthForegroundMatch && (t >= 0.02f || sem >= 0.20f) -> 0.84f * s * g
                    else -> 0f
                }
            } else {
                // Single-model EdgeSAM fallback: only rescue dipped pixels (t >= 0.02f) or
                // pixels whose 3D depth explicitly sits on the subject plane so plain-color
                // wall shadows outside RMBG (t == 0f, no depth) are never leaked.
                val singleModelCorroborated = (t >= 0.02f) ||
                    (depthOnRmbg != null && coreDepthP20 >= 0f && depthOnRmbg[i] >= coreDepthP20 - 0.14f)
                if (s >= 0.74f && g >= 0.62f && singleModelCorroborated) {
                    0.82f * s * g
                } else 0f
            }
            if (boostCandidate > t) {
                val maxDrop = if (semOnRmbg != null) 0.18f else 0.14f
                val depthOk = depthOnRmbg == null || coreDepthP20 < 0f || depthOnRmbg[i] >= coreDepthP20 - maxDrop
                if (depthOk) {
                    target[i] = boostCandidate.coerceIn(0f, 1f)
                }
            }
        }
    }

    /**
     * Shears off background chunks (chairs, walls, couches, shelves) that RMBG crisply attached
     * to the cutout when 3D Depth places them clearly behind the subject's depth plane and
     * EdgeSAM/YOLO do not confirm them as part of the subject.
     */
    private fun pruneDepthBackgroundLeakInPlace(
        target: FloatArray,
        width: Int,
        height: Int,
        instOnRmbg: FloatArray,
        semOnRmbg: FloatArray?,
        depthOnRmbg: FloatArray,
        humanAlpha: FloatArray? = null,
        humanWidth: Int = 0,
        humanHeight: Int = 0
    ): Boolean {
        val total = width * height
        if (total <= 0) return false
        val hist = IntArray(256)
        var coreCount = 0
        val stride = max(1, total / 4096)
        for (i in 0 until total step stride) {
            val semHit = semOnRmbg != null && semOnRmbg[i] >= 0.58f
            if (target[i] >= 0.72f && (instOnRmbg[i] >= 0.55f || semHit)) {
                val bin = (depthOnRmbg[i].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
                hist[bin]++
                coreCount++
            }
        }
        if (coreCount < 32) return false
        val p20Rank = (coreCount * 0.20f).roundToInt().coerceAtLeast(1)
        val medRank = (coreCount * 0.50f).roundToInt().coerceAtLeast(1)
        var coreP20 = 0f
        var coreMedian = 0f
        var cum = 0
        for (b in 0..255) {
            cum += hist[b]
            if (coreP20 == 0f && cum >= p20Rank) coreP20 = b / 255f
            if (cum >= medRank) {
                coreMedian = b / 255f
                break
            }
        }
        if (coreMedian < 0.30f) return false

        val hasHumanMask = humanAlpha != null && humanWidth >= 8 && humanHeight >= 8 &&
            humanAlpha.size >= humanWidth * humanHeight
        val invW = 1f / (width - 1).coerceAtLeast(1).toFloat()
        val invH = 1f / (height - 1).coerceAtLeast(1).toFloat()
        var pruned = false
        for (y in 0 until height) {
            val v = y * invH
            val rowOff = y * width
            for (x in 0 until width) {
                val i = rowOff + x
                val t = target[i]
                if (t <= 0.05f) continue
                val s = instOnRmbg[i]
                val sem = semOnRmbg?.get(i) ?: 0f
                if (humanAlpha != null && hasHumanMask && max(s, sem) >= 0.40f) {
                    val hVal = AiCreativeMath.bilinearSample(humanAlpha, humanWidth, humanHeight, x * invW, v)
                    if (hVal >= 0.78f) continue
                }
                val d = depthOnRmbg[i]
                val gapP20 = coreP20 - d
                val gapMed = coreMedian - d
                if (semOnRmbg != null && s < 0.18f && sem < 0.18f) {
                    if (gapP20 >= 0.10f && gapMed >= 0.14f) {
                        val keep = 1f - AiCreativeMath.smoothstep(0.10f, 0.22f, gapP20)
                        target[i] = (t * keep).coerceIn(0f, 1f)
                        pruned = true
                    }
                } else if (s < 0.32f && sem < 0.32f) {
                    if (gapP20 >= 0.14f && gapMed >= 0.20f) {
                        val keep = 1f - AiCreativeMath.smoothstep(0.14f, 0.26f, gapP20)
                        target[i] = (t * keep).coerceIn(0f, 1f)
                        pruned = true
                    }
                } else if (max(s, sem) < 0.45f) {
                    if (gapP20 >= 0.24f && gapMed >= 0.30f) {
                        val keep = 1f - AiCreativeMath.smoothstep(0.24f, 0.36f, gapP20)
                        target[i] = (t * keep).coerceIn(0f, 1f)
                        pruned = true
                    }
                }
            }
        }
        return pruned
    }

    /**
     * Shears off protruding same-plane background lobes (such as a folded towel, pillow, or bag
     * touching a pet or person) that BRIA RMBG-1.4 included when BOTH EdgeSAM and YOLO strongly
     * reject the region (`< 0.14`) and it lies outside a tight fur/hair dilation margin around the
     * corroborated subject silhouette.
     */
    private fun pruneConsensusBackgroundLobesInPlace(
        target: FloatArray,
        width: Int,
        height: Int,
        instOnRmbg: FloatArray,
        semOnRmbg: FloatArray
    ): Boolean {
        val total = width * height
        if (total <= 0 || target.size < total || instOnRmbg.size < total || semOnRmbg.size < total) {
            return false
        }
        val step = max(1, min(width, height) / 64)
        var inter = 0
        var union = 0
        for (y in 0 until height step step) {
            val row = y * width
            for (x in 0 until width step step) {
                val idx = row + x
                val tHit = target[idx] >= 0.45f
                val sHit = instOnRmbg[idx] >= 0.32f || semOnRmbg[idx] >= 0.32f
                if (tHit && sHit) inter++
                if (tHit || sHit) union++
            }
        }
        val iou = if (union > 0) inter.toFloat() / union.toFloat() else 0f
        if (iou < 0.55f) return false

        val furMarginPx = (min(width, height) * 0.022f).roundToInt().coerceIn(3, 12)
        val corroboratedBinary = IntArray(total) { i ->
            if (instOnRmbg[i] >= 0.32f || semOnRmbg[i] >= 0.32f) 255 else 0
        }
        val dilated = AiCreativeMath.dilateAlphaMask(corroboratedBinary, width, height, furMarginPx)
        val envWeight = FloatArray(total) { i -> dilated[i] / 255f }
        AiCreativeMath.smoothFloatGaussianInPlace(envWeight, width, height, radius = 2, passes = 1)

        var pruned = false
        for (i in 0 until total) {
            val t = target[i]
            if (t <= 0.05f) continue
            if (instOnRmbg[i] < 0.14f && semOnRmbg[i] < 0.14f && envWeight[i] < 0.98f) {
                target[i] = (t * envWeight[i]).coerceIn(0f, 1f)
                pruned = true
            }
        }
        return pruned
    }

    /**
     * Softly rescues high-confidence human hair/clothes/skin pixels confirmed by MediaPipe Selfie
     * Multiclass (`>= 0.80`) right along the subject perimeter if RMBG dipped on a dark/shadowed
     * garment or fine hair fringe, without ever allowing dark background leaks.
     */
    private fun enrichHumanHairAndClothesInPlace(
        target: FloatArray,
        width: Int,
        height: Int,
        humanAlpha: FloatArray,
        humanWidth: Int,
        humanHeight: Int,
        guardMask: FloatArray?
    ) {
        val total = width * height
        if (total <= 0) return
        // First confirm reasonable global agreement between target & human semantic mask
        var inter = 0
        var union = 0
        val invW = 1f / (width - 1).coerceAtLeast(1).toFloat()
        val invH = 1f / (height - 1).coerceAtLeast(1).toFloat()
        val step = max(1, min(width, height) / 96)
        for (y in 0 until height step step) {
            val v = y * invH
            val row = y * width
            for (x in 0 until width step step) {
                val hVal = AiCreativeMath.bilinearSample(humanAlpha, humanWidth, humanHeight, x * invW, v)
                val tFg = target[row + x] >= 0.45f
                val hFg = hVal >= 0.50f
                if (tFg && hFg) inter++
                if (tFg || hFg) union++
            }
        }
        val iou = if (union > 0) inter.toFloat() / union.toFloat() else 0f
        if (iou < 0.48f) return

        // Boost borderline hair/clothes/arms boundary pixels (and cleanly dropped dark sleeves where
        // Selfie Multiclass is super confident >= 0.84 inside the instance guard!)
        for (y in 0 until height) {
            val v = y * invH
            val row = y * width
            for (x in 0 until width) {
                val idx = row + x
                val t = target[idx]
                if (t >= 0.80f) continue
                val g = guardMask?.get(idx) ?: 1f
                if (g < 0.45f) continue
                val hVal = AiCreativeMath.bilinearSample(humanAlpha, humanWidth, humanHeight, x * invW, v)
                if ((t >= 0.12f && hVal >= 0.74f) || (t < 0.12f && hVal >= 0.84f && g >= 0.60f)) {
                    val lifted = t + (hVal - t) * 0.65f * g
                    target[idx] = lifted.coerceIn(0f, 1f)
                }
            }
        }
    }

    /**
     * Returns `true` when the BRIA RMBG-1.4 studio matte already has a razor-crisp silhouette
     * (negligible uncertain `0.15..0.85` haze/shadow band and solid foreground core), allowing
     * Lift Subject to skip the redundant Depth Anything V2 pass (~25–30% faster cutouts) while
     * keeping 3D Depth active on shadowed, low-contrast, or ambiguous scenes.
     */
    fun isMatteCrispEnoughToSkipDepth(
        alpha: FloatArray,
        width: Int,
        height: Int
    ): Boolean {
        val total = width * height
        if (total < 64 || alpha.size < total) return false
        val stride = (total / 4096).coerceAtLeast(1)
        var sampled = 0
        var coreFg = 0
        var uncertain = 0
        var idx = 0
        while (idx < total) {
            val a = alpha[idx]
            sampled++
            if (a >= 0.85f) {
                coreFg++
            } else if (a in 0.15f..0.85f) {
                uncertain++
            }
            idx += stride
        }
        if (sampled <= 0) return false
        val coreFrac = coreFg.toFloat() / sampled.toFloat()
        val uncertainFrac = uncertain.toFloat() / sampled.toFloat()
        return coreFrac >= 0.04f && coreFrac <= 0.92f && uncertainFrac < 0.032f
    }

    /**
     * Projects a crop-local normalized alpha map ([cropAlpha] covering [maskCropBox]) onto a uniform
     * full-frame `[targetSize × targetSize]` float canvas so interactive `+ Add` / `− Remove` Refine
     * taps can seamlessly add or erase subjects anywhere in the photo.
     */
    fun projectCropAlphaToFullFrame(
        cropAlpha: FloatArray,
        cropWidth: Int,
        cropHeight: Int,
        maskCropBox: PersonMemoryEngine.FaceBox,
        targetSize: Int = 384
    ): FloatArray {
        val size = targetSize.coerceIn(64, 512)
        val out = FloatArray(size * size)
        if (cropWidth < 4 || cropHeight < 4 || cropAlpha.size < cropWidth * cropHeight) return out
        val bL = maskCropBox.left.coerceIn(0f, 1f)
        val bT = maskCropBox.top.coerceIn(0f, 1f)
        val bW = (maskCropBox.right - maskCropBox.left).coerceIn(0.01f, 1f)
        val bH = (maskCropBox.bottom - maskCropBox.top).coerceIn(0.01f, 1f)
        val invSize = 1f / (size - 1).coerceAtLeast(1).toFloat()
        val invBW = 1f / bW
        val invBH = 1f / bH
        for (y in 0 until size) {
            val gv = y * invSize
            val mv = (gv - bT) * invBH
            if (mv < -0.01f || mv > 1.01f) continue
            val row = y * size
            for (x in 0 until size) {
                val gu = x * invSize
                val mu = (gu - bL) * invBW
                if (mu < -0.01f || mu > 1.01f) continue
                out[row + x] = AiCreativeMath.bilinearSample(
                    map = cropAlpha,
                    mw = cropWidth,
                    mh = cropHeight,
                    u = mu.coerceIn(0f, 1f),
                    v = mv.coerceIn(0f, 1f)
                )
            }
        }
        return out
    }

    /**
     * Pure-Kotlin interactive Refine combiner (`+ Add` unions a newly tapped subject cleanly while
     * sealing tiny seams; `− Remove` softly erases the tapped object/shadow without damaging the
     * rest of the kept cutout).
     */
    fun applyInteractiveMaskRefinement(
        baseFullAlpha: FloatArray,
        deltaFullAlpha: FloatArray,
        width: Int,
        height: Int,
        addMode: Boolean
    ): FloatArray {
        val total = width * height
        if (total <= 0 || baseFullAlpha.size < total || deltaFullAlpha.size < total) {
            return baseFullAlpha.copyOf()
        }
        val out = FloatArray(total)
        if (addMode) {
            for (i in 0 until total) {
                out[i] = max(baseFullAlpha[i].coerceIn(0f, 1f), deltaFullAlpha[i].coerceIn(0f, 1f))
            }
            AiCreativeMath.fillSmallInteriorHolesInPlace(out, width, height, maxHoleFraction = 0.014f)
        } else {
            for (i in 0 until total) {
                val b = baseFullAlpha[i].coerceIn(0f, 1f)
                val eraseWeight = AiCreativeMath.smoothstep(0.18f, 0.72f, deltaFullAlpha[i].coerceIn(0f, 1f))
                out[i] = (b * (1f - eraseWeight)).coerceIn(0f, 1f)
            }
        }
        return out
    }

    /**
     * Applies a precision manual feathered brush stroke (`addMode = true` restores pixels;
     * `addMode = false` erases pixels) directly onto a full-frame `[0..1]` float alpha mask
     * along [strokePointsNorm] without mutating [baseFullAlpha].
     */
    fun applyBrushStrokeToMask(
        baseFullAlpha: FloatArray,
        width: Int,
        height: Int,
        strokePointsNorm: List<Pair<Float, Float>>,
        radiusNorm: Float,
        addMode: Boolean,
        featherFraction: Float = 0.28f
    ): FloatArray {
        val total = width * height
        if (total <= 0 || baseFullAlpha.size < total || strokePointsNorm.isEmpty()) {
            return baseFullAlpha.copyOf()
        }
        val out = baseFullAlpha.copyOf()
        val radiusPx = (radiusNorm.coerceIn(0.004f, 0.25f) * min(width, height)).coerceAtLeast(1.5f)
        val feather = featherFraction.coerceIn(0.05f, 0.75f)
        val innerR = radiusPx * (1f - feather)
        val rCeil = kotlin.math.ceil(radiusPx).toInt()
        val rSqMax = radiusPx * radiusPx

        fun stampAt(cx: Float, cy: Float) {
            val x0 = (cx - rCeil).toInt().coerceAtLeast(0)
            val x1 = (cx + rCeil).toInt().coerceAtMost(width - 1)
            val y0 = (cy - rCeil).toInt().coerceAtLeast(0)
            val y1 = (cy + rCeil).toInt().coerceAtMost(height - 1)
            for (py in y0..y1) {
                val dy = py - cy
                val dySq = dy * dy
                val row = py * width
                for (px in x0..x1) {
                    val dx = px - cx
                    val dSq = dx * dx + dySq
                    if (dSq >= rSqMax) continue
                    val dist = kotlin.math.sqrt(dSq)
                    val w = if (dist <= innerR) {
                        1f
                    } else {
                        AiCreativeMath.smoothstep(radiusPx, innerR, dist)
                    }
                    if (w <= 0f) continue
                    val idx = row + px
                    out[idx] = if (addMode) {
                        max(out[idx], w).coerceIn(0f, 1f)
                    } else {
                        (out[idx] * (1f - w)).coerceIn(0f, 1f)
                    }
                }
            }
        }

        val stepPx = (radiusPx * 0.25f).coerceAtLeast(0.75f)
        val p0 = strokePointsNorm[0]
        var prevX = p0.first.coerceIn(0f, 1f) * (width - 1).coerceAtLeast(1)
        var prevY = p0.second.coerceIn(0f, 1f) * (height - 1).coerceAtLeast(1)
        stampAt(prevX, prevY)
        for (k in 1 until strokePointsNorm.size) {
            val pk = strokePointsNorm[k]
            val curX = pk.first.coerceIn(0f, 1f) * (width - 1).coerceAtLeast(1)
            val curY = pk.second.coerceIn(0f, 1f) * (height - 1).coerceAtLeast(1)
            val segLen = hypot((curX - prevX).toDouble(), (curY - prevY).toDouble()).toFloat()
            val steps = kotlin.math.ceil((segLen / stepPx).toDouble()).toInt().coerceAtLeast(1)
            for (s in 1..steps) {
                val t = s.toFloat() / steps.toFloat()
                stampAt(prevX + (curX - prevX) * t, prevY + (curY - prevY) * t)
            }
            prevX = curX
            prevY = curY
        }
        return out
    }
}

/**
 * High-resolution **BRIA RMBG-1.4 (`QUInt8`, 42 MB)** studio background-removal matting engine:
 *  - Trained specifically for commercial Photoshop-grade cutouts of fine hair strands, clothing
 *    folds, complex shapes, pets, products, and plain-color backgrounds with cast shadows.
 *  - Runs natively on Android ONNX Runtime CPU (`QUInt8` `DynamicQuantizeLinear` + `ConvInteger`),
 *    resolving lazily from persistent `noBackupFilesDir/models/rmbg_1_4_uint8.onnx` with automatic
 *    graceful fallback when the flagship pack has not yet finished syncing.
 */
internal class StudioMattingEngine(private val context: Context) {

    data class StudioMatteResult(
        val alpha: FloatArray,
        val width: Int,
        val height: Int
    )

    private val env get() = OrtEnvironment.getEnvironment()
    private val lock = Any()
    private var session: OrtSession? = null
    private var inputName: String = "input"
    private var inputSize: Int = DEFAULT_INPUT_SIZE
    private var unavailable = false
    private var reusableWorkBmp: Bitmap? = null
    private var reusablePixels: IntArray? = null
    private var reusableChannels: FloatBuffer? = null

    val isAvailable: Boolean
        get() = !unavailable && (session != null || AiModelStorage.hasModel(context, MODEL_ASSET_NAME, MIN_MODEL_BYTES))

    val activeModelAssetName: String?
        get() = if (isAvailable) MODEL_ASSET_NAME else null

    fun onModelPackUpdated() {
        synchronized(lock) {
            unavailable = false
        }
    }

    private fun ensureSessionLocked(): OrtSession? {
        session?.let { return it }
        if (unavailable) return null
        return try {
            val file = AiModelStorage.resolveModelFile(context, MODEL_ASSET_NAME, MIN_MODEL_BYTES) ?: run {
                unavailable = true
                return null
            }
            OrtSession.SessionOptions().use { opts ->
                OnnxRuntimeSupport.configureSessionOptions(
                    opts,
                    intraOpThreads = 4,
                    minimizeMemory = true
                )
                val created = env.createSession(file.absolutePath, opts)
                val firstIn = created.inputNames.firstOrNull() ?: "input"
                inputName = firstIn
                val inInfo = created.inputInfo[firstIn]?.info as? TensorInfo
                val shape = inInfo?.shape
                // Respect fixed 1024×1024 if model is static; use crisp fast 768×768 if dynamic
                val fixedH = if (shape != null && shape.size >= 4 && shape[2] > 0L) shape[2].toInt() else -1
                val fixedW = if (shape != null && shape.size >= 4 && shape[3] > 0L) shape[3].toInt() else -1
                inputSize = if (fixedH > 0 && fixedH == fixedW) {
                    fixedH.coerceIn(320, 1024)
                } else {
                    DEFAULT_INPUT_SIZE
                }
                session = created
                Log.i(TAG, "BRIA RMBG-1.4 studio matting loaded (input=$inputName, size=${inputSize}x${inputSize})")
                created
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "RMBG-1.4 OOM loading session — falling back cleanly", oom)
            closeLocked()
            null
        } catch (e: Exception) {
            Log.w(TAG, "RMBG-1.4 unavailable — falling back cleanly", e)
            unavailable = true
            null
        }
    }

    /**
     * Runs BRIA RMBG-1.4 directly on the normalized `[cropBox]` region of [source] (or full frame
     * when `[0, 0, 1, 1]`), returning a `[0..1]` continuous studio alpha matte at native model
     * resolution (`768×768` or `1024×1024` — 9×–16× sharper than `256×256` masks!).
     */
    fun extractStudioMatteInCrop(
        source: Bitmap,
        cropBox: PersonMemoryEngine.FaceBox = PersonMemoryEngine.FaceBox(0f, 0f, 1f, 1f)
    ): StudioMatteResult? = synchronized(lock) {
        if (source.width < 32 || source.height < 32 || !cropBox.isValidBox) return null
        val ort = ensureSessionLocked() ?: return null
        val sz = inputSize
        return try {
            val cL = (cropBox.left * source.width).toInt().coerceIn(0, source.width - 2)
            val cT = (cropBox.top * source.height).toInt().coerceIn(0, source.height - 2)
            val cR = (cropBox.right * source.width).toInt().coerceIn(cL + 2, source.width)
            val cB = (cropBox.bottom * source.height).toInt().coerceIn(cT + 2, source.height)

            val workBmp = reusableWorkBmp?.takeIf { !it.isRecycled && it.width == sz && it.height == sz }
                ?: Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888).also {
                    reusableWorkBmp?.recycle()
                    reusableWorkBmp = it
                }
            if (source.hasAlpha()) workBmp.eraseColor(Color.BLACK)
            Canvas(workBmp).drawBitmap(
                source,
                Rect(cL, cT, cR, cB),
                Rect(0, 0, sz, sz),
                Paint(Paint.FILTER_BITMAP_FLAG)
            )
            val plane = sz * sz
            val pixels = reusablePixels?.takeIf { it.size == plane }
                ?: IntArray(plane).also { reusablePixels = it }
            workBmp.getPixels(pixels, 0, sz, 0, 0, sz, sz)

            val buf = reusableChannels?.takeIf { it.capacity() == plane * 3 }
                ?: ByteBuffer.allocateDirect(plane * 3 * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()
                    .also { reusableChannels = it }
            val inv255 = 1f / 255f
            for (i in 0 until plane) {
                val px = pixels[i]
                buf.put(i, ((px ushr 16) and 0xFF) * inv255 - 0.5f)
                buf.put(i + plane, ((px ushr 8) and 0xFF) * inv255 - 0.5f)
                buf.put(i + 2 * plane, (px and 0xFF) * inv255 - 0.5f)
            }
            buf.rewind()

            OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, sz.toLong(), sz.toLong())).use { tensor ->
                ort.run(mapOf(inputName to tensor)).use { result ->
                    val firstTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                    val shape = firstTensor.info.shape
                    val outH = if (shape.size >= 4) shape[2].toInt().coerceAtLeast(1) else sz
                    val outW = if (shape.size >= 4) shape[3].toInt().coerceAtLeast(1) else sz
                    val fb = firstTensor.floatBuffer
                    val expected = outW * outH
                    if (fb.remaining() < expected) return null
                    val arr = FloatArray(expected)
                    fb.get(arr)
                    if (!StudioMattingMath.normalizeRmbgOutputInPlace(arr)) return null
                    StudioMatteResult(alpha = arr, width = outW, height = outH)
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "RMBG-1.4 inference OOM — releasing session", oom)
            closeLocked()
            null
        } catch (e: Exception) {
            Log.w(TAG, "RMBG-1.4 inference error", e)
            null
        }
    }

    fun close() {
        synchronized(lock) {
            closeLocked()
        }
    }

    private fun closeLocked() {
        runCatching { session?.close() }
        session = null
        reusableWorkBmp?.recycle()
        reusableWorkBmp = null
        reusablePixels = null
        reusableChannels = null
    }

    companion object {
        private const val TAG = "StudioMattingEngine"
        const val MODEL_ASSET_NAME = "rmbg_1_4_uint8.onnx"
        private const val MIN_MODEL_BYTES = 35_000_000L
        private const val DEFAULT_INPUT_SIZE = 768
    }
}
