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
        neighborBoxesInCrop: List<PersonMemoryEngine.FaceBox> = emptyList()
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

        // Upsample EdgeSAM instance alpha onto RMBG's high-resolution grid for pixel-aligned analysis
        val instOnRmbg = FloatArray(total)
        val invW = 1f / (rmbgWidth - 1).coerceAtLeast(1).toFloat()
        val invH = 1f / (rmbgHeight - 1).coerceAtLeast(1).toFloat()
        var rmbgFg = 0
        var instFg = 0
        var interFg = 0
        for (y in 0 until rmbgHeight) {
            val v = y * invH
            val row = y * rmbgWidth
            for (x in 0 until rmbgWidth) {
                val iv = AiCreativeMath.bilinearSample(
                    map = instanceAlpha,
                    mw = instanceWidth,
                    mh = instanceHeight,
                    u = x * invW,
                    v = v
                )
                val idx = row + x
                instOnRmbg[idx] = iv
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
        val isCleanSingleSubject = !neighborSpill && (
            (iou >= 0.58f && rmbgToInstRatio in 0.55f..1.65f) ||
                (neighborBoxesInCrop.isEmpty() && instCoverageByRmbg >= 0.72f && rmbgToInstRatio in 0.55f..2.10f)
            )

        if (isCleanSingleSubject) {
            val out = rmbgIsolated
            // Gently protect solid high-confidence EdgeSAM parts (e.g. a held accessory or thin strap
            // touching the subject) ONLY when inside a tight corridor & not a flat background leak.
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
            AiCreativeMath.fillSmallInteriorHolesInPlace(out, rmbgWidth, rmbgHeight, maxHoleFraction = 0.014f)
            return FusedStudioAlpha(out, rmbgWidth, rmbgHeight, usedHighResStudioMatte = true)
        }

        // Case 2: Multi-object / touching-people scene — EdgeSAM separates the held instance from
        // touching neighbors, while RMBG-1.4 gives razor-sharp studio hair/clothes edges & shears
        // off plain-color background shadows cleanly!
        // Build a generous soft envelope around EdgeSAM's selected instance (`dilate ~4.5%`) so
        // wispy hair strands & forgotten outer clothing edges right next to EdgeSAM come straight
        // from RMBG-1.4, while neighboring people further away stay strictly suppressed!
        val envRadius = (min(rmbgWidth, rmbgHeight) * 0.042f).roundToInt().coerceIn(8, 28)
        val instBinary = IntArray(total) { i -> if (instOnRmbg[i] >= 0.45f) 255 else 0 }
        val dilatedEnv = AiCreativeMath.dilateAlphaMask(instBinary, rmbgWidth, rmbgHeight, envRadius)
        val envFloat = FloatArray(total) { i -> dilatedEnv[i] / 255f }
        AiCreativeMath.smoothFloatGaussianInPlace(envFloat, rmbgWidth, rmbgHeight, radius = max(3, envRadius / 3), passes = 1)

        // Carve smooth neighbor exclusion zones ONLY where a neighbor exists AND EdgeSAM said bg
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
                        if (instOnRmbg[idx] < 0.30f) {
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
            val env = envFloat[i]
            // Along background boundaries (where RMBG says background < 0.15), shear off SAM's
            // shadow/background bleed decisively! Inside the selected instance envelope, use
            // RMBG's razor-sharp continuous studio alpha gated by the smooth instance envelope!
            val instanceGatedRmbg = r * env
            // Where both models strongly agree it's solid interior, stay 1.0 solid; where RMBG
            // says crisp outer background (r < 0.08), veto SAM's plain-color shadow bleed cleanly.
            val shadowClean = if (r < 0.12f && s < 0.88f) {
                r * 0.5f
            } else if (s >= 0.78f && r >= 0.65f) {
                max(r, s)
            } else {
                instanceGatedRmbg
            }
            fused[i] = shadowClean.coerceIn(0f, 1f)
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

        // Gently boost borderline hair/clothes boundary pixels (where target is partially hesitant
        // 0.12..0.75 while Selfie Multiclass is super confident >= 0.78!)
        for (y in 0 until height) {
            val v = y * invH
            val row = y * width
            for (x in 0 until width) {
                val idx = row + x
                val t = target[idx]
                if (t !in 0.12f..0.80f) continue
                val g = guardMask?.get(idx) ?: 1f
                if (g < 0.45f) continue
                val hVal = AiCreativeMath.bilinearSample(humanAlpha, humanWidth, humanHeight, x * invW, v)
                if (hVal >= 0.76f) {
                    val lifted = t + (hVal - t) * 0.45f * g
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
