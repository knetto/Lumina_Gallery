package com.luminagallery.drive

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.BlazeFaceFullRangeDecoder
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry
import com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * 5,200-Scenario Red-Team & Adversarial Mega Audit Suite covering the entire AI recognition stack:
 *  - Suite M1 (600): 360° Procrustes Similarity Alignment & Eye Ordering across every degree/scale/swap
 *  - Suite M2 (500): BlazeFace Full-Range 2,304-Anchor Decoder, Extreme Aspect Ratios & Multi-Face NMS
 *  - Suite M3 (600): 512-D ArcFace Multi-Person Clustering, Siblings/Twins, Negative Repulsion & Consolidation
 *  - Suite M4 (600): Adversarial Inanimate Pareidolia Red-Team (Billboards, Neon, Toys, Stencils, Animals)
 *  - Suite M5 (600): Real-Pixel Quality, Bokeh, Horizontal & Vertical 1D Motion Smear & Diverse Skin Tones
 *  - Suite M6 (500): Horizontal/Lying-Down Head-Tile Rescue, Multi-Orientation Groups & Crowd Salience
 *  - Suite M7 (600): Multi-Species Pet Masked LAB/Spatial Embeddings, Multi-Pet Assignment & Rim Trimming
 *  - Suite M8 (400): Durable Person Memory Reconciliation, Duplicate Identity Convergence & Contour Codec
 *  - Suite M9 (400): Viewer Overlay Hit-Testing, Corner Drag/Resize, Sideways Masks & 2..10 Pill Packing
 *  - Suite M10 (400): Video Sampling, Thermal Pacing, Age-Band Classification & Cover Avatar Tournaments
 */
class AiRecognitionFiveThousandMegaAuditTest {

    // ─── Shared Deterministic Synthetic Helpers ───────────────────────────────────────

    private fun packRgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r.coerceIn(0, 255)) shl 16) or ((g.coerceIn(0, 255)) shl 8) or (b.coerceIn(0, 255))

    private fun randomUnitVector(dim: Int, rng: Random): FloatArray {
        val v = FloatArray(dim) { (rng.nextDouble() * 2.0 - 1.0).toFloat() }
        return FaceClusteringEngine.l2Normalize(v)
    }

    /** Perturbs a unit identity vector [base] with controlled angular jitter so cosine ~ [targetCos]. */
    private fun perturbUnitVector(base: FloatArray, targetCos: Float, rng: Random): FloatArray {
        val c = targetCos.coerceIn(-0.99f, 0.9999f)
        val rawNoise = FloatArray(base.size) { (rng.nextDouble() * 2.0 - 1.0).toFloat() }
        // Gram-Schmidt orthogonalize noise against base so exact cosine == targetCos!
        val dot = FaceClusteringEngine.cosineSimilarity(base, FaceClusteringEngine.l2Normalize(rawNoise))
        val normNoise = FaceClusteringEngine.l2Normalize(rawNoise)
        val orth = FloatArray(base.size) { idx -> normNoise[idx] - dot * base[idx] }
        val unitOrth = FaceClusteringEngine.l2Normalize(orth)
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        return FaceClusteringEngine.l2Normalize(FloatArray(base.size) { idx -> base[idx] * c + unitOrth[idx] * s })
    }

    private data class PixelQuality(
        val sharpness: Float,
        val contrast: Float,
        val edgeAcuity: Float,
        val minAxisEdge: Float,
        val maxAxisEdge: Float
    )

    private fun measureVisualQuality(pixels: IntArray, w: Int, h: Int): PixelQuality {
        val n = w * h
        val luma = FloatArray(n)
        var lSum = 0.0
        var lSq = 0.0
        for (i in 0 until n) {
            val px = pixels[i]
            val y = 0.299f * ((px ushr 16) and 0xFF) + 0.587f * ((px ushr 8) and 0xFF) + 0.114f * (px and 0xFF)
            luma[i] = y
            lSum += y
            lSq += y * y
        }
        val lMean = lSum / n
        val contrast = sqrt((lSq / n - lMean * lMean).coerceAtLeast(0.0)).toFloat()
        val ic = (w - 2) * (h - 2)
        val sobel = FloatArray(ic)
        val gxArr = FloatArray(ic)
        val gyArr = FloatArray(ic)
        var lapSum = 0.0
        var lapSq = 0.0
        var k = 0
        for (y in 1 until h - 1) {
            val row = y * w
            val prev = row - w
            val next = row + w
            for (x in 1 until w - 1) {
                val lap = -4f * luma[row + x] + luma[row + x - 1] + luma[row + x + 1] + luma[prev + x] + luma[next + x]
                lapSum += lap
                lapSq += lap * lap
                val gx = (luma[prev + x + 1] + 2f * luma[row + x + 1] + luma[next + x + 1]) -
                    (luma[prev + x - 1] + 2f * luma[row + x - 1] + luma[next + x - 1])
                val gy = (luma[next + x - 1] + 2f * luma[next + x] + luma[next + x + 1]) -
                    (luma[prev + x - 1] + 2f * luma[prev + x] + luma[prev + x + 1])
                sobel[k] = hypot(gx.toDouble(), gy.toDouble()).toFloat() * 0.25f
                gxArr[k] = abs(gx) * 0.25f
                gyArr[k] = abs(gy) * 0.25f
                k++
            }
        }
        val lapMean = lapSum / k
        val sharp = sqrt((lapSq / k - lapMean * lapMean).coerceAtLeast(0.0)).toFloat()
        sobel.sort(); gxArr.sort(); gyArr.sort()
        val p90 = ((k - 1) * 0.90f).toInt().coerceIn(0, k - 1)
        return PixelQuality(sharp, contrast, sobel[p90], min(gxArr[p90], gyArr[p90]), max(gxArr[p90], gyArr[p90]))
    }

    private fun renderPhotographicFace(
        w: Int = 48,
        h: Int = 48,
        skinBase: Int = 175,
        hairDark: Int = 36,
        bgColor: Int = 96,
        headbandContrast: Boolean = false,
        warmTint: Float = 1.0f
    ): IntArray {
        val px = IntArray(w * h)
        val cx = w * 0.5f
        val cy = h * 0.52f
        for (y in 0 until h) {
            for (x in 0 until w) {
                val nx = (x - cx) / (w * 0.36f)
                val ny = (y - cy) / (h * 0.42f)
                val r2 = nx * nx + ny * ny
                var r: Float; var g: Float; var b: Float
                if (r2 <= 1.0f) {
                    val shade = (1f - 0.28f * r2 - 0.12f * nx).coerceIn(0.54f, 1.08f)
                    r = skinBase * shade * warmTint
                    g = skinBase * 0.84f * shade
                    b = skinBase * 0.72f * shade / warmTint
                    val inLeftBrow = x in (w * 0.26f).toInt()..(w * 0.42f).toInt() && y in (h * 0.31f).toInt()..(h * 0.34f).toInt()
                    val inRightBrow = x in (w * 0.58f).toInt()..(w * 0.74f).toInt() && y in (h * 0.31f).toInt()..(h * 0.34f).toInt()
                    val leDist = hypot((x - w * 0.34f).toDouble(), (y - h * 0.41f).toDouble()).toFloat()
                    val reDist = hypot((x - w * 0.66f).toDouble(), (y - h * 0.41f).toDouble()).toFloat()
                    val noseShadow = abs(x - cx) <= 1.6f && y in (h * 0.46f).toInt()..(h * 0.60f).toInt()
                    val inMouth = x in (w * 0.36f).toInt()..(w * 0.64f).toInt() && y in (h * 0.68f).toInt()..(h * 0.73f).toInt()
                    when {
                        leDist <= 2.1f || reDist <= 2.1f -> { r = 24f; g = 22f; b = 20f }
                        leDist <= 3.6f || reDist <= 3.6f -> {
                            val sc = min(232f, skinBase * 1.16f + 26f)
                            r = sc; g = sc * 0.98f; b = sc * 0.96f
                        }
                        inLeftBrow || inRightBrow -> { r = hairDark + 8f; g = hairDark + 4f; b = hairDark.toFloat() }
                        inMouth -> { r = skinBase * 0.78f; g = skinBase * 0.44f; b = skinBase * 0.44f }
                        noseShadow -> { r *= 0.84f; g *= 0.82f; b *= 0.80f }
                    }
                    if (headbandContrast && y < h * 0.26f) {
                        r = 22f; g = 22f; b = 24f
                    }
                } else {
                    val isHairTop = y < h * 0.55f && r2 <= 1.75f
                    val grad = (0.82f + 0.34f * (x.toFloat() / w) + 0.12f * (y.toFloat() / h)).coerceIn(0.74f, 1.26f)
                    if (isHairTop) {
                        r = hairDark * grad; g = hairDark * 0.88f * grad; b = hairDark * 0.78f * grad
                    } else {
                        r = bgColor * grad; g = bgColor * 1.02f * grad; b = bgColor * 0.96f * grad
                    }
                }
                px[y * w + x] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
            }
        }
        return px
    }

    private fun gaussianBlurRgb(src: IntArray, w: Int, h: Int, sigma: Float): IntArray {
        val radius = max(1, (sigma * 2.5f).roundToInt())
        val kernel = FloatArray(radius * 2 + 1)
        var kSum = 0f
        for (i in -radius..radius) {
            val v = exp((-(i * i) / (2.0 * sigma * sigma))).toFloat()
            kernel[i + radius] = v; kSum += v
        }
        for (i in kernel.indices) kernel[i] /= kSum
        val tmp = IntArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var r = 0f; var g = 0f; var b = 0f
                for (d in -radius..radius) {
                    val p = src[row + (x + d).coerceIn(0, w - 1)]
                    val wt = kernel[d + radius]
                    r += ((p ushr 16) and 0xFF) * wt; g += ((p ushr 8) and 0xFF) * wt; b += (p and 0xFF) * wt
                }
                tmp[row + x] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
            }
        }
        val out = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var r = 0f; var g = 0f; var b = 0f
                for (d in -radius..radius) {
                    val p = tmp[(y + d).coerceIn(0, h - 1) * w + x]
                    val wt = kernel[d + radius]
                    r += ((p ushr 16) and 0xFF) * wt; g += ((p ushr 8) and 0xFF) * wt; b += (p and 0xFF) * wt
                }
                out[y * w + x] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
            }
        }
        return out
    }

    private fun motionBlurRgb(src: IntArray, w: Int, h: Int, length: Int, vertical: Boolean): IntArray {
        val half = max(1, length / 2)
        val out = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var r = 0; var g = 0; var b = 0; var cnt = 0
                for (d in -half..half) {
                    val sx = if (vertical) x else (x + d).coerceIn(0, w - 1)
                    val sy = if (vertical) (y + d).coerceIn(0, h - 1) else y
                    val p = src[sy * w + sx]
                    r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF
                    cnt++
                }
                out[y * w + x] = packRgb(r / cnt, g / cnt, b / cnt)
            }
        }
        return out
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M1 (600 scenarios): 360° Procrustes Similarity Alignment & Eye Ordering
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite1_600Procrustes360AlignmentEyeOrderingAndRollRecoveryScenarios() {
        var executed = 0
        val rng = Random(5101)
        val canonPts = listOf(
            FaceClusteringEngine.CANONICAL_112_LEFT_EYE,
            FaceClusteringEngine.CANONICAL_112_RIGHT_EYE,
            FaceClusteringEngine.CANONICAL_112_NOSE,
            FaceClusteringEngine.CANONICAL_112_MOUTH_LEFT,
            FaceClusteringEngine.CANONICAL_112_MOUTH_RIGHT
        )

        // M1A: 360 full-degree sweeps (0°..359° every 1°!) with random scale, translation, & swapped eye labels
        for (deg in 0 until 360) {
            val scale = 0.45f + (deg % 15) * 0.18f // 0.45x .. 2.97x
            val tx = 120f + rng.nextFloat() * 1400f
            val ty = 120f + rng.nextFloat() * 1400f
            val rad = Math.toRadians(deg.toDouble())
            val cosA = cos(rad).toFloat()
            val sinA = sin(rad).toFloat()
            fun fwd(p: FaceClusteringEngine.Point2D): FaceClusteringEngine.Point2D {
                val dx = (p.x - 56f) * scale
                val dy = (p.y - 56f) * scale
                return FaceClusteringEngine.Point2D(tx + dx * cosA - dy * sinA, ty + dx * sinA + dy * cosA)
            }
            val src = canonPts.map(::fwd)
            val swapEyes = (deg % 2 == 1)
            val pairs = FaceClusteringEngine.buildCanonicalAlignmentPointPairs(
                eyeA = if (swapEyes) src[1] else src[0],
                eyeB = if (swapEyes) src[0] else src[1],
                nose = src[2],
                mouthLeft = if (swapEyes) src[4] else src[3],
                mouthRight = if (swapEyes) src[3] else src[4],
                mouthBottom = null
            )
            assertNotNull("Alignment pairs at $deg° must succeed", pairs)
            val tf = FaceClusteringEngine.solveSimilarityTransform(pairs!!.srcPoints, pairs.dstPoints, outputSize = 112)
            assertNotNull("Similarity transform at $deg° must solve cleanly", tf)
            for (k in pairs.srcPoints.indices) {
                val mapped = tf!!.map(pairs.srcPoints[k])
                val err = hypot((mapped.x - pairs.dstPoints[k].x).toDouble(), (mapped.y - pairs.dstPoints[k].y).toDouble()).toFloat()
                assertTrue("Reprojection error at $deg° landmark $k must be < 0.35px (was $err)", err < 0.35f)
            }
            // Verify roll angle matches deg normalized into (-180..180]
            val expectedRoll = if (deg > 180) deg - 360f else deg.toFloat()
            val gotRoll = FaceClusteringEngine.computeUprightEyeRollDegrees(
                eyeA = if (swapEyes) src[1] else src[0],
                eyeB = if (swapEyes) src[0] else src[1],
                nose = src[2],
                mouth = FaceClusteringEngine.Point2D((src[3].x + src[4].x) * 0.5f, (src[3].y + src[4].y) * 0.5f),
                maxAbsDegrees = 180f
            )
            val angDiff = abs(((gotRoll - expectedRoll + 540f) % 360f) - 180f)
            assertTrue("Roll recovery at $deg° must be within 1° (got=$gotRoll, exp=$expectedRoll)", angDiff < 1.0f)
            executed++
        }

        // M1B: 240 Partial-Landmark 3-Point & Edge-Cropped Single-Eye Selfie Procrustes Alignments (0°..359°)
        for (i in 0 until 240) {
            val deg = (i * 1.5f)
            val scale = 0.6f + (i % 10) * 0.25f
            val rad = Math.toRadians(deg.toDouble())
            val cosA = cos(rad).toFloat(); val sinA = sin(rad).toFloat()
            fun fwd(p: FaceClusteringEngine.Point2D) = FaceClusteringEngine.Point2D(
                500f + ((p.x - 56f) * cosA - (p.y - 56f) * sinA) * scale,
                500f + ((p.x - 56f) * sinA + (p.y - 56f) * cosA) * scale
            )
            val le = fwd(canonPts[0]); val re = fwd(canonPts[1]); val nose = fwd(canonPts[2])
            val mouthCenter = fwd(FaceClusteringEngine.Point2D(56f, (canonPts[3].y + canonPts[4].y) * 0.5f))
            val mode = i % 3
            val pairs = when (mode) {
                0 -> FaceClusteringEngine.buildCanonicalAlignmentPointPairs(le, null, nose, null, null, mouthCenter) // left eye only
                1 -> FaceClusteringEngine.buildCanonicalAlignmentPointPairs(null, re, nose, null, null, mouthCenter) // right eye only
                else -> FaceClusteringEngine.buildCanonicalAlignmentPointPairs(le, re, nose, null, null, mouthCenter) // 2 eyes + nose + bottom mouth
            }
            assertNotNull("Partial-landmark alignment #$i (mode=$mode, deg=$deg°) must succeed", pairs)
            val tf = FaceClusteringEngine.solveSimilarityTransform(pairs!!.srcPoints, pairs.dstPoints, outputSize = 112)
            assertNotNull("Similarity transform #$i must solve", tf)
            for (k in pairs.srcPoints.indices) {
                val mapped = tf!!.map(pairs.srcPoints[k])
                val err = hypot((mapped.x - pairs.dstPoints[k].x).toDouble(), (mapped.y - pairs.dstPoints[k].y).toDouble()).toFloat()
                assertTrue("Partial reprojection #$i err=$err must be < 0.6px", err < 0.6f)
            }
            executed++
        }

        assertEquals(600, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M2 (500 scenarios): BlazeFace Full-Range 2,304-Anchor Decoder & Extreme Ratios
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite2_500BlazeFaceFullRangeDecoderExtremeAspectsAndMultiFaceNms() {
        var executed = 0
        val rng = Random(5202)
        val anchors = BlazeFaceFullRangeDecoder.generateAnchorCenters()
        assertEquals(2304 * 2, anchors.size)

        val aspectSizes = listOf(
            3440 to 1440, // 21:9 ultra-wide panorama
            1080 to 2520, // 9:21 tall phone screenshot
            4032 to 3024, // 4:3 standard landscape
            3024 to 4032, // 3:4 standard portrait
            1920 to 1080, // 16:9 HD video
            1080 to 1920, // 9:16 vertical reel
            1200 to 1200, // 1:1 square
            240 to 320    // tiny low-res thumbnail
        )

        // M2A: 250 Multi-face anchor decoding + weighted NMS across all extreme aspect ratios
        for (i in 0 until 250) {
            val (srcW, srcH) = aspectSizes[i % aspectSizes.size]
            val lb = BlazeFaceFullRangeDecoder.computeLetterbox(srcW, srcH)
            assertTrue("Letterbox draw bounds must stay inside 192x192", lb.drawLeft >= 0f && lb.drawTop >= 0f && lb.drawLeft + lb.drawWidth <= 192.05f && lb.drawTop + lb.drawHeight <= 192.05f)

            val numFaces = 1 + (i % 5) // 1..5 distinct faces
            val regs = Array(2304) { FloatArray(16) }
            val sc = Array(2304) { floatArrayOf(-12f) }

            val normPadX = lb.drawLeft / 192f
            val normPadY = lb.drawTop / 192f
            val normDrawW = lb.drawWidth / 192f
            val normDrawH = lb.drawHeight / 192f

            val expectedCenters = ArrayList<Pair<Float, Float>>(numFaces)
            for (f in 0 until numFaces) {
                val nx = (0.14f + f * (0.72f / max(1, numFaces - 1).coerceAtLeast(1))).coerceIn(0.14f, 0.86f)
                val ny = (0.28f + (f % 2) * 0.36f).coerceIn(0.20f, 0.80f)
                val tx = normPadX + nx * normDrawW
                val ty = normPadY + ny * normDrawH
                expectedCenters.add(nx * srcW to ny * srcH)

                // Find 3 nearest anchors to simulate real multi-anchor firing -> weighted NMS must collapse to 1 face!
                val nearest = (0 until 2304).sortedBy { a ->
                    val dx = anchors[a * 2] - tx; val dy = anchors[a * 2 + 1] - ty
                    dx * dx + dy * dy
                }.take(3)
                for ((rank, aIdx) in nearest.withIndex()) {
                    val ax = anchors[aIdx * 2]; val ay = anchors[aIdx * 2 + 1]
                    val prob = 0.92f - rank * 0.04f
                    sc[aIdx][0] = ln((prob / (1f - prob)).toDouble()).toFloat()
                    val bw = 20f; val bh = 22f
                    val jitter = (rank - 1) * 0.4f
                    regs[aIdx][0] = (tx - ax) * 192f + jitter
                    regs[aIdx][1] = (ty - ay) * 192f + jitter
                    regs[aIdx][2] = bw; regs[aIdx][3] = bh
                    // 6 keypoints relative to anchor (rightEye, leftEye, nose, mouth, rightEar, leftEar)
                    val cxRel = regs[aIdx][0]; val cyRel = regs[aIdx][1]
                    regs[aIdx][4] = cxRel - 4f; regs[aIdx][5] = cyRel - 3f
                    regs[aIdx][6] = cxRel + 4f; regs[aIdx][7] = cyRel - 3f
                    regs[aIdx][8] = cxRel;      regs[aIdx][9] = cyRel + 1f
                    regs[aIdx][10] = cxRel;     regs[aIdx][11] = cyRel + 6f
                    regs[aIdx][12] = cxRel - 9f; regs[aIdx][13] = cyRel
                    regs[aIdx][14] = cxRel + 9f; regs[aIdx][15] = cyRel
                }
            }

            val decoded = BlazeFaceFullRangeDecoder.decodeDetections(regs, sc, srcW, srcH, minScore = 0.55f)
            assertEquals("Aspect ${srcW}x${srcH} #$i with $numFaces faces (3 anchors each) must NMS-collapse cleanly to $numFaces", numFaces, decoded.size)
            for (d in decoded) {
                assertTrue("Decoded box inside bounds", d.left >= 0f && d.top >= 0f && d.right <= srcW + 0.1f && d.bottom <= srcH + 0.1f)
                assertTrue("Frontal yaw near 0° (was ${d.estimatedEulerY})", abs(d.estimatedEulerY) < 8f)
                assertTrue("Upright roll near 0° (was ${d.estimatedEulerZ})", abs(d.estimatedEulerZ) < 12f)
            }
            executed++
        }

        // M2B: 250 Roll-Invariant Yaw Estimation Tests across 360° roll + yaw asymmetries (-1..+1)
        for (i in 0 until 250) {
            val rollDeg = (i * 37) % 360
            val yawFrac = ((i % 11) - 5) / 5.5f // -0.91 .. +0.91
            val rad = Math.toRadians(rollDeg.toDouble())
            val cosA = cos(rad).toFloat(); val sinA = sin(rad).toFloat()
            fun rot(lx: Float, ly: Float) = FaceClusteringEngine.Point2D(
                400f + lx * cosA - ly * sinA,
                400f + lx * sinA + ly * cosA
            )
            val earL = rot(-45f, 0f); val earR = rot(45f, 0f)
            val eyeL = rot(-20f, -15f); val eyeR = rot(20f, -15f)
            val nose = rot(45f * yawFrac, 5f)
            val estYaw = BlazeFaceFullRangeDecoder.estimateYawDegrees(eyeL, eyeR, nose, earL, earR)
            val expectedAbsYaw = abs(yawFrac) * 58f
            assertTrue(
                "Roll-invariant |yaw| at roll=$rollDeg° asym=$yawFrac must match $expectedAbsYaw° (got ${abs(estYaw)}°)",
                abs(abs(estYaw) - expectedAbsYaw) < 2.5f
            )
            executed++
        }

        assertEquals(500, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M3 (600 scenarios): 512-D ArcFace Clustering, Twins, Negative Repulsion,
    // Outfit Conflicts, Auto-Consolidation, & Outlier Self-Healing!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite3_600ArcFace512ClusteringTwinsRepulsionOutfitConflictAndConsolidation() {
        var executed = 0
        val rng = Random(5303)
        val dim = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM

        // Build 12 distinct people + 1 pair of close siblings (cos ~ 0.44)
        val identities = MutableList(12) { randomUnitVector(dim, rng) }
        val twinBase = identities[0]
        val twinSibling = perturbUnitVector(twinBase, targetCos = 0.43f, rng = rng)
        identities[1] = twinSibling

        val baseClusters = identities.mapIndexed { idx, vec ->
            val protos = List(3) { p ->
                FaceClusteringEngine.FacePrototype(
                    embedding = perturbUnitVector(vec, 0.86f - p * 0.03f, rng),
                    ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                    minEpochMs = 1_700_000_000_000L,
                    maxEpochMs = 1_720_000_000_000L,
                    sampleCount = 4
                )
            }
            FaceClusteringEngine.ClusterCandidate(
                personId = "person_$idx",
                centroid = vec,
                sampleCount = 12,
                isNamed = idx < 6,
                photoIds = setOf("seed_photo_$idx"),
                entityKind = PersonClusterEntity.KIND_HUMAN,
                exemplarEmbeddings = protos.map { it.embedding },
                prototypes = protos
            )
        }

        // M3A: 200 Multi-Person Group Photos (3..7 people per photo, including siblings in matching uniforms!)
        //      -> 100% correct 1-to-1 identity assignment, ZERO duplicate personId in any photo!
        for (i in 0 until 200) {
            val groupSize = 3 + (i % 5) // 3..7
            val picked = (0 until 12).shuffled(rng).take(groupSize)
            val sharedUniform = randomUnitVector(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, rng)
            val photoFaces = picked.mapIndexed { fIdx, personIdx ->
                val jitterCos = 0.64f + rng.nextFloat() * 0.22f // realistic pose/smile/lighting variance
                FaceClusteringEngine.PhotoFaceForAssignment(
                    faceIndex = fIdx,
                    embedding = perturbUnitVector(identities[personIdx], jitterCos, rng),
                    qualityScore = 0.65f + (fIdx % 3) * 0.1f,
                    photoEpochMs = 1_725_000_000_000L + i * 60_000L,
                    context = FaceClusteringEngine.PhotoMatchContext(
                        photoEpochMs = 1_725_000_000_000L + i * 60_000L,
                        torsoDescriptor = if (i % 3 == 0) sharedUniform else null
                    )
                )
            }
            val assigned = FaceClusteringEngine.assignPhotoFacesToClusters(photoFaces, baseClusters)
            assertEquals("Group photo #$i: all $groupSize faces must match cleanly", groupSize, assigned.size)
            val assignedIds = assigned.values.map { it.personId }
            assertEquals("Group photo #$i must NEVER assign two faces to the same person!", groupSize, assignedIds.toSet().size)
            for ((fIdx, personIdx) in picked.withIndex()) {
                assertEquals("Group photo #$i face $fIdx must match person_$personIdx", "person_$personIdx", assigned[fIdx]?.personId)
            }
            executed++
        }

        // M3B: 100 Negative Prototype Repulsion Tests (user split/rejected a lookalike -> hard veto blocks re-attach!)
        for (i in 0 until 100) {
            val ownerVec = randomUnitVector(dim, rng)
            val lookalikeVec = perturbUnitVector(ownerVec, 0.56f, rng) // above normal match threshold!
            val negQuery = perturbUnitVector(lookalikeVec, 0.90f, rng) // same lookalike again
            val trueQuery = perturbUnitVector(ownerVec, 0.78f, rng)    // real owner

            val negCluster = FaceClusteringEngine.ClusterCandidate(
                personId = "p_owner_$i",
                centroid = ownerVec,
                sampleCount = 10,
                isNamed = true,
                negativePrototypes = listOf(lookalikeVec),
                prototypes = listOf(FaceClusteringEngine.FacePrototype(ownerVec, sampleCount = 10))
            )
            val blocked = FaceClusteringEngine.findBestMatchingCluster(negQuery, listOf(negCluster))
            assertNull("Rejected lookalike #$i MUST be hard-vetoed by negative prototype bank!", blocked)

            val allowed = FaceClusteringEngine.findBestMatchingCluster(trueQuery, listOf(negCluster))
            assertEquals("True owner #$i must still match cleanly despite negative prototype bank", "p_owner_$i", allowed?.personId)
            executed++
        }

        // M3C: 150 Auto-Consolidation Tests (75 split same-person reunions + 75 co-occurring sibling/twin firewalls!)
        for (i in 0 until 75) {
            val trueId = randomUnitVector(dim, rng)
            val exA = List(4) { perturbUnitVector(trueId, 0.80f + rng.nextFloat() * 0.12f, rng) }
            val exB = List(3) { perturbUnitVector(trueId, 0.78f + rng.nextFloat() * 0.12f, rng) }
            val cA = FaceClusteringEngine.ClusterCandidate(
                personId = "splitA_$i", centroid = FaceClusteringEngine.averageNormalizedEmbeddings(exA),
                sampleCount = 8, isNamed = true, photoIds = setOf("pa_1", "pa_2"), exemplarEmbeddings = exA
            )
            val cB = FaceClusteringEngine.ClusterCandidate(
                personId = "splitB_$i", centroid = FaceClusteringEngine.averageNormalizedEmbeddings(exB),
                sampleCount = 3, isNamed = false, photoIds = setOf("pb_1", "pb_2"), exemplarEmbeddings = exB
            )
            val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(cA, cB))
            assertEquals("Legitimate split cluster #$i must auto-consolidate into named target", 1, merges.size)
            assertEquals("splitA_$i", merges[0].targetPersonId)
            assertEquals("splitB_$i", merges[0].sourcePersonId)
            executed++
        }
        for (i in 0 until 75) {
            val baseA = randomUnitVector(dim, rng)
            val baseB = perturbUnitVector(baseA, 0.62f, rng) // very close lookalike twin!
            val sharedPhoto = "shared_twin_photo_$i"
            val cA = FaceClusteringEngine.ClusterCandidate(
                personId = "twinA_$i", centroid = baseA, sampleCount = 6, isNamed = false,
                photoIds = setOf(sharedPhoto, "onlyA_$i"), exemplarEmbeddings = listOf(baseA)
            )
            val cB = FaceClusteringEngine.ClusterCandidate(
                personId = "twinB_$i", centroid = baseB, sampleCount = 5, isNamed = false,
                photoIds = setOf(sharedPhoto, "onlyB_$i"), exemplarEmbeddings = listOf(baseB)
            )
            // Even with high similarity (0.62), appearing together in the SAME photo MUST forbid auto-consolidation!
            val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(cA, cB))
            assertTrue("Co-occurring twins #$i in same photo must NEVER auto-merge!", merges.isEmpty())
            executed++
        }

        // M3D: 150 Self-Healing Outlier Detection + Multi-Photo Sub-Group Protection (cosplay/baby stays protected!)
        for (i in 0 until 150) {
            val mainVec = randomUnitVector(dim, rng)
            val intruderVec = randomUnitVector(dim, rng) // orthogonal stranger (~0.0 cos)
            val cosplayVec = perturbUnitVector(mainVec, 0.25f, rng) // heavy makeup/cosplay pair that supports EACH OTHER!
            val faces = mutableListOf<Pair<String, FloatArray>>()
            repeat(6) { k -> faces.add("main_$k" to perturbUnitVector(mainVec, 0.80f, rng)) }
            faces.add("stranger_outlier" to intruderVec)
            if (i % 2 == 0) {
                // Pair of linked cosplay/baby photos -> mutually support each other (bestPeerSim > 0.70) so NOT ejected!
                faces.add("cosplay_1" to cosplayVec)
                faces.add("cosplay_2" to perturbUnitVector(cosplayVec, 0.82f, rng))
            }
            val outliers = FaceClusteringEngine.findOutlierFaceIds(faces)
            assertTrue("True stranger outlier #$i must be detected", "stranger_outlier" in outliers)
            assertFalse("Main face must never be ejected", "main_0" in outliers)
            assertFalse("Mutually supported cosplay pair #$i must NEVER be ejected", "cosplay_1" in outliers || "cosplay_2" in outliers)
            executed++
        }

        assertEquals(600, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M4 (600 scenarios): Adversarial Inanimate Pareidolia Red-Team
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite4_600AdversarialInanimatePareidoliaBillboardAndSceneGatingRedTeam() {
        var executed = 0
        val rng = Random(5404)

        // M4A: 200 Multi-hit Billboards / Street Signs / Storefronts / Scoreboards / Neon Marquees (1..5 simultaneous false hits!)
        val wholeScenes = listOf(
            listOf("Billboard" to 0.88f, "Sign" to 0.80f, "Sky" to 0.78f, "Tree" to 0.72f),
            listOf("Signage" to 0.85f, "Advertising" to 0.76f, "Building" to 0.74f),
            listOf("Street sign" to 0.90f, "Pole" to 0.70f, "Wire" to 0.62f),
            listOf("Neon sign" to 0.86f, "Night" to 0.80f, "Darkness" to 0.74f),
            listOf("Scoreboard" to 0.84f, "Font" to 0.78f, "Text" to 0.75f),
            listOf("Marquee" to 0.80f, "Facade" to 0.70f, "Window" to 0.65f)
        )
        for (i in 0 until 200) {
            val falseHits = 1 + (i % 5) // 1..5 simultaneous fake letter hits!
            val confirmedGroup = FaceClusteringEngine.isConfirmedHumanGroupScene(
                gate1FaceCount = falseHits,
                existingHumanCount = 0,
                scenePersonCount = 0,
                sceneRan = true,
                hasWholePhotoHumanOrGroupCue = false
            )
            assertFalse("Sign scenario #$i ($falseHits fake hits) must NEVER flip confirmedGroup=true", confirmedGroup)

            val relW = 0.045f + rng.nextFloat() * 0.18f // up to 22.5% width
            val neural = 0.56f + rng.nextFloat() * 0.28f // up to 0.84
            val vocabVeto = SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = if (i % 4 == 0) emptyList() else listOf("Font" to 0.72f, "Sign" to 0.64f),
                cropImageNetLabels = if (i % 3 == 0) listOf("street sign" to 0.30f) else emptyList(),
                wholePhotoMlKitLabels = wholeScenes[i % wholeScenes.size],
                isConfirmedHumanGroupScene = confirmedGroup,
                neuralFaceConfidence = neural,
                yoloPersonScore = 0f
            )
            val pareidoliaVeto = FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = relW,
                hasExtremeColorCast = (i % 5 == 0),
                yoloPersonScore = 0f,
                mlKitHumanConfidence = 0f,
                cropHumanCueMass = 0f,
                detectedByMlKit = (i % 3 == 0),
                hasClassification = false,
                landmarkCompletenessCount = 3 + (i % 2),
                neuralFaceConfidence = neural,
                isConfirmedHumanGroupScene = confirmedGroup,
                cropMeanLuma = if (i % 5 == 0) 20f else 118f,
                scenePersonCount = 0,
                hasWholePhotoHumanCue = false
            )
            assertTrue("Adversarial sign #$i MUST be rejected (vocab=$vocabVeto, pareid=$pareidoliaVeto)", vocabVeto || pareidoliaVeto)
            executed++
        }

        // M4B: 150 Hard Scene-Level Animal & Plush Veto (`isCandidateInsideAnimalWithoutPerson`)
        //      (100 animal/plush false human hits -> VETOED; 50 real humans hugging a pet -> PRESERVED!)
        for (i in 0 until 100) {
            val petBox = PersonMemoryEngine.FaceBox(0.20f + (i % 5) * 0.06f, 0.25f, 0.58f + (i % 5) * 0.05f, 0.72f)
            val fakeFaceInsidePet = PersonMemoryEngine.FaceBox(
                petBox.left + petBox.width * 0.22f, petBox.top + petBox.height * 0.14f,
                petBox.left + petBox.width * 0.68f, petBox.top + petBox.height * 0.55f
            )
            val isTeddy = (i % 3 == 0)
            val vetoed = SemanticSegmentationEngine.isCandidateInsideAnimalWithoutPerson(
                faceBox = fakeFaceInsidePet,
                animals = if (isTeddy) emptyList() else listOf(SemanticSegmentationEngine.SceneAnimal(petBox, 0.65f + (i % 4) * 0.08f, 15 + (i % 3))),
                persons = emptyList(),
                teddyBears = if (isTeddy) listOf(SemanticSegmentationEngine.ScenePerson(petBox, 0.72f)) else emptyList()
            )
            assertTrue("Fake human face inside animal/plush #$i MUST be vetoed", vetoed)
            executed++
        }
        for (i in 0 until 50) {
            // Owner holding cat/bird right near their cheek -> real human face overlaps person head -> MUST SURVIVE!
            val ownerBox = PersonMemoryEngine.FaceBox(0.38f, 0.14f, 0.90f, 0.96f)
            val petBox = PersonMemoryEngine.FaceBox(0.18f, 0.28f, 0.58f, 0.64f)
            val realHumanFace = PersonMemoryEngine.FaceBox(0.50f, 0.22f, 0.74f, 0.44f)
            val vetoed = SemanticSegmentationEngine.isCandidateInsideAnimalWithoutPerson(
                faceBox = realHumanFace,
                animals = listOf(SemanticSegmentationEngine.SceneAnimal(petBox, 0.75f, 14)),
                persons = listOf(SemanticSegmentationEngine.ScenePerson(ownerBox, 0.90f))
            )
            assertFalse("Real owner face beside perched pet #$i MUST survive", vetoed)
            executed++
        }

        // M4C: 150 Multi-Pass Rescue Skip vs Keep Gating (`shouldSkipMultiPassFaceRescue`)
        //      Ensures pure food/landscape/billboard scenes skip waste, while sideways beach clothes (humanCueMass) NEVER skip!
        val pureNonSubjects = listOf(
            listOf("Food" to 0.92f, "Dish" to 0.85f),
            listOf("Car" to 0.90f, "Vehicle" to 0.88f),
            listOf("Flower" to 0.89f, "Plant" to 0.86f),
            listOf("Document" to 0.88f, "Text" to 0.82f),
            listOf("Landscape" to 0.84f, "Sky" to 0.80f)
        )
        for (i in 0 until 75) {
            val skip = SmartRecognitionManager.shouldSkipMultiPassFaceRescue(
                pass1CandidateCount = 0,
                forceDeepRescue = false,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasScenePersons = false,
                sceneRanAndFoundZeroPersons = true,
                hasNeonColorCast = false,
                rawMlLabels = pureNonSubjects[i % pureNonSubjects.size],
                wholeAnimal = AnimalTaxonomy.analyze(FloatArray(1000))
            )
            assertTrue("Pure non-subject zero-person scene #$i must skip wasted rescue passes", skip)
            executed++
        }
        for (i in 0 until 75) {
            // Sideways person on grass wearing swimming trunks/sunglasses (ImageNet humanCueMass >= 0.22) even if upright YOLO saw 0!
            val probs = FloatArray(1000).apply { this[842] = 0.28f } // swimming trunks -> humanCueMass!
            val skip = SmartRecognitionManager.shouldSkipMultiPassFaceRescue(
                pass1CandidateCount = 0,
                forceDeepRescue = false,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasScenePersons = false,
                sceneRanAndFoundZeroPersons = true,
                hasNeonColorCast = false,
                rawMlLabels = listOf("Grass" to 0.80f, "Water" to 0.74f),
                wholeAnimal = AnimalTaxonomy.analyze(probs)
            )
            assertFalse("Sideways beach photo with clothing/humanCueMass #$i MUST NOT skip rotated rescue!", skip)
            executed++
        }

        // M4D: 100 Genuine Club/Neon Portraits (person detected OR strong human cue) -> 0% False Vetoes!
        for (i in 0 until 100) {
            val rejected = FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = 0.08f + (i % 10) * 0.02f,
                hasExtremeColorCast = true,
                yoloPersonScore = if (i % 2 == 0) 0.72f else 0f,
                mlKitHumanConfidence = if (i % 2 == 1) 0.74f else 0.20f,
                cropHumanCueMass = 0f,
                detectedByMlKit = true,
                hasClassification = true,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = 0.82f,
                isConfirmedHumanGroupScene = false,
                cropMeanLuma = 38f + (i % 6) * 10f,
                scenePersonCount = if (i % 2 == 0) 1 else 0,
                hasWholePhotoHumanCue = true
            )
            assertFalse("Real neon/club portrait #$i MUST NOT be rejected as pareidolia", rejected)
            executed++
        }

        assertEquals(600, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M5 (600 scenarios): Real-Pixel Quality, Bokeh, Horizontal & Vertical Motion
    // Smear, Diverse Skin Tones, Extreme Color Cast Recovery & Saved Avatar Auto-Prune!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite5_600RealPixelQualityBokehHorizontalVerticalSmearAndSavedAvatarPrune() {
        var executed = 0

        // M5A: 150 Real Gaussian Bokeh Blurs (sigma 2.4..5.2, with/without dark headbands) -> 100% DROPPED in BOTH scan & saved-avatar prune!
        for (i in 0 until 150) {
            val skin = 100 + (i % 9) * 15
            val sigma = 2.4f + (i % 7) * 0.45f
            val sharp = renderPhotographicFace(48, 48, skinBase = skin, hairDark = 24, bgColor = 110 + (i % 5) * 12, headbandContrast = (i % 2 == 0))
            val bokeh = gaussianBlurRgb(sharp, 48, 48, sigma)
            val q = measureVisualQuality(bokeh, 48, 48)
            val relW = 0.06f + (i % 10) * 0.01f
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                relW * 1280f, relW * 1420f, 1280f, q.sharpness, q.contrast, true, 1600f, q.edgeAcuity, q.minAxisEdge, q.maxAxisEdge
            )
            assertTrue("Bokeh #$i (skin=$skin, sigma=$sigma) must be dropped on live scan", dropped)
            val pruned = FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                q.sharpness, q.contrast, q.edgeAcuity, relW, relW * 1.1f, 0.45f, q.minAxisEdge, q.maxAxisEdge
            )
            assertTrue("Bokeh #$i must also be auto-pruned if previously saved as unnamed singleton", pruned)
            executed++
        }

        // M5B: 150 Real 1D Motion Smears (75 HORIZONTAL + 75 VERTICAL, len 9..21) -> 100% DROPPED on live scan & saved-avatar prune!
        for (i in 0 until 150) {
            val vertical = (i >= 75)
            val skin = 115 + (i % 7) * 16
            val smearLen = 9 + (i % 7) * 2 // 9..21px
            val sharp = renderPhotographicFace(48, 48, skinBase = skin, hairDark = 36, bgColor = 104)
            val smeared = motionBlurRgb(sharp, 48, 48, smearLen, vertical = vertical)
            val q = measureVisualQuality(smeared, 48, 48)
            val relW = 0.07f + (i % 9) * 0.01f
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                relW * 1280f, relW * 1420f, 1280f, q.sharpness, q.contrast, true, 1600f, q.edgeAcuity, q.minAxisEdge, q.maxAxisEdge
            )
            assertTrue("${if (vertical) "Vertical" else "Horizontal"} motion smear #$i (len=$smearLen, gx/gy=${q.minAxisEdge}/${q.maxAxisEdge}) must be dropped", dropped)
            val pruned = FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                q.sharpness, q.contrast, q.edgeAcuity, relW, relW * 1.1f, 0.50f, q.minAxisEdge, q.maxAxisEdge
            )
            assertTrue("Saved motion-smeared unnamed walker #$i must be auto-pruned", pruned)
            executed++
        }

        // M5C: 150 Sharp Diverse Photographic Faces (deep skin 85 -> fair skin 225, warm/cool lighting) -> 100% SURVIVE BOTH blur & graphic checks!
        for (i in 0 until 150) {
            val skin = 85 + (i % 15) * 10 // 85..225
            val hair = 18 + (i % 6) * 22
            val bg = 45 + (i % 8) * 20
            val warm = 0.90f + (i % 5) * 0.05f
            val sharp = renderPhotographicFace(48, 48, skinBase = skin, hairDark = hair, bgColor = bg, warmTint = warm)
            val q = measureVisualQuality(sharp, 48, 48)
            val relW = 0.065f + (i % 12) * 0.018f
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                relW * 1280f, relW * 1420f, 1280f, q.sharpness, q.contrast, true, 1600f, q.edgeAcuity, q.minAxisEdge, q.maxAxisEdge
            )
            assertFalse("Sharp photographic face #$i (skin=$skin, sharp=${q.sharpness}, gx/gy=${q.minAxisEdge}/${q.maxAxisEdge}) MUST survive", dropped)
            val gm = FaceClusteringEngine.analyzeGraphicFaceCrop(sharp, 48, 48)
            assertFalse("Sharp photographic face #$i (skin=$skin) MUST NOT look like graphic art ($gm)", FaceClusteringEngine.isLikelyDrawnOrGraphicFace(gm))
            executed++
        }

        // M5D: 150 Extreme Color Cast Detection + Channel-Balanced Monochrome Contrast Recovery (neon red/magenta/blue clubs!)
        for (i in 0 until 150) {
            val mode = i % 3
            val meanR = when (mode) { 0 -> 175f; 1 -> 150f; else -> 16f } + (i % 5) * 4f
            val meanG = when (mode) { 0 -> 14f;  1 -> 18f;  else -> 22f }
            val meanB = when (mode) { 0 -> 18f;  1 -> 145f; else -> 170f }
            assertTrue("Extreme club cast #$i must be detected", FaceClusteringEngine.isExtremeColorCast(meanR, meanG, meanB))

            val neonPixels = IntArray(32 * 32) { idx ->
                val x = idx % 32; val y = idx / 32
                val v = 35 + ((x + y) * 3).coerceAtMost(210)
                when (mode) {
                    0 -> packRgb(v, (v * 0.08f).toInt(), (v * 0.10f).toInt())
                    1 -> packRgb(v, (v * 0.10f).toInt(), (v * 0.85f).toInt())
                    else -> packRgb((v * 0.10f).toInt(), (v * 0.12f).toInt(), v)
                }
            }
            val mono = FaceClusteringEngine.convertToChannelBalancedMonochrome(neonPixels)
            val mq = measureVisualQuality(mono, 32, 32)
            assertTrue("Channel-balanced monochrome #$i must restore strong tonal contrast (${mq.contrast})", mq.contrast >= 35f)
            executed++
        }

        assertEquals(600, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M6 (500 scenarios): Horizontal/Lying-Down Head-Tile Rescue, Multi-Orientation
    // Groups, Hugging Couples, & Crowded Salience!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite6_500LyingDownHeadTilesMultiOrientationGroupsAndSalienceScenarios() {
        var executed = 0

        // M6A: 150 Slim Lying-Down / Sideways Unmatched Person Head Tiles + Stacked Lying Couples!
        for (i in 0 until 150) {
            val imgW = 1080; val imgH = 1920
            val stackedCouple = (i % 3 == 0)
            val pb = if (stackedCouple) {
                // Two lying friends merged into one wider box (pw=0.58, ph=0.28) with 1 face in upper half
                PersonMemoryEngine.FaceBox(0.18f, 0.26f + (i % 4) * 0.06f, 0.76f, 0.54f + (i % 4) * 0.06f)
            } else {
                // Slim lying-down person (pw=0.44, ph=0.082 < 0.09!) — previously dropped by height >= 0.09f!
                val top = 0.14f + (i % 8) * 0.09f
                PersonMemoryEngine.FaceBox(0.22f, top, 0.66f, top + 0.082f)
            }
            val existingFaces = if (stackedCouple) {
                listOf(PersonMemoryEngine.FaceBox(0.56f, pb.top + 0.03f, 0.70f, pb.top + 0.10f))
            } else {
                emptyList()
            }
            val tiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
                persons = listOf(SemanticSegmentationEngine.ScenePerson(pb, 0.84f)),
                existingFaceBoxes = existingFaces,
                imageWidth = imgW,
                imageHeight = imgH
            )
            assertTrue("Lying-down scenario #$i (stacked=$stackedCouple) MUST emit rescue head tile", tiles.isNotEmpty())
            val t = tiles[0]
            assertTrue("Head tile #$i must have generous vertical height (>= 120px, got ${t.height})", t.height >= 120)
            executed++
        }

        // M6B: 150 Standing Hugging Couples (wide person box with only 1 face detected -> opposite half targeted!)
        for (i in 0 until 150) {
            val faceOnLeft = (i % 2 == 0)
            val pb = PersonMemoryEngine.FaceBox(0.18f, 0.16f, 0.82f, 0.92f)
            val detectedFace = if (faceOnLeft) {
                PersonMemoryEngine.FaceBox(0.24f, 0.22f, 0.40f, 0.36f)
            } else {
                PersonMemoryEngine.FaceBox(0.60f, 0.22f, 0.76f, 0.36f)
            }
            val tiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
                persons = listOf(SemanticSegmentationEngine.ScenePerson(pb, 0.91f)),
                existingFaceBoxes = listOf(detectedFace),
                imageWidth = 1280,
                imageHeight = 1600
            )
            assertTrue("Hugging couple #$i must target partner's missing side", tiles.isNotEmpty())
            val tileCenterNormX = (tiles[0].left + tiles[0].width * 0.5f) / 1280f
            if (faceOnLeft) {
                assertTrue("Missing right partner tile center ($tileCenterNormX) must be > 0.50", tileCenterNormX > 0.50f)
            } else {
                assertTrue("Missing left partner tile center ($tileCenterNormX) must be < 0.50", tileCenterNormX < 0.50f)
            }
            executed++
        }

        // M6C: 100 Group Tiling Coverage + Interior Border Clip Rejection across portrait/landscape/wide ratios
        val resPairs = listOf(1280 to 960, 960 to 1280, 1920 to 1080, 1080 to 1920, 1600 to 1600)
        for (i in 0 until 100) {
            val (w, h) = resPairs[i % resPairs.size]
            val pass1Count = i % 4
            val hasSmall = (i % 2 == 0)
            val tiles = FaceClusteringEngine.computeGroupTileRegions(w, h, faceCountPass1 = pass1Count, hasSmallFaces = hasSmall)
            val minExpectedTiles = if (pass1Count >= 3 || hasSmall) 3 else 2
            assertTrue("Group tiling #$i must generate >= $minExpectedTiles overlapping tiles (got ${tiles.size})", tiles.size >= minExpectedTiles)
            // Every sample point inside photo must be covered by at least one tile without clipping a 60px face!
            val sampleX = (w * (0.15f + (i % 7) * 0.11f)).coerceIn(60f, w - 60f)
            val sampleY = (h * (0.18f + (i % 5) * 0.16f)).coerceIn(60f, h - 60f)
            val cleanlyCovered = tiles.any { tile ->
                sampleX - 30f >= tile.left && sampleX + 30f <= tile.right &&
                    sampleY - 30f >= tile.top && sampleY + 30f <= tile.bottom &&
                    !FaceClusteringEngine.isClippedByInteriorTileBorder(sampleX - 30f, sampleY - 30f, sampleX + 30f, sampleY + 30f, tile, w, h)
            }
            assertTrue("Sample point ($sampleX,$sampleY) on ${w}x${h} #$i must be cleanly covered unclipped by >=1 tile", cleanlyCovered)
            executed++
        }

        // M6D: 100 Large Group Photos (4..12 people) + Mixed Foreground/Background Salience
        for (i in 0 until 100) {
            val nGroup = 4 + (i % 9) // 4..12 real group friends
            val rowW = 0.86f / nGroup
            val fW = (rowW * 0.70f).coerceIn(0.058f, 0.11f)
            val inputs = MutableList(nGroup) { g ->
                val l = 0.07f + g * rowW
                FaceClusteringEngine.FaceSalienceInput(
                    index = g,
                    box = PersonMemoryEngine.FaceBox(l, 0.34f, (l + fW).coerceAtMost(0.95f), 0.45f),
                    sharpnessScore = 17f + (g % 3) * 1.5f,
                    edgeAcuityScore = 32f + (g % 3) * 2f,
                    matchedPersonHeight = 0.40f - (g % 2) * 0.03f,
                    absEulerY = (g % 3) * 6f
                )
            }
            // Add a blurry turned distant passerby far in the background -> MUST be flagged BACKGROUND_PASSERBY
            val bgIdx = nGroup
            inputs.add(
                FaceClusteringEngine.FaceSalienceInput(
                    index = bgIdx,
                    box = PersonMemoryEngine.FaceBox(0.91f, 0.42f, 0.952f, 0.468f),
                    sharpnessScore = 7.5f,
                    edgeAcuityScore = 17f,
                    matchedPersonHeight = 0.16f,
                    absEulerY = 30f
                )
            )
            val res = FaceClusteringEngine.classifyFaceSalience(inputs)
            for (g in 0 until nGroup) {
                assertEquals("Real group member $g/$nGroup in #$i must be PRIMARY", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, res[g])
            }
            assertEquals("Distant blurry passerby in #$i must be PASSERBY", FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, res[bgIdx])
            executed++
        }

        assertEquals(500, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M7 (600 scenarios): Multi-Species Pet Masked LAB/Spatial Embeddings,
    // Multi-Pet Assignment, Camouflaged Parrots, Tuxedo Paws, & Domestic vs Wildlife!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite7_600MultiSpeciesPetEmbeddingsAssignmentSilhouettesAndWildlifeGating() {
        var executed = 0
        val rng = Random(5707)

        // M7A: 150 Tuxedo Cat White Paws Intact vs Bright Alien-Chroma Bleed Trimmed!
        val w = 56; val h = 56
        for (i in 0 until 150) {
            val isTuxedoPawTest = (i % 2 == 0)
            val aProbs = FloatArray(w * h)
            val pProbs = FloatArray(w * h)
            val oaProbs = FloatArray(w * h)
            val rgb = IntArray(w * h)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    val inCoreBody = x in 12..30 && y in 12..34
                    val inFringe = x in 31..37 && y in 14..32
                    rgb[idx] = when {
                        inCoreBody -> packRgb(34 + (i % 10), 34 + (i % 10), 38 + (i % 10)) // black cat torso
                        inFringe && isTuxedoPawTest -> packRgb(236, 236, 238) // crisp white tuxedo paw!
                        inFringe -> packRgb(40, 212, 235) // bright cyan bed rim bleed!
                        else -> packRgb(44, 46, 50) // matching dark carpet floor!
                    }
                    aProbs[idx] = when {
                        inCoreBody -> 0.88f
                        inFringe -> 0.60f
                        else -> 0.05f
                    }
                }
            }
            val refined = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(aProbs, pProbs, oaProbs, rgb, w, h)
            val fringeVal = refined[22 * w + 34]
            if (isTuxedoPawTest) {
                assertTrue("Tuxedo cat white paw #$i must NOT be falsely eroded by alien-chroma trim (val=$fringeVal)", fringeVal >= 0.50f)
            } else {
                assertTrue("Bright cyan rim bleed #$i next to camouflaged dark cat MUST be trimmed (< 0.45, was $fringeVal)", fringeVal < 0.45f)
            }
            executed++
        }

        // M7B: 150 Masked LAB + Spatial Coat Descriptors + Deep Pet Embeddings + Multi-Pet 1-to-1 Assignment!
        val coatColors = listOf(
            Triple(220, 145, 70), // ginger tabby cat
            Triple(36, 36, 40),   // black cat
            Triple(230, 228, 224),// white cat
            Triple(125, 118, 112),// gray tabby
            Triple(60, 185, 65),  // green lorikeet
            Triple(210, 65, 55)   // red macaw
        )
        for (i in 0 until 150) {
            val petCount = 2 + (i % 3) // 2..4 distinct pets in one photo!
            val species = if (i % 3 == 0) PetRecognitionEngine.PetSpecies.BIRD else PetRecognitionEngine.PetSpecies.CAT
            val probs = FloatArray(1000).apply { this[if (species == PetRecognitionEngine.PetSpecies.BIRD) 90 else 281] = 0.88f }
            val candidates = ArrayList<FaceClusteringEngine.ClusterCandidate>(petCount)
            val photoPets = ArrayList<PetRecognitionEngine.PhotoPetForAssignment>(petCount)

            for (p in 0 until petCount) {
                val (cr, cg, cb) = coatColors[(i + p) % coatColors.size]
                val coatPx = IntArray(40 * 40) { idx ->
                    val x = idx % 40; val y = idx / 40
                    val fg = x in 6..33 && y in 6..33
                    if (fg) packRgb(cr, cg, cb) else packRgb(10, 220, 220) // distracting background ignored by mask!
                }
                val fgMask = FloatArray(40 * 40) { idx ->
                    val x = idx % 40; val y = idx / 40
                    if (x in 6..33 && y in 6..33) 0.90f else 0.05f
                }
                val labCoat = PetRecognitionEngine.computeMaskedLabCoatDescriptor(coatPx, 40, 40, fgMask, 40, 40)
                val spatial = PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(coatPx, 40, 40, fgMask, 40, 40)
                val visualBase = randomUnitVector(256, rng)
                val clusterEmb = PetRecognitionEngine.buildDeepPetEmbedding(species, probs, labCoat, spatial, visualBase)
                val queryEmb = PetRecognitionEngine.buildDeepPetEmbedding(species, probs, labCoat, spatial, perturbUnitVector(visualBase, 0.84f, rng))

                candidates.add(
                    FaceClusteringEngine.ClusterCandidate(
                        personId = "pet_${i}_$p",
                        centroid = clusterEmb,
                        sampleCount = 6,
                        isNamed = true,
                        entityKind = species.entityKind,
                        prototypes = listOf(FaceClusteringEngine.FacePrototype(clusterEmb, sampleCount = 6))
                    )
                )
                photoPets.add(PetRecognitionEngine.PhotoPetForAssignment(petIndex = p, species = species, embedding = queryEmb))
            }

            val assigned = PetRecognitionEngine.assignPhotoPetsToClusters(photoPets, candidates)
            assertEquals("Multi-pet photo #$i: all $petCount pets must match", petCount, assigned.size)
            assertEquals("Multi-pet photo #$i must assign unique cluster to each pet", petCount, assigned.values.map { it.personId }.toSet().size)
            for (p in 0 until petCount) {
                assertEquals("Pet $p in #$i must match pet_${i}_$p", "pet_${i}_$p", assigned[p]?.personId)
            }
            executed++
        }

        // M7C: 150 Cross-Species Isolation (Cat embedding must NEVER match Dog/Bird cluster even if forced!)
        for (i in 0 until 150) {
            val emb = randomUnitVector(PetRecognitionEngine.PET_DEEP_EMBEDDING_DIM, rng)
            val dogCluster = FaceClusteringEngine.ClusterCandidate(
                personId = "dog_$i", centroid = emb, sampleCount = 5, entityKind = PersonClusterEntity.KIND_PET_DOG
            )
            val wrongMatch = PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = emb,
                candidates = listOf(dogCluster)
            )
            assertNull("Cat #$i must NEVER match a Dog cluster even with identical embedding!", wrongMatch)
            executed++
        }

        // M7D: 150 Domestic vs Wildlife Species Gating across 15 diverse animals
        val wildIndices = intArrayOf(291, 292, 293, 294, 295, 269, 270, 340, 341, 342, 372, 373, 24, 99, 130)
        for (i in 0 until 150) {
            val isWild = (i % 2 == 0)
            if (isWild) {
                val idx = wildIndices[(i / 2) % wildIndices.size]
                val probs = FloatArray(1000).apply { this[idx] = 0.84f }
                val det = PetRecognitionEngine.detectDomesticPet(probs, AnimalTaxonomy.analyze(probs), listOf("Animal" to 0.85f), isLocalizedCrop = true)
                assertNull("Wild animal idx=$idx (#$i) must NEVER become a domestic pet", det)
            } else {
                val domList = listOf(281 to "Cat", 207 to "Dog", 90 to "Parrot", 330 to "Rabbit", 333 to "Hamster")
                val (idx, label) = domList[(i / 2) % domList.size]
                val probs = FloatArray(1000).apply { this[idx] = 0.84f }
                val det = PetRecognitionEngine.detectDomesticPet(probs, AnimalTaxonomy.analyze(probs), listOf(label to 0.82f), isLocalizedCrop = true)
                assertNotNull("Domestic pet $label (#$i) MUST be detected", det)
            }
            executed++
        }

        assertEquals(600, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M8 (400 scenarios): Durable Person Memory Reconciliation, Duplicate Identity
    // Convergence, Deep Rescan Plan, & Binary Contour Codec Round-Trip!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite8_400MemoryReconciliationDuplicateConvergenceDeepRescanAndContourCodec() {
        var executed = 0
        val rng = Random(5808)

        // M8A: 150 Binary Contour Serialization Round-Trips (12..72 vertices, random normalized shapes -> err < 0.0002!)
        for (i in 0 until 150) {
            val n = 12 + (i % 61)
            val pts = List(n) { k ->
                val a = (2.0 * PI * k) / n
                FaceClusteringEngine.Point2D(
                    x = (0.5f + 0.35f * cos(a).toFloat() + (rng.nextFloat() - 0.5f) * 0.04f).coerceIn(0f, 1f),
                    y = (0.5f + 0.35f * sin(a).toFloat() + (rng.nextFloat() - 0.5f) * 0.04f).coerceIn(0f, 1f)
                )
            }
            val encoded = SmartRecognitionManager.encodeContourBinary(pts)
            assertNotNull("Contour codec #$i must encode non-null bytes", encoded)
            val decoded = SmartRecognitionManager.decodeContourBinary(encoded!!)
            assertEquals("Contour codec #$i vertex count must match", n, decoded.size)
            for (k in 0 until n) {
                assertTrue("Contour codec #$i X err < 0.0005", abs(decoded[k].x - pts[k].x) < 0.0005f)
                assertTrue("Contour codec #$i Y err < 0.0005", abs(decoded[k].y - pts[k].y) < 0.0005f)
            }
            executed++
        }

        // M8B: 150 Deep Rescan Plan Tests (preserves manual tags, tap tags, user exclusions, & explicit anchors; replaces auto faces!)
        for (i in 0 until 150) {
            val itemId = "photo_$i"
            val nowMs = 1_730_000_000_000L
            val owner = PersonClusterEntity(personId = "p1", memoryId = "mem1", name = "Sara ❤️", centroidBlob = ByteArray(0), sampleCount = 5, updatedAtEpochMs = nowMs)
            val autoFace = DetectedFaceEntity(faceId = "${itemId}_f0", itemId = itemId, personId = "p1", embeddingBlob = ByteArray(0), bboxLeft = 0.1f, bboxTop = 0.1f, bboxRight = 0.25f, bboxBottom = 0.25f, qualityScore = 0.8f, cropPath = null, detectedAtEpochMs = nowMs)
            val manualFace = DetectedFaceEntity(faceId = "${itemId}_manual_1", itemId = itemId, personId = "p1", embeddingBlob = ByteArray(0), bboxLeft = 0.4f, bboxTop = 0.2f, bboxRight = 0.55f, bboxBottom = 0.35f, qualityScore = 0.8f, cropPath = null, detectedAtEpochMs = nowMs)
            val tapFace = DetectedFaceEntity(faceId = "${itemId}_tap_2", itemId = itemId, personId = "p1", embeddingBlob = ByteArray(0), bboxLeft = 0.7f, bboxTop = 0.2f, bboxRight = 0.85f, bboxBottom = 0.35f, qualityScore = 0.8f, cropPath = null, detectedAtEpochMs = nowMs)
            val excludedFace = DetectedFaceEntity(faceId = "${itemId}_f3", itemId = itemId, personId = null, embeddingBlob = ByteArray(0), bboxLeft = 0.8f, bboxTop = 0.6f, bboxRight = 0.9f, bboxBottom = 0.7f, qualityScore = 0.5f, cropPath = null, detectedAtEpochMs = nowMs, isExcludedByUser = true)
            val anchoredFace = DetectedFaceEntity(faceId = "${itemId}_f4", itemId = itemId, personId = "p1", embeddingBlob = ByteArray(0), bboxLeft = 0.2f, bboxTop = 0.6f, bboxRight = 0.35f, bboxBottom = 0.75f, qualityScore = 0.8f, cropPath = null, detectedAtEpochMs = nowMs)
            val anchor = SavedPersonAnchorEntity(
                anchorId = "anc_$i", memoryId = "mem1", originGroupId = "mem1", itemId = itemId,
                bboxLeft = 0.2f, bboxTop = 0.6f, bboxRight = 0.35f, bboxBottom = 0.75f,
                isUserAssigned = true, isExcluded = false, updatedAtEpochMs = nowMs
            )
            val plan = SmartRecognitionManager.planDeepRescan(
                faces = listOf(autoFace, manualFace, tapFace, excludedFace, anchoredFace),
                anchors = listOf(anchor),
                owners = listOf(owner)
            )
            assertEquals("Only unanchored auto face #$i should be replaceable", listOf(autoFace.faceId), plan.replaceable.map { it.faceId })
            assertEquals("3 active preserved human boxes (manual, tap, anchored)", 3, plan.activeHumanBoxes.size)
            assertEquals("4 human boxes including excluded", 4, plan.humanBoxes.size)
            executed++
        }

        // M8C: 100 Randomized Full Memory Reconciliation + Duplicate Identity Convergence Stress!
        for (i in 0 until 100) {
            val mem = SavedPersonMemoryEntity(memoryId = "mem_$i", name = "Corné", isFavorite = true, coverItemId = "img_cov", coverBboxLeft = 0.2f, coverBboxTop = 0.2f, coverBboxRight = 0.4f, coverBboxBottom = 0.4f, updatedAtEpochMs = 1_730_000_000_000L)
            val dupes = List(3 + (i % 4)) { d ->
                PersonMemoryEngine.ActiveClusterSnapshot(
                    personId = "c_${i}_$d",
                    memoryId = if (d < 2) "mem_$i" else null,
                    name = if (d % 2 == 0) "Corné" else "  corné  ",
                    isFavorite = d == 0,
                    isHidden = false,
                    coverFaceId = "cf_$d",
                    coverPhotoId = "shared_img", // overlapping photo!
                    sampleCount = if (d == 0) 20 else 1 + d,
                    photoIds = setOf("shared_img", "uniq_$d"),
                    entityKind = PersonClusterEntity.KIND_HUMAN
                )
            }
            val merges = PersonMemoryEngine.planDuplicateIdentityMerges(dupes.shuffled(rng))
            assertEquals("All ${dupes.size - 1} duplicates in #$i must converge into c_${i}_0", dupes.size - 1, merges.size)
            assertTrue(merges.all { it.targetPersonId == "c_${i}_0" })
            assertTrue("Memory must have meaningful user state", PersonMemoryEngine.hasMeaningfulUserState(mem, hasExcludedAnchors = false, hasRejectedMerges = false))
            executed++
        }

        assertEquals(400, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M9 (400 scenarios): Viewer Overlay Hit-Testing, Box Drag/Resize Clamping,
    // Sideways vs Upright Masks, & Dense 2..10 Pill Packing!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite9_400OverlayHitTestingDragResizeSidewaysMasksAndDensePillPacking() {
        var executed = 0
        val imgRect = Rect(0f, 200f, 1080f, 1800f)

        // M9A: 100 Hit-Testing Precision Tests (tight human face beside oversized pet box -> human wins exact tap!)
        for (i in 0 until 100) {
            val humanItem = OverlayFaceItem(
                faceId = "h_$i", personId = "p_h", displayName = "Sara ❤️", isNamed = true,
                isPet = false, entityKind = PersonClusterEntity.KIND_HUMAN, cropPath = null,
                normalizedBox = PersonMemoryEngine.FaceBox(0.55f, 0.25f, 0.85f, 0.48f)
            )
            val petItem = OverlayFaceItem(
                faceId = "pet_$i", personId = "p_pet", displayName = "Pet Bird", isNamed = false,
                isPet = true, entityKind = PersonClusterEntity.KIND_PET_BIRD, cropPath = null,
                normalizedBox = PersonMemoryEngine.FaceBox(0.08f, 0.15f, 0.80f, 0.62f) // giant legacy box overlapping human!
            )
            // Tight pet contour sits on the left [0.16..0.42, 0.28..0.52] -> NEVER hijacks taps on Sara!
            val tightPetContour = List(16) { k ->
                val a = 2.0 * PI * k / 16.0
                FaceClusteringEngine.Point2D(0.29f + 0.12f * cos(a).toFloat(), 0.40f + 0.11f * sin(a).toFloat())
            }
            val tapOnSara = Offset(imgRect.left + (0.62f + (i % 5) * 0.04f) * imgRect.width, imgRect.top + 0.36f * imgRect.height)
            val hitSara = FaceOverlayGeometry.hitTestFaceBox(
                tap = tapOnSara, items = listOf(petItem, humanItem), imageRect = imgRect, touchPaddingPx = 24f,
                faceContoursByFaceId = mapOf(petItem.faceId to tightPetContour)
            )
            assertEquals("Tap on Sara #$i must hit Sara, NOT oversized pet box", humanItem.faceId, hitSara?.faceId)

            val tapOnBird = Offset(imgRect.left + 0.29f * imgRect.width, imgRect.top + 0.40f * imgRect.height)
            val hitBird = FaceOverlayGeometry.hitTestFaceBox(
                tap = tapOnBird, items = listOf(petItem, humanItem), imageRect = imgRect, touchPaddingPx = 24f,
                faceContoursByFaceId = mapOf(petItem.faceId to tightPetContour)
            )
            assertEquals("Tap on bird #$i must hit bird", petItem.faceId, hitBird?.faceId)
            executed++
        }

        // M9B: 100 Box Drag/Resize Clamping Tests across all 5 BoxDragHandles (including extreme out-of-bounds drags!)
        val handles = FaceOverlayGeometry.BoxDragHandle.entries
        for (i in 0 until 100) {
            val handle = handles[i % handles.size]
            val startBox = PersonMemoryEngine.FaceBox(0.30f, 0.30f, 0.55f, 0.55f)
            val dx = ((i % 11) - 5) * 320f // extreme -1600px .. +1600px drags!
            val dy = (((i / 5) % 9) - 4) * 320f
            val next = FaceOverlayGeometry.applyBoxDragDelta(startBox, handle, Offset(dx, dy), imgRect)
            assertTrue("Dragged box #$i ($handle) stays in [0..1]", next.left >= -1e-4f && next.top >= -1e-4f && next.right <= 1.0001f && next.bottom <= 1.0001f)
            assertTrue("Dragged box #$i respects min/max spans", next.width in 0.034f..0.881f && next.height in 0.034f..0.881f)
            executed++
        }

        // M9C: 100 Sideways vs Upright Fallback Silhouette Checks across varied aspect ratios
        for (i in 0 until 100) {
            val sideways = (i % 2 == 0)
            val w = if (sideways) 152f + (i % 10) * 10f else 102f + (i % 6) * 6f
            val h = if (sideways) 104f + (i % 6) * 4f else 138f + (i % 10) * 10f
            val rect = Rect(300f, 500f, 300f + w, 500f + h)
            val pts = FaceOverlayGeometry.generateAnatomicalFaceSilhouette(rect, isPet = false)
            assertEquals(24, pts.size)
            if (sideways) {
                assertTrue("Sideways fallback #$i must NOT spill upward above rect.top!", pts.minOf { it.y } >= rect.top)
            } else {
                assertTrue("Upright fallback #$i MUST lift forehead smoothly above rect.top!", pts.minOf { it.y } < rect.top - 5f)
            }
            executed++
        }

        // M9D: 100 Dense Group Photo Pill Layouts (2..10 packed faces -> 0 collisions, all inside safe bounds!)
        for (i in 0 until 100) {
            val count = 2 + (i % 9) // 2..10 faces!
            val vw = 1080f; val vh = 2340f
            val reqs = List(count) { idx ->
                val x = 60f + idx * (860f / count)
                val y = 760f + (idx % 3) * 40f
                FaceOverlayGeometry.PillLayoutRequest("f_$idx", Rect(x, y, x + 105f, y + 125f), 205f, 74f, priority = if (idx == 0) 3 else 1)
            }
            val anchors = FaceOverlayGeometry.layoutNamePillAnchors(reqs, vw, vh, 16f, 220f, 260f, 20f, 10f)
            assertEquals(count, anchors.size)
            val boxes = reqs.map { r ->
                val a = anchors[r.faceId]!!
                assertTrue("Pill in safe viewport #$i", a.x >= 19f && a.x + r.pillWidthPx <= vw - 19f && a.y >= 219f && a.y + r.pillHeightPx <= vh - 259f)
                Rect(a.x, a.y, a.x + r.pillWidthPx, a.y + r.pillHeightPx)
            }
            for (a in boxes.indices) {
                for (b in a + 1 until boxes.size) {
                    val iw = min(boxes[a].right, boxes[b].right) - max(boxes[a].left, boxes[b].left)
                    val ih = min(boxes[a].bottom, boxes[b].bottom) - max(boxes[a].top, boxes[b].top)
                    val area = if (iw > 0f && ih > 0f) iw * ih else 0f
                    assertTrue("Zero pill collision in $count-face group #$i (overlap=$area)", area < 1f)
                }
            }
            executed++
        }

        assertEquals(400, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE M10 (400 scenarios): Video Sampling, Thermal Pacing, Age-Band Classification,
    // & 200 Randomized Cover Avatar Quality Tournaments!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun megaSuite10_400VideoSamplingThermalPacingAgeBandAndCoverAvatarTournaments() {
        var executed = 0

        // M10A: 100 Video Sample Timestamp Coverage (0ms .. 3 hours -> strictly ordered, inside duration, bounded count!)
        for (i in 0 until 100) {
            val durMs = when (i) {
                0 -> 0L
                1 -> 350L
                else -> (i * i * 1_200L).coerceAtMost(3L * 3600L * 1000L)
            }
            val times = FaceClusteringEngine.computeVideoSampleTimesUs(durMs)
            assertTrue("Video timestamps #$i bounded (<= 8, got ${times.size})", times.size <= 8)
            for (k in times.indices) {
                assertTrue("Timestamp non-negative", times[k] >= 0L)
                if (durMs > 0L) assertTrue("Timestamp within duration", times[k] <= durMs * 1000L)
                if (k > 0) assertTrue("Timestamps strictly increasing", times[k] > times[k - 1])
            }
            executed++
        }

        // M10B: 50 Thermal Pacing Matrix Tests (thermal 0..4 × charging × powerSave × background)
        for (i in 0 until 50) {
            val thermal = i % 5
            val charging = (i / 5) % 2 == 0
            val powerSave = (i / 10) % 2 == 1
            val bg = (i / 20) % 2 == 0
            val delay = SmartRecognitionManager.computeThermalThrottleDelayMs(thermal, charging, powerSave, bg)
            if (thermal >= 3 && bg) {
                assertEquals("Severe heat in background MUST return pause sentinel", SmartRecognitionManager.THERMAL_PAUSE_SENTINEL_MS, delay)
            } else {
                assertTrue("Non-pause thermal delay must be >= 0 (was $delay)", delay >= 0L)
            }
            executed++
        }

        // M10C: 50 Age-Band Classification Checks (babies vs adults across varied cues & proportions)
        for (i in 0 until 50) {
            val isBaby = (i % 2 == 0)
            val band = if (isBaby) {
                FaceClusteringEngine.classifyFaceAgeBand(
                    cropMlLabels = listOf("Baby" to 0.80f, "Infant" to 0.72f),
                    cropInfantCueMass = 0.25f,
                    bboxWidth = 110f, bboxHeight = 112f, eulerX = 0f,
                    eyeA = FaceClusteringEngine.Point2D(35f, 62f),
                    eyeB = FaceClusteringEngine.Point2D(75f, 62f),
                    nose = FaceClusteringEngine.Point2D(55f, 74f),
                    mouth = FaceClusteringEngine.Point2D(55f, 88f)
                )
            } else {
                FaceClusteringEngine.classifyFaceAgeBand(
                    cropMlLabels = listOf("Smile" to 0.85f, "Beard" to 0.68f),
                    cropInfantCueMass = 0f,
                    bboxWidth = 120f, bboxHeight = 148f, eulerX = 0f,
                    eyeA = FaceClusteringEngine.Point2D(38f, 52f),
                    eyeB = FaceClusteringEngine.Point2D(82f, 52f),
                    nose = FaceClusteringEngine.Point2D(60f, 82f),
                    mouth = FaceClusteringEngine.Point2D(60f, 114f)
                )
            }
            if (isBaby) {
                assertEquals("Baby #$i must classify as INFANT_OR_TODDLER", FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, band)
            } else {
                assertEquals("Adult #$i must classify as STANDARD", FaceClusteringEngine.FaceAgeBand.STANDARD, band)
            }
            executed++
        }

        // M10D: 200 Randomized Cover Avatar Quality Tournaments (clean open-eye portrait ALWAYS crushes degraded candidates!)
        for (i in 0 until 200) {
            val hero = FaceClusteringEngine.computeFaceQualityScore(
                faceWidthPx = 145f + (i % 12) * 15f,
                faceHeightPx = 165f + (i % 12) * 15f,
                imageWidthPx = 1000f,
                eulerY = (i % 6) * 2.2f,
                eulerX = (i % 5) * 2.0f,
                leftEyeOpen = 0.84f + (i % 4) * 0.03f,
                rightEyeOpen = 0.82f + (i % 4) * 0.03f,
                smilingProb = 0.62f + (i % 6) * 0.06f,
                sharpnessScore = 17f + (i % 8) * 2f,
                eulerZ = (i % 5) * 2.5f,
                detectedByMlKit = true,
                landmarkCompletenessCount = 4
            )
            val degraded = when (i % 5) {
                0 -> FaceClusteringEngine.computeFaceQualityScore(390f, 400f, 1000f, 0f, 0f, null, null, null, 42f, 30f, detectedByMlKit = false, landmarkCompletenessCount = 4) // wig BlazeFace-only
                1 -> FaceClusteringEngine.computeFaceQualityScore(340f, 360f, 1000f, 8f, 4f, 0.05f, 0.08f, null, 30f, 4f, detectedByMlKit = true, landmarkCompletenessCount = 3) // sunglasses + phone
                2 -> FaceClusteringEngine.computeFaceQualityScore(360f, 380f, 1000f, 15f, 9f, 0.10f, 0.12f, 0.08f, 18f, 8f, detectedByMlKit = true, landmarkCompletenessCount = 4) // eyes closed
                3 -> FaceClusteringEngine.computeFaceQualityScore(310f, 310f, 1000f, 16f, 8f, null, null, null, 22f, 88f, detectedByMlKit = true, landmarkCompletenessCount = 3) // sideways 88°
                else -> FaceClusteringEngine.computeFaceQualityScore(260f, 280f, 1000f, 32f, 14f, 0.65f, 0.25f, 0.20f, 6.2f, 18f, detectedByMlKit = true, landmarkCompletenessCount = 3) // blurry side-turned
            }
            assertTrue("Cover tournament #$i: clean hero ($hero) must decisively beat degraded ($degraded)", hero > degraded + 0.15f)
            executed++
        }

        assertEquals(400, executed)
    }
}
