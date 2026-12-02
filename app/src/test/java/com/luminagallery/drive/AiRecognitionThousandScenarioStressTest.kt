package com.luminagallery.drive

import androidx.compose.ui.geometry.Rect
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry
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
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * High-volume deterministic stress & variation test suite executing 1,050+ distinct photo,
 * pixel, geometry, orientation (0°..360°), blur/bokeh/motion-smear, billboard/dark-LED
 * pareidolia, multi-pet mask-fit, duplicate-identity, and cover-avatar quality scenarios.
 */
class AiRecognitionThousandScenarioStressTest {

    private fun packRgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r.coerceIn(0, 255)) shl 16) or ((g.coerceIn(0, 255)) shl 8) or (b.coerceIn(0, 255))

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
        return PixelQuality(
            sharpness = sharp,
            contrast = contrast,
            edgeAcuity = sobel[p90],
            minAxisEdge = min(gxArr[p90], gyArr[p90]),
            maxAxisEdge = max(gxArr[p90], gyArr[p90])
        )
    }

    /** Synthesizes a realistic 48×48 photographic face crop (continuous skin shading + eyes + brows + nose + mouth + hair). */
    private fun renderSyntheticFace(
        w: Int = 48,
        h: Int = 48,
        skinBase: Int = 185,
        hairDark: Int = 38,
        bgColor: Int = 92,
        headbandContrast: Boolean = false
    ): IntArray {
        val px = IntArray(w * h)
        val cx = w * 0.5f
        val cy = h * 0.52f
        for (y in 0 until h) {
            for (x in 0 until w) {
                val nx = (x - cx) / (w * 0.36f)
                val ny = (y - cy) / (h * 0.42f)
                val r2 = nx * nx + ny * ny
                var r: Float
                var g: Float
                var b: Float
                if (r2 <= 1.0f) {
                    // Continuous 3D Lambertian skin shading across forehead, cheeks, chin
                    val shade = (1f - 0.28f * r2 - 0.12f * nx).coerceIn(0.55f, 1.08f)
                    r = skinBase * shade
                    g = skinBase * 0.84f * shade
                    b = skinBase * 0.72f * shade
                    // Crisp dark eyebrows
                    val inLeftBrow = x in (w * 0.26f).toInt()..(w * 0.42f).toInt() && y in (h * 0.31f).toInt()..(h * 0.34f).toInt()
                    val inRightBrow = x in (w * 0.58f).toInt()..(w * 0.74f).toInt() && y in (h * 0.31f).toInt()..(h * 0.34f).toInt()
                    // Crisp eyes (sclera + dark iris/pupil)
                    val leDist = hypot((x - w * 0.34f).toDouble(), (y - h * 0.41f).toDouble()).toFloat()
                    val reDist = hypot((x - w * 0.66f).toDouble(), (y - h * 0.41f).toDouble()).toFloat()
                    // Nose bridge & nostrils
                    val noseShadow = abs(x - cx) <= 1.6f && y in (h * 0.46f).toInt()..(h * 0.60f).toInt()
                    // Crisp smile / lips
                    val inMouth = x in (w * 0.36f).toInt()..(w * 0.64f).toInt() && y in (h * 0.68f).toInt()..(h * 0.73f).toInt()
                    when {
                        leDist <= 2.1f || reDist <= 2.1f -> { r = 28f; g = 24f; b = 22f }
                        leDist <= 3.6f || reDist <= 3.6f -> {
                            val sclera = min(232f, skinBase * 1.16f + 26f)
                            r = sclera; g = sclera * 0.98f; b = sclera * 0.96f
                        }
                        inLeftBrow || inRightBrow -> { r = hairDark + 8f; g = hairDark + 4f; b = hairDark.toFloat() }
                        inMouth -> { r = skinBase * 0.78f; g = skinBase * 0.44f; b = skinBase * 0.44f }
                        noseShadow -> { r *= 0.84f; g *= 0.82f; b *= 0.80f }
                    }
                    // Optional high-contrast dark headband across forehead (like Image 3 blurry woman!)
                    if (headbandContrast && y < h * 0.26f) {
                        r = 24f; g = 24f; b = 26f
                    }
                } else {
                    val isHairTop = y < h * 0.55f && r2 <= 1.75f
                    val lightGrad = (0.82f + 0.34f * (x.toFloat() / w) + 0.12f * (y.toFloat() / h)).coerceIn(0.75f, 1.25f)
                    if (isHairTop) {
                        r = hairDark * lightGrad; g = hairDark * 0.88f * lightGrad; b = hairDark * 0.78f * lightGrad
                    } else {
                        r = bgColor * lightGrad; g = bgColor * 1.02f * lightGrad; b = bgColor * 0.96f * lightGrad
                    }
                }
                px[y * w + x] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
            }
        }
        return px
    }

    private fun gaussianBlurRgb(src: IntArray, w: Int, h: Int, sigma: Float): IntArray {
        val radius = max(1, (sigma * 2.5f).roundToInt())
        val kSize = radius * 2 + 1
        val kernel = FloatArray(kSize)
        var kSum = 0f
        for (i in -radius..radius) {
            val v = exp((-(i * i) / (2.0 * sigma * sigma))).toFloat()
            kernel[i + radius] = v
            kSum += v
        }
        for (i in kernel.indices) kernel[i] /= kSum

        val tmp = IntArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var r = 0f; var g = 0f; var b = 0f
                for (d in -radius..radius) {
                    val sx = (x + d).coerceIn(0, w - 1)
                    val p = src[row + sx]
                    val wt = kernel[d + radius]
                    r += ((p ushr 16) and 0xFF) * wt
                    g += ((p ushr 8) and 0xFF) * wt
                    b += (p and 0xFF) * wt
                }
                tmp[row + x] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
            }
        }
        val out = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var r = 0f; var g = 0f; var b = 0f
                for (d in -radius..radius) {
                    val sy = (y + d).coerceIn(0, h - 1)
                    val p = tmp[sy * w + x]
                    val wt = kernel[d + radius]
                    r += ((p ushr 16) and 0xFF) * wt
                    g += ((p ushr 8) and 0xFF) * wt
                    b += (p and 0xFF) * wt
                }
                out[y * w + x] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
            }
        }
        return out
    }

    private fun horizontalMotionBlurRgb(src: IntArray, w: Int, h: Int, length: Int): IntArray {
        val half = max(1, length / 2)
        val out = IntArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var r = 0; var g = 0; var b = 0; var cnt = 0
                for (dx in -half..half) {
                    val sx = (x + dx).coerceIn(0, w - 1)
                    val p = src[row + sx]
                    r += (p ushr 16) and 0xFF
                    g += (p ushr 8) and 0xFF
                    b += p and 0xFF
                    cnt++
                }
                out[row + x] = packRgb(r / cnt, g / cnt, b / cnt)
            }
        }
        return out
    }

    /** Generates a 36-point upright ML Kit FACE contour + brow contours rotated by [angleDeg] around (cx, cy). */
    private fun syntheticFaceContourRotated(
        cx: Float,
        cy: Float,
        rx: Float,
        ry: Float,
        angleDeg: Float
    ): Triple<List<FaceClusteringEngine.Point2D>, List<FaceClusteringEngine.Point2D>, List<FaceClusteringEngine.Point2D>> {
        val rad = Math.toRadians(angleDeg.toDouble())
        val cosA = cos(rad).toFloat()
        val sinA = sin(rad).toFloat()
        fun rot(lx: Float, ly: Float): FaceClusteringEngine.Point2D =
            FaceClusteringEngine.Point2D(cx + lx * cosA - ly * sinA, cy + lx * sinA + ly * cosA)

        // ML Kit FACE contour starts at top-center (index 0, eyebrow height!) and winds clockwise to chin (index 18)
        val face = List(36) { i ->
            val theta = -PI / 2.0 + (2.0 * PI * i / 36.0)
            // Eyebrow-clipped top: top half compressed to 0.72 * ry so refineFaceContourWithFullForehead lifts it!
            val localX = (rx * cos(theta)).toFloat()
            val rawY = sin(theta).toFloat()
            val localY = if (rawY < 0f) ry * 0.72f * rawY else ry * rawY
            rot(localX, localY)
        }
        val leftBrow = List(5) { i -> rot(-rx * (0.55f - i * 0.09f), -ry * 0.45f) }
        val rightBrow = List(5) { i -> rot(rx * (0.19f + i * 0.09f), -ry * 0.45f) }
        return Triple(face, leftBrow, rightBrow)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE 1 (240 scenarios): Billboards, Signs, Dark Red LED Toys, Figurines,
    // Drawings, Hair-Only Wigs, & Animals -> 0% False-Positive Face Detections!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun stressSuite1_240InanimateBillboardDarkLedToyAnimalAndWigScenarios_zeroFalseFaces() {
        var executed = 0
        val rng = Random(1001)

        // 1A. 60 Billboard / street-sign / marquee / typography scenarios (including 2-3 false hits like "FAIR PLAY CASINO"!)
        val signWholeLabels = listOf(
            listOf("Billboard" to 0.84f, "Sign" to 0.78f, "Tree" to 0.75f, "Sky" to 0.72f),
            listOf("Signage" to 0.81f, "Font" to 0.79f, "Text" to 0.74f, "Pole" to 0.65f),
            listOf("Street sign" to 0.88f, "Advertising" to 0.72f, "Building" to 0.70f),
            listOf("Neon sign" to 0.82f, "Darkness" to 0.75f, "Night" to 0.71f),
            listOf("Banner" to 0.76f, "Logo" to 0.70f, "Facade" to 0.66f),
            listOf("Traffic sign" to 0.86f, "Sky" to 0.82f, "Wire" to 0.58f)
        )
        val signCropLabels = listOf(
            listOf("Font" to 0.78f, "Text" to 0.72f),
            listOf("Billboard" to 0.68f, "Sign" to 0.65f),
            listOf("Building" to 0.62f, "Facade" to 0.55f),
            listOf("Sky" to 0.74f, "Tree" to 0.64f, "Pole" to 0.58f),
            emptyList()
        )
        for (i in 0 until 60) {
            val whole = signWholeLabels[i % signWholeLabels.size]
            val crop = signCropLabels[i % signCropLabels.size]
            val falseFaceCount = 1 + (i % 3) // 1, 2, or 3 simultaneous letter hallucinations!
            val confirmedGroup = FaceClusteringEngine.isConfirmedHumanGroupScene(
                gate1FaceCount = falseFaceCount,
                existingHumanCount = 0,
                scenePersonCount = 0,
                sceneRan = true,
                hasWholePhotoHumanOrGroupCue = false
            )
            assertFalse("Billboard scenario #$i with $falseFaceCount false letter hits must NOT be confirmed group", confirmedGroup)

            val relW = 0.05f + (i % 15) * 0.011f // 5%..20.4% width
            val neuralConf = 0.60f + (i % 10) * 0.028f // up to 0.85
            val vetoedByVocab = SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = crop,
                cropImageNetLabels = if (i % 2 == 0) listOf("street sign" to 0.32f) else emptyList(),
                wholePhotoMlKitLabels = whole,
                isConfirmedHumanGroupScene = confirmedGroup,
                neuralFaceConfidence = neuralConf,
                yoloPersonScore = 0f
            )
            val vetoedByPareidolia = FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = relW,
                hasExtremeColorCast = false,
                yoloPersonScore = 0f,
                mlKitHumanConfidence = 0f,
                cropHumanCueMass = 0f,
                detectedByMlKit = (i % 3 == 0),
                hasClassification = false,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = neuralConf,
                isConfirmedHumanGroupScene = confirmedGroup,
                scenePersonCount = 0,
                hasWholePhotoHumanCue = false
            )
            assertTrue("Billboard/sign scenario #$i MUST be rejected (vocab=$vetoedByVocab, pareid=$vetoedByPareidolia)", vetoedByVocab || vetoedByPareidolia)
            executed++
        }

        // 1B. 60 Dark Red / Neon LED Inanimate Objects (Sauron Lego tower, lamps, shadows, spires)
        for (i in 0 until 60) {
            val relW = 0.045f + (i % 16) * 0.009f // 4.5%..18%
            val meanLuma = 8f + (i % 12) * 3.5f // 8..46.5
            val neural = 0.56f + (i % 9) * 0.03f // 0.56..0.80
            val rejected = FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = relW,
                hasExtremeColorCast = true,
                yoloPersonScore = if (i % 5 == 0) 0.25f else 0f,
                mlKitHumanConfidence = if (i % 4 == 0) 0.35f else 0f,
                cropHumanCueMass = 0f,
                detectedByMlKit = (i % 2 == 0),
                hasClassification = false,
                landmarkCompletenessCount = 3 + (i % 2),
                neuralFaceConfidence = neural,
                isConfirmedHumanGroupScene = false,
                cropMeanLuma = meanLuma,
                scenePersonCount = 0,
                hasWholePhotoHumanCue = false
            )
            assertTrue("Dark LED inanimate scenario #$i (relW=$relW, luma=$meanLuma) must be rejected", rejected)
            executed++
        }

        // 1C. 40 Figurines / Toys / Plushies / Statues / Food Faces / Comics
        val fakeCropCases = listOf(
            listOf("Toy" to 0.78f, "Plastic" to 0.70f, "Face" to 0.60f) to listOf("Action figure" to 0.80f, "Toy" to 0.82f),
            listOf("Figurine" to 0.74f, "Anime" to 0.65f, "Hair" to 0.70f) to listOf("Figurine" to 0.78f, "Robot" to 0.62f),
            listOf("Statue" to 0.80f, "Sculpture" to 0.76f) to listOf("Monument" to 0.84f),
            listOf("Flag" to 0.86f, "Eye" to 0.72f) to listOf("People" to 0.85f),
            listOf("Food" to 0.65f, "Cake" to 0.78f, "Smile" to 0.74f) to listOf("Food" to 0.90f),
            listOf("Drawing" to 0.74f, "Sketch" to 0.68f, "Face" to 0.70f) to listOf("Art" to 0.82f),
            listOf("Cartoon" to 0.78f, "Illustration" to 0.72f) to listOf("Comic" to 0.80f),
            listOf("Plush" to 0.82f, "Stuffed toy" to 0.76f) to listOf("Teddy" to 0.80f)
        )
        for (i in 0 until 40) {
            val (cropL, wholeL) = fakeCropCases[i % fakeCropCases.size]
            val vetoed = SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = cropL,
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = wholeL,
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.72f + (i % 5) * 0.04f,
                yoloPersonScore = if (i % 3 == 0) 0f else 0.25f
            )
            assertTrue("Toy/figurine/drawing scenario #$i must be vetoed", vetoed)
            executed++
        }

        // 1D. 40 Animal Faces (Cat, Dog, Parrot, Monkey, Bear, Horse)
        val animalIndices = intArrayOf(88, 90, 281, 207, 372, 294, 339, 340) // macaw, lorikeet, tabby, golden retriever, baboon, brown bear, sorrel, zebra
        for (i in 0 until 40) {
            val idx = animalIndices[i % animalIndices.size]
            val probs = FloatArray(1000).apply { this[idx] = 0.55f + (i % 5) * 0.08f }
            val vetoed = AnimalTaxonomy.isNonHumanFace(
                crop = AnimalTaxonomy.analyze(probs),
                wholePhoto = AnimalTaxonomy.analyze(probs),
                mlKitHumanConfidence = if (i % 4 == 0) 0.30f else 0f,
                hasMlKitCropLabels = true,
                neuralFaceConfidence = 0.78f,
                yoloPersonScore = 0f
            )
            assertTrue("Animal face scenario #$i (idx=$idx) must be vetoed from People", vetoed)
            executed++
        }

        // 1E. 40 Graphic Ink Stencils + Hair-Only Cosplay Wigs (zero facial anatomy)
        for (i in 0 until 20) {
            // Bimodal high-contrast ink stencil on white paper
            val px = IntArray(48 * 48) { pIdx ->
                val x = pIdx % 48; val y = pIdx / 48
                val isInk = (x in (8 + i % 4)..(16 + i % 4) && y in 12..20) ||
                    (x in 30..38 && y in 12..20) ||
                    (y in 32..36 && x in 14..34)
                if (isInk) packRgb(10, 10, 10) else packRgb(245, 245, 245)
            }
            val gm = FaceClusteringEngine.analyzeGraphicFaceCrop(px, 48, 48)
            assertTrue("Synthetic ink stencil #$i must be flagged by graphic analyzer", FaceClusteringEngine.isLikelyDrawnOrGraphicFace(gm))
            executed++
        }
        val wigColors = listOf("Pink", "Blue", "Purple", "Blonde", "Red")
        for (i in 0 until 20) {
            val labels = listOf(
                "Hair" to (0.72f + rng.nextFloat() * 0.25f),
                "Wig" to (0.60f + rng.nextFloat() * 0.30f),
                wigColors[i % wigColors.size] to 0.75f,
                "Flower" to 0.55f
            )
            assertTrue("Pure hair/wig crop #$i without facial anatomy must be caught", SmartObjectVocabulary.isHairOnlyWithoutFaceAnatomy(labels))
            executed++
        }

        assertEquals(240, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE 2 (220 scenarios): Real Portraits, Multi-Person Groups, & Sideways 90°/180°
    // Faces + 360° Contour Forehead Lifting -> 100% True-Positive Recall & Mask Fit!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun stressSuite2_220RealPortraitsSideways90GroupsAnd360Contours_perfectRecallAndMaskFit() {
        var executed = 0

        // 2A. 72 Rotated Face Geometry & Side-Profile checks across ALL 360° orientations (-90°, 90°, 180°, ±30°, 0°)
        val angles = floatArrayOf(0f, -15f, 15f, -30f, 30f, -90f, 90f, 180f)
        for (aIdx in angles.indices) {
            val angleDeg = angles[aIdx]
            val rad = Math.toRadians(angleDeg.toDouble())
            val cosA = cos(rad).toFloat()
            val sinA = sin(rad).toFloat()
            for (scaleStep in 0 until 9) {
                val imgW = 1280f
                val imgH = 1600f
                val faceSize = 72f + scaleStep * 28f // 72px .. 296px
                val cx = 640f
                val cy = 800f
                fun rotPt(lx: Float, ly: Float) = FaceClusteringEngine.Point2D(
                    cx + lx * cosA - ly * sinA,
                    cy + lx * sinA + ly * cosA
                )
                val eyeL = rotPt(-faceSize * 0.20f, -faceSize * 0.14f)
                val eyeR = rotPt(faceSize * 0.20f, -faceSize * 0.14f)
                val nose = rotPt(0f, faceSize * 0.06f)
                val mouth = rotPt(0f, faceSize * 0.28f)
                val halfW = if (abs(angleDeg) >= 60f && abs(angleDeg) <= 120f) faceSize * 0.56f else faceSize * 0.50f
                val halfH = if (abs(angleDeg) >= 60f && abs(angleDeg) <= 120f) faceSize * 0.50f else faceSize * 0.56f
                val isLargeRoll = abs(angleDeg) > 42f

                val frontalValid = FaceClusteringEngine.isHumanFaceGeometryValid(
                    bboxLeft = cx - halfW,
                    bboxTop = cy - halfH,
                    bboxRight = cx + halfW,
                    bboxBottom = cy + halfH,
                    imageWidthPx = imgW,
                    eulerY = (scaleStep % 3) * 8f - 8f,
                    eulerX = (scaleStep % 2) * 6f - 3f,
                    eyeA = eyeL,
                    eyeB = eyeR,
                    nose = nose,
                    mouth = mouth,
                    hasClassification = (scaleStep % 2 == 0),
                    minFacePx = 40f,
                    isGroupPhoto = true,
                    allowPartialForegroundLandmarks = true,
                    allowLargeRoll = isLargeRoll,
                    imageHeightPx = imgH
                )
                assertTrue("Real face at angle=$angleDeg° size=$faceSize MUST pass geometry gate", frontalValid)

                // Verify 3/4 side profile at the exact same rotation angle ALSO passes side-profile recovery!
                val sideOk = FaceClusteringEngine.isSideProfileRecoveryValid(
                    bboxLeft = cx - halfW,
                    bboxTop = cy - halfH,
                    bboxRight = cx + halfW,
                    bboxBottom = cy + halfH,
                    imageWidthPx = imgW,
                    eulerY = 44f,
                    eulerX = 4f,
                    eyeA = eyeL,
                    eyeB = eyeR,
                    nose = nose,
                    mouth = mouth,
                    minFacePx = 46f,
                    imageHeightPx = imgH,
                    allowLargeRoll = isLargeRoll
                )
                assertTrue("Real 3/4 side profile at angle=$angleDeg° size=$faceSize MUST pass recovery gate", sideOk)
                executed++
            }
        }

        // 2B. 48 Sideways 90° & 180° Group Orientation Detection + Horizontal Person Head-Zone Matching
        for (i in 0 until 48) {
            val targetAngle = when (i % 3) {
                0 -> -90f
                1 -> 90f
                else -> 180f
            }
            val jitter = ((i % 7) - 3) * 3.5f
            val rolls = listOf(targetAngle + jitter, targetAngle - jitter * 0.5f)
            assertEquals(
                "Dominant sideways roll must detect $targetAngle° (rolls=$rolls)",
                targetAngle,
                FaceClusteringEngine.detectDominantSidewaysRollAngle(rolls)
            )

            // Lying-down / sideways person box (wide horizontally: pw=0.60, ph=0.20) with head at right end
            val personY = 0.12f + (i % 4) * 0.20f
            val personBox = PersonMemoryEngine.FaceBox(0.18f, personY, 0.78f, (personY + 0.20f).coerceAtMost(0.98f))
            // Face sits in lower half of the horizontal body box (e.g. y = personY + 0.13) -> MUST still match!
            val faceBox = PersonMemoryEngine.FaceBox(0.60f, (personY + 0.08f).coerceAtMost(0.90f), 0.74f, (personY + 0.18f).coerceAtMost(0.98f))
            val score = SemanticSegmentationEngine.bestPersonScoreForFace(
                faceBox = faceBox,
                persons = listOf(SemanticSegmentationEngine.ScenePerson(personBox, 0.86f))
            )
            assertTrue("Horizontal/sideways person head zone #$i must match YOLOv8n person (score=$score)", score >= 0.80f)
            executed++
        }

        // 2C. 60 Full-360° Face Contour Forehead Refinement & Box Fit Validation (0°..354° every 6°!)
        for (step in 0 until 60) {
            val angleDeg = step * 6f
            val cx = 500f
            val cy = 500f
            val rx = 68f
            val ry = 82f
            val (rawFace, leftBrow, rightBrow) = syntheticFaceContourRotated(cx, cy, rx, ry, angleDeg)
            val refined = FaceClusteringEngine.refineFaceContourWithFullForehead(rawFace, leftBrow, rightBrow)
            assertEquals("Refined contour must keep 36 vertices", 36, refined.size)

            // Head-up unit vector in screen space at angleDeg: rotating (0, -1) by angleDeg gives (sin(a), -cos(a))
            val rad = Math.toRadians(angleDeg.toDouble())
            val upX = sin(rad).toFloat()
            val upY = -cos(rad).toFloat()
            val rawTopProj = (rawFace[0].x - cx) * upX + (rawFace[0].y - cy) * upY
            val refTopProj = (refined[0].x - cx) * upX + (refined[0].y - cy) * upY
            assertTrue(
                "Forehead at $angleDeg° must extend along TRUE rotated head-up axis (raw=$rawTopProj -> ref=$refTopProj)",
                refTopProj > rawTopProj + 10f
            )
            // Verify refined contour stays properly bounded & valid for its face box
            val normRef = refined.map { FaceClusteringEngine.Point2D(it.x / 1000f, it.y / 1000f) }
            val rawBox = PersonMemoryEngine.FaceBox(
                left = rawFace.minOf { it.x } / 1000f,
                top = rawFace.minOf { it.y } / 1000f,
                right = rawFace.maxOf { it.x } / 1000f,
                bottom = rawFace.maxOf { it.y } / 1000f
            )
            assertTrue("Refined contour at $angleDeg° must pass isValidFaceContourForBox", FaceClusteringEngine.isValidFaceContourForBox(normRef, rawBox))
            executed++
        }

        // 2D. 40 Synthetic Photographic Face Crops + Group Photos (2..10 people) -> 0% False Rejections!
        for (i in 0 until 40) {
            val skin = 115 + (i % 8) * 16 // wide range of skin tones!
            val hair = 20 + (i % 5) * 28
            val bg = 50 + (i % 7) * 25
            val facePx = renderSyntheticFace(48, 48, skinBase = skin, hairDark = hair, bgColor = bg)
            val gm = FaceClusteringEngine.analyzeGraphicFaceCrop(facePx, 48, 48)
            assertFalse("Photographic face #$i (skin=$skin) must NOT be misclassified as graphic art", FaceClusteringEngine.isLikelyDrawnOrGraphicFace(gm))

            // Multi-person group photo of 2..9 crisp subjects -> ALL stay PRIMARY_SUBJECT!
            val groupSize = 2 + (i % 8)
            val spacing = 0.84f / groupSize
            val fWidth = (spacing * 0.72f).coerceIn(0.068f, 0.14f)
            val inputs = List(groupSize) { g ->
                val l = 0.08f + g * spacing
                FaceClusteringEngine.FaceSalienceInput(
                    index = g,
                    box = PersonMemoryEngine.FaceBox(l, 0.34f, (l + fWidth).coerceAtMost(0.96f), 0.46f),
                    sharpnessScore = 16f + (g % 3) * 2f,
                    edgeAcuityScore = 32f + (g % 3) * 3f,
                    matchedPersonHeight = 0.38f - (g % 2) * 0.04f,
                    absEulerY = (g % 3) * 5f
                )
            }
            val sal = FaceClusteringEngine.classifyFaceSalience(inputs)
            assertTrue("All $groupSize members in real group #$i must stay PRIMARY_SUBJECT", sal.values.all { it == FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT })
            executed++
        }

        assertEquals(220, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE 3 (200 scenarios): Real Pixel Gaussian Bokeh, 1D Horizontal Motion Blur,
    // Sharp Faces, & Background Crowd Salience Stress!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun stressSuite3_200RealBlurBokehMotionSmearAndCrowdSalienceScenarios() {
        var executed = 0

        // 3A. 60 Real Gaussian-blurred out-of-focus bokeh faces (including high-contrast dark headbands!) -> ALL DROPPED!
        for (i in 0 until 60) {
            val skin = 160 + (i % 5) * 16
            val sigma = 2.4f + (i % 6) * 0.45f // real bokeh blur sigma 2.4..4.65
            val sharpFace = renderSyntheticFace(48, 48, skinBase = skin, hairDark = 24, bgColor = 130, headbandContrast = (i % 2 == 0))
            val blurred = gaussianBlurRgb(sharpFace, 48, 48, sigma)
            val q = measureVisualQuality(blurred, 48, 48)
            val relW = 0.065f + (i % 9) * 0.011f // 6.5%..15.3% width
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = relW * 1280f,
                faceHeightPx = relW * 1420f,
                imageWidthPx = 1280f,
                sharpnessScore = q.sharpness,
                contrastScore = q.contrast,
                isGroupPhoto = true,
                imageHeightPx = 1600f,
                edgeAcuityScore = q.edgeAcuity,
                minAxisEdgeAcuity = q.minAxisEdge,
                maxAxisEdgeAcuity = q.maxAxisEdge
            )
            assertTrue("Bokeh blurred face #$i (sigma=$sigma, sharp=${q.sharpness}, edge=${q.edgeAcuity}, c=${q.contrast}) must be DROPPED", dropped)
            executed++
        }

        // 3B. 50 Real 1D horizontal motion-blurred edge walkers -> ALL DROPPED!
        for (i in 0 until 50) {
            val skin = 140 + (i % 5) * 18
            val smearLen = 9 + (i % 6) * 2 // 9..19px horizontal walking smear across 48px crop!
            val sharpFace = renderSyntheticFace(48, 48, skinBase = skin, hairDark = 45, bgColor = 105)
            val smeared = horizontalMotionBlurRgb(sharpFace, 48, 48, smearLen)
            val q = measureVisualQuality(smeared, 48, 48)
            val relW = 0.075f + (i % 8) * 0.011f // 7.5%..15.2%
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = relW * 1280f,
                faceHeightPx = relW * 1420f,
                imageWidthPx = 1280f,
                sharpnessScore = q.sharpness,
                contrastScore = q.contrast,
                isGroupPhoto = true,
                imageHeightPx = 1600f,
                edgeAcuityScore = q.edgeAcuity,
                minAxisEdgeAcuity = q.minAxisEdge,
                maxAxisEdgeAcuity = q.maxAxisEdge
            )
            assertTrue("Motion-smeared walker #$i (len=$smearLen, sharp=${q.sharpness}, edge=${q.edgeAcuity}, gx/gy=${q.minAxisEdge}/${q.maxAxisEdge}) must be DROPPED", dropped)
            executed++
        }

        // 3C. 50 Sharp crisp faces across varied skin tones, backgrounds, & sizes -> 100% KEPT!
        for (i in 0 until 50) {
            val skin = 115 + (i % 7) * 18
            val hair = 22 + (i % 5) * 22
            val bg = 60 + (i % 6) * 24
            val sharpFace = renderSyntheticFace(48, 48, skinBase = skin, hairDark = hair, bgColor = bg)
            val q = measureVisualQuality(sharpFace, 48, 48)
            val relW = 0.065f + (i % 10) * 0.022f // 6.5%..26%
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = relW * 1280f,
                faceHeightPx = relW * 1420f,
                imageWidthPx = 1280f,
                sharpnessScore = q.sharpness,
                contrastScore = q.contrast,
                isGroupPhoto = true,
                imageHeightPx = 1600f,
                edgeAcuityScore = q.edgeAcuity,
                minAxisEdgeAcuity = q.minAxisEdge,
                maxAxisEdgeAcuity = q.maxAxisEdge
            )
            assertFalse("Crisp sharp face #$i (sharp=${q.sharpness}, edge=${q.edgeAcuity}, c=${q.contrast}) must SURVIVE", dropped)
            executed++
        }

        // 3D. 40 Crowded Foreground + Background Bystander Salience Variations (including babies!)
        for (i in 0 until 40) {
            val fg1 = FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.32f, 0.35f, 0.44f, 0.48f),
                sharpnessScore = 18f + (i % 6), edgeAcuityScore = 36f + (i % 5) * 2f, matchedPersonHeight = 0.44f, absEulerY = 5f
            )
            val fg2 = FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.48f, 0.36f, 0.59f, 0.49f),
                sharpnessScore = 17f + (i % 5), edgeAcuityScore = 34f + (i % 5) * 2f, matchedPersonHeight = 0.40f, absEulerY = 8f
            )
            val bgTurned = FaceClusteringEngine.FaceSalienceInput(
                index = 2, box = PersonMemoryEngine.FaceBox(0.68f, 0.40f, 0.735f, 0.455f),
                sharpnessScore = 12f + (i % 4), edgeAcuityScore = 24f, matchedPersonHeight = 0.22f, absEulerY = 26f + (i % 10)
            )
            val bgEdgeBlur = FaceClusteringEngine.FaceSalienceInput(
                index = 3, box = PersonMemoryEngine.FaceBox(0.87f, 0.42f, 0.96f, 0.52f),
                sharpnessScore = 7.5f + (i % 4) * 0.7f, edgeAcuityScore = 18f, matchedPersonHeight = 0.30f, absEulerY = 18f
            )
            val babyHeld = FaceClusteringEngine.FaceSalienceInput(
                index = 4, box = PersonMemoryEngine.FaceBox(0.41f, 0.52f, 0.468f, 0.585f),
                sharpnessScore = 17f, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, edgeAcuityScore = 33f, matchedPersonHeight = 0.16f
            )
            val res = FaceClusteringEngine.classifyFaceSalience(listOf(fg1, fg2, bgTurned, bgEdgeBlur, babyHeld))
            assertEquals("FG1 #$i must be PRIMARY", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, res[0])
            assertEquals("FG2 #$i must be PRIMARY", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, res[1])
            assertEquals("Turned bg guy #$i must be PASSERBY", FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, res[2])
            assertEquals("Edge blur walker #$i must be PASSERBY", FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, res[3])
            assertEquals("Held baby #$i must remain PRIMARY", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, res[4])
            executed++
        }

        assertEquals(200, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE 4 (240 scenarios): Multi-Pet Localization, Bird/Cat/Dog/Rabbit Silhouettes,
    // Person Hand/Hair Subtraction, & Domestic vs Wildlife Gating!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun stressSuite4_240AnimalsBirdsSilhouettesPersonMaskSubtractionAndSpeciesGating() {
        var executed = 0

        // 4A. 60 Synthetic Pixel Animal Mask Refinements + Moore Outer Contour Fit Tests
        //     (parrots on hands, parrots on shoulders, 2 side-by-side birds, tabby on cyan bed, dark cat on dark rug)
        val w = 56
        val h = 56
        for (i in 0 until 60) {
            val mode = i % 4
            val shift = (i / 4) % 5 - 2
            val aProbs = FloatArray(w * h)
            val pProbs = FloatArray(w * h)
            val oaProbs = FloatArray(w * h)
            val rgb = IntArray(w * h)

            val petL = (12 + shift).coerceIn(8, 18)
            val petR = (30 + shift).coerceIn(26, 36)
            val petT = 12
            val petB = 34

            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    val inPet = x in petL..petR && y in petT..petB
                    val inHandOrHair = when (mode) {
                        0 -> x in (petL - 2)..(petR + 8) && y in (petB + 1)..(h - 6) // hand underneath parrot
                        1 -> x in (petR + 1)..(w - 5) && y in 8..(h - 10) // Sara's hair right beside parrot
                        2 -> false // two birds side by side!
                        else -> false // gray cat + cyan bed rim
                    }
                    val inSecondBird = mode == 2 && x in (petR + 2)..(w - 6) && y in 14..36
                    val inCyanRim = mode == 3 && x in (petR + 1)..(petR + 9) && y in 10..38

                    rgb[idx] = when {
                        inPet && mode == 3 -> packRgb(118, 118, 120) // tabby gray cat
                        inPet -> packRgb(52 + (i % 20), 174, 62) // vivid green parrot
                        inSecondBird -> packRgb(48, 165, 58) // second green parrot
                        inHandOrHair && mode == 0 -> packRgb(206, 158, 132) // warm human hand
                        inHandOrHair && mode == 1 -> packRgb(96, 66, 52) // brown hair
                        inCyanRim -> packRgb(85, 204, 232) // bright cyan bed rim
                        else -> packRgb(132, 138, 144) // neutral background
                    }
                    aProbs[idx] = when {
                        inPet -> 0.88f
                        inHandOrHair -> 0.52f // neural bleed onto hand/hair!
                        inSecondBird -> 0.44f // slight bleed onto peer bird
                        inCyanRim -> 0.60f // neural bleed onto cyan bed rim!
                        else -> 0.04f
                    }
                    pProbs[idx] = if (inHandOrHair) 0.40f + (i % 3) * 0.08f else 0.04f
                    oaProbs[idx] = if (inSecondBird) 0.86f else 0f
                }
            }
            val refined = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(aProbs, pProbs, oaProbs, rgb, w, h)
            val contour = FaceClusteringEngine.traceMaskOuterContour(
                mask = refined,
                width = w,
                height = h,
                threshold = 0.48f,
                seedX = (petL + petR) / 2,
                seedY = (petT + petB) / 2,
                targetVertexCount = 48
            )
            assertTrue("Animal contour #$i (mode=$mode) must produce >= 20 vertices", contour.size >= 20)
            val maxX = contour.maxOf { it.x }
            val maxY = contour.maxOf { it.y }
            when (mode) {
                0 -> assertTrue("Parrot contour #$i must NOT bleed down into human hand (maxY=$maxY <= ${petB + 3})", maxY <= petB + 3f)
                1 -> assertTrue("Parrot contour #$i must NOT bleed right into human hair (maxX=$maxX <= ${petR + 3})", maxX <= petR + 3f)
                2 -> assertTrue("Left parrot #$i must stay separated from right peer parrot (maxX=$maxX <= ${petR + 4})", maxX <= petR + 4f)
                3 -> assertTrue("Tabby cat #$i must trim bright cyan bed rim (maxX=$maxX <= ${petR + 4})", maxX <= petR + 4f)
            }
            executed++
        }

        // 4B. 60 Tier-2 Fallback Silhouette Scenarios with `excludedPixelMask` (hair, hand, arm) -> ZERO Human Wrap!
        for (i in 0 until 60) {
            val petOnLeft = (i % 2 == 0)
            val px = IntArray(w * h)
            val mask = FloatArray(w * h)
            val petL = if (petOnLeft) 10 else 30
            val petR = if (petOnLeft) 28 else 46
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    val isPet = x in petL..petR && y in 14..36
                    val isHuman = if (petOnLeft) {
                        (x in 31..50 && y in 8..46) || (x in 10..44 && y in 39..52)
                    } else {
                        (x in 6..27 && y in 8..46) || (x in 12..46 && y in 39..52)
                    }
                    if (isHuman) mask[idx] = 0.85f
                    px[idx] = when {
                        isPet -> packRgb(56, 182 - (i % 30), 68)
                        isHuman -> packRgb(195, 148, 122)
                        else -> packRgb(44, 48, 52)
                    }
                }
            }
            val pts = FaceClusteringEngine.extractFallbackSubjectContour(
                pixels = px,
                width = w,
                height = h,
                innerLeft = 6,
                innerTop = 8,
                innerRight = 50,
                innerBottom = 50,
                targetVertexCount = 48,
                excludedPixelMask = mask
            )
            assertTrue("Fallback pet contour #$i must return valid silhouette", pts.size >= 12)
            val avgX = pts.map { it.x }.average().toFloat()
            val maxY = pts.maxOf { it.y }
            if (petOnLeft) {
                assertTrue("Left-side pet fallback #$i centroid ($avgX) must stay on left pet (<= 30)", avgX <= 30f)
            } else {
                assertTrue("Right-side pet fallback #$i centroid ($avgX) must stay on right pet (>= 28)", avgX >= 28f)
            }
            assertTrue("Fallback pet #$i must NEVER wrap down over masked hand (maxY=$maxY <= 41)", maxY <= 41f)
            executed++
        }

        // 4C. 60 Zoomed Search Crop & Sub-Window Localization Scenarios (giant legacy tiles + selfies + portraits)
        for (i in 0 until 60) {
            val faceOnRight = (i % 2 == 0)
            val humanFace = if (faceOnRight) {
                PersonMemoryEngine.FaceBox(0.50f + (i % 4) * 0.03f, 0.25f, 0.88f, 0.48f)
            } else {
                PersonMemoryEngine.FaceBox(0.08f, 0.25f, 0.44f - (i % 4) * 0.02f, 0.48f)
            }
            val giantTile = PersonMemoryEngine.FaceBox(0.03f, 0f, 0.97f, 0.58f)
            val zoomCrops = SemanticSegmentationEngine.computeZoomedAnimalSearchCrops(giantTile, listOf(humanFace))
            assertTrue("Zoom crops #$i must not be empty", zoomCrops.isNotEmpty())
            val bands = SemanticSegmentationEngine.computeMultiPetZoomSearchBands(listOf(humanFace))
            assertTrue("Zoom bands #$i must not be empty", bands.isNotEmpty())
            val subWins = PetRecognitionEngine.computeRefinementSubWindows(giantTile, listOf(humanFace))
            assertTrue("Sub-windows #$i must avoid human face center", subWins.isNotEmpty() && subWins.none { PersonMemoryEngine.containsPoint(it, humanFace.centerX, humanFace.centerY) })
            executed++
        }

        // 4D. 60 Domestic Pets vs Wildlife Species Gate Scenarios
        val domesticSamples = listOf(
            Triple(281, PetRecognitionEngine.PetSpecies.CAT, listOf("Cat" to 0.85f)),
            Triple(207, PetRecognitionEngine.PetSpecies.DOG, listOf("Dog" to 0.88f)),
            Triple(90, PetRecognitionEngine.PetSpecies.BIRD, listOf("Bird" to 0.80f, "Parrot" to 0.76f)),
            Triple(88, PetRecognitionEngine.PetSpecies.BIRD, listOf("Bird" to 0.82f)),
            Triple(330, PetRecognitionEngine.PetSpecies.RABBIT, listOf("Rabbit" to 0.80f)),
            Triple(333, PetRecognitionEngine.PetSpecies.SMALL_PET, listOf("Hamster" to 0.80f))
        )
        val wildSamples = listOf(
            291 to listOf("Lion" to 0.86f), // lion
            269 to listOf("Wolf" to 0.84f), // timber wolf
            372 to listOf("Monkey" to 0.85f), // baboon
            294 to listOf("Bear" to 0.86f), // brown bear
            24 to listOf("Owl" to 0.84f), // great grey owl
            99 to listOf("Goose" to 0.82f) // goose
        )
        for (i in 0 until 30) {
            val (idx, expectedSpecies, ml) = domesticSamples[i % domesticSamples.size]
            val probs = FloatArray(1000).apply { this[idx] = 0.78f + (i % 4) * 0.04f }
            val det = PetRecognitionEngine.detectDomesticPet(probs, AnimalTaxonomy.analyze(probs), ml, isLocalizedCrop = true)
            assertEquals("Domestic pet #$i (idx=$idx) must detect $expectedSpecies", expectedSpecies, det?.species)
            executed++
        }
        for (i in 0 until 30) {
            val (idx, ml) = wildSamples[i % wildSamples.size]
            val probs = FloatArray(1000).apply { this[idx] = 0.82f }
            val det = PetRecognitionEngine.detectDomesticPet(probs, AnimalTaxonomy.analyze(probs), ml, isLocalizedCrop = true)
            assertNull("Wildlife #$i (idx=$idx) must NEVER become a domestic pet", det)
            executed++
        }

        assertEquals(240, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE 5 (200 scenarios): Duplicate-Identity Elimination, Cover Avatar Quality
    // Tournaments, & Collision-Free Multi-Face Overlay Pill Layout!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun stressSuite5_200DuplicateIdentityCoverQualityAndOverlayPillLayoutScenarios() {
        var executed = 0
        val rng = Random(2026)

        // 5A. 80 Randomized Duplicate-Identity Cluster Scenarios -> Always Converges to 1 Unique Cluster!
        val names = listOf("Sara ❤️", "Corné", "Cinthy", "Arjo", "Bernice", "muis", "Papa", "sanne")
        for (i in 0 until 80) {
            val baseName = names[i % names.size]
            val dupCount = 2 + (i % 4) // 2..5 duplicates of the same person!
            val clusters = ArrayList<PersonMemoryEngine.ActiveClusterSnapshot>()
            for (d in 0 until dupCount) {
                val sharesMem = (d % 2 == 0)
                val nameVariant = when (d % 3) {
                    0 -> baseName
                    1 -> "  ${baseName.uppercase()}  "
                    else -> baseName.lowercase()
                }
                clusters.add(
                    PersonMemoryEngine.ActiveClusterSnapshot(
                        personId = "p_${i}_$d",
                        memoryId = if (sharesMem) "mem_$i" else "mem_alt_${i}_$d",
                        name = nameVariant,
                        isFavorite = (d == 0 || sharesMem),
                        isHidden = false,
                        coverFaceId = "f_${i}_$d",
                        coverPhotoId = "photo_${d % 2}", // intentionally collide on same photo!
                        sampleCount = if (d == 0) 15 + (i % 20) else 1 + (d % 3),
                        photoIds = setOf("photo_${d % 2}", "photo_unique_$d"),
                        entityKind = PersonClusterEntity.KIND_HUMAN
                    )
                )
            }
            // Add a pet with the exact same name -> MUST remain separate!
            clusters.add(
                PersonMemoryEngine.ActiveClusterSnapshot(
                    personId = "pet_$i",
                    memoryId = null,
                    name = baseName,
                    isFavorite = false,
                    isHidden = false,
                    coverFaceId = "fp_$i",
                    coverPhotoId = "photo_pet",
                    sampleCount = 4,
                    photoIds = setOf("photo_pet"),
                    entityKind = PersonClusterEntity.KIND_PET_CAT
                )
            )
            val merges = PersonMemoryEngine.planDuplicateIdentityMerges(clusters.shuffled(rng))
            assertEquals("Scenario #$i with $dupCount duplicates must schedule ${dupCount - 1} merges", dupCount - 1, merges.size)
            assertTrue("All merges in #$i must target the largest human cluster p_${i}_0", merges.all { it.targetPersonId == "p_${i}_0" })
            assertTrue("Pet with same name in #$i must NEVER merge with human", merges.none { it.sourcePersonId == "pet_$i" })
            executed++
        }

        // 5B. 60 Cover Avatar Quality Tournaments (clean smiling open-eye vs wig/sunglasses/tilted/blurry/blinking!)
        for (i in 0 until 60) {
            val cleanPortrait = FaceClusteringEngine.computeFaceQualityScore(
                faceWidthPx = 140f + (i % 10) * 14f,
                faceHeightPx = 160f + (i % 10) * 14f,
                imageWidthPx = 1000f,
                eulerY = (i % 5) * 2.5f,
                eulerX = (i % 4) * 2.0f,
                leftEyeOpen = 0.82f + (i % 4) * 0.04f,
                rightEyeOpen = 0.80f + (i % 4) * 0.04f,
                smilingProb = 0.65f + (i % 5) * 0.07f,
                sharpnessScore = 16f + (i % 6) * 2f,
                eulerZ = (i % 5) * 2.5f,
                detectedByMlKit = true,
                landmarkCompletenessCount = 4
            )
            val badCandidate = when (i % 4) {
                0 -> FaceClusteringEngine.computeFaceQualityScore( // giant BlazeFace-only wig crop
                    380f, 400f, 1000f, 0f, 0f, null, null, null, 45f, 28f, detectedByMlKit = false, landmarkCompletenessCount = 4
                )
                1 -> FaceClusteringEngine.computeFaceQualityScore( // sunglasses + phone over mouth
                    340f, 360f, 1000f, 6f, 4f, 0.08f, 0.10f, null, 32f, 3f, detectedByMlKit = true, landmarkCompletenessCount = 3
                )
                2 -> FaceClusteringEngine.computeFaceQualityScore( // blinking mid-sneeze close-up
                    350f, 380f, 1000f, 14f, 8f, 0.12f, 0.16f, 0.10f, 18f, 6f, detectedByMlKit = true, landmarkCompletenessCount = 4
                )
                else -> FaceClusteringEngine.computeFaceQualityScore( // sideways 90° unverified crop
                    290f, 290f, 1000f, 18f, 10f, null, null, null, 24f, 90f, detectedByMlKit = true, landmarkCompletenessCount = 3
                )
            }
            assertTrue(
                "Cover tournament #$i: clean portrait ($cleanPortrait) must decisively outrank bad candidate ($badCandidate)",
                cleanPortrait > badCandidate + 0.18f
            )
            executed++
        }

        // 5C. 60 Group Photo Floating Pill Layout Stress Tests (2..8 faces packed together -> ZERO pill overlaps!)
        for (i in 0 until 60) {
            val count = 2 + (i % 7) // 2..8 people
            val viewportW = 1080f
            val viewportH = 2340f
            val requests = List(count) { idx ->
                val x = 80f + (idx * (840f / count))
                val y = 780f + (idx % 2) * 35f
                FaceOverlayGeometry.PillLayoutRequest(
                    faceId = "f_$idx",
                    faceRect = Rect(x, y, x + 120f, y + 140f),
                    pillWidthPx = 220f,
                    pillHeightPx = 80f,
                    priority = if (idx == 0) 3 else 1
                )
            }
            val anchors = FaceOverlayGeometry.layoutNamePillAnchors(
                requests = requests,
                viewportWidth = viewportW,
                viewportHeight = viewportH,
                gapPx = 18f,
                topSafePx = 220f,
                bottomSafePx = 260f,
                sideMarginPx = 24f,
                pillSpacingPx = 12f
            )
            assertEquals("Every face in group #$i must receive a pill anchor", count, anchors.size)
            val placed = requests.map { req ->
                val a = anchors[req.faceId]!!
                assertTrue("Pill X in viewport bounds", a.x >= 23f && a.x + req.pillWidthPx <= viewportW - 23f)
                assertTrue("Pill Y in safe bounds", a.y >= 219f && a.y + req.pillHeightPx <= viewportH - 259f)
                Rect(a.x, a.y, a.x + req.pillWidthPx, a.y + req.pillHeightPx)
            }
            for (a in 0 until placed.size) {
                for (b in a + 1 until placed.size) {
                    val interW = min(placed[a].right, placed[b].right) - max(placed[a].left, placed[b].left)
                    val interH = min(placed[a].bottom, placed[b].bottom) - max(placed[a].top, placed[b].top)
                    val overlap = if (interW > 0f && interH > 0f) interW * interH else 0f
                    assertTrue("Pills $a & $b in $count-person group #$i must not collide (overlap=$overlap)", overlap < 1f)
                }
            }
            executed++
        }

        assertEquals(200, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // DEDICATED REGRESSION SUITE: Exact User Screenshots A & B + Sideways Fallback Mask
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun userScreenshotRegressions_fairPlayBillboardAndSidewaysFourFriendsMaskFit() {
        // Screenshot A: "FAIR PLAY CASINO" billboard in fog with trees & power lines
        // Two simultaneous letter false hits ("F" + "FAIR") MUST NOT flip confirmedHumanGroupScene=true,
        // and BOTH must be vetoed cleanly with 0 detected faces!
        val confirmedBillboardGroup = FaceClusteringEngine.isConfirmedHumanGroupScene(
            gate1FaceCount = 2,
            existingHumanCount = 0,
            scenePersonCount = 0,
            sceneRan = true,
            hasWholePhotoHumanOrGroupCue = false
        )
        assertFalse("2 false hits on FAIR PLAY CASINO billboard must NEVER become confirmed group", confirmedBillboardGroup)
        val billboardWhole = listOf("Billboard" to 0.86f, "Sign" to 0.81f, "Tree" to 0.78f, "Sky" to 0.84f)
        for ((letterName, relW, neural) in listOf(Triple("F", 0.075f, 0.72f), Triple("FAIR", 0.135f, 0.79f))) {
            val vocabVeto = SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Font" to 0.76f, "Sign" to 0.68f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = billboardWhole,
                isConfirmedHumanGroupScene = confirmedBillboardGroup,
                neuralFaceConfidence = neural,
                yoloPersonScore = 0f
            )
            val pareidoliaVeto = FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = relW,
                hasExtremeColorCast = false,
                yoloPersonScore = 0f,
                mlKitHumanConfidence = 0f,
                cropHumanCueMass = 0f,
                detectedByMlKit = false,
                hasClassification = false,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = neural,
                isConfirmedHumanGroupScene = confirmedBillboardGroup,
                scenePersonCount = 0,
                hasWholePhotoHumanCue = false
            )
            assertTrue("Billboard letter '$letterName' MUST be rejected", vocabVeto && pareidoliaVeto)
        }

        // Screenshot B: 4 friends lying sideways (-90°) on grass by a lake
        // 1. Dominant sideways roll detected from initial 2 hits -> triggers rotated tiled group pass for all 4!
        assertEquals(
            -90f,
            FaceClusteringEngine.detectDominantSidewaysRollAngle(listOf(-88f, -92f))
        )
        // 2. All 4 horizontal person boxes match their sideways heads cleanly
        val persons = listOf(
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.18f, 0.22f, 0.56f, 0.36f), 0.88f),
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.20f, 0.38f, 0.58f, 0.51f), 0.86f),
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.42f, 0.45f, 0.82f, 0.58f), 0.87f),
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.22f, 0.57f, 0.78f, 0.74f), 0.90f)
        )
        val fourHeads = listOf(
            PersonMemoryEngine.FaceBox(0.38f, 0.27f, 0.52f, 0.35f),
            PersonMemoryEngine.FaceBox(0.42f, 0.41f, 0.55f, 0.49f),
            PersonMemoryEngine.FaceBox(0.67f, 0.49f, 0.80f, 0.56f),
            PersonMemoryEngine.FaceBox(0.62f, 0.62f, 0.76f, 0.70f)
        )
        for ((idx, head) in fourHeads.withIndex()) {
            val score = SemanticSegmentationEngine.bestPersonScoreForFace(head, persons)
            assertTrue("Sideways friend #${idx + 1} head must match horizontal YOLOv8n person (score=$score)", score >= 0.85f)
        }

        // 3. Fallback silhouette mask on sideways human box MUST NOT lift upward by 1.18x onto shoulders/neck,
        //    whereas upright human box MUST lift crown smoothly over full forehead!
        val sidewaysRect = Rect(360f, 520f, 520f, 640f) // width=160 > height=120 * 1.06
        val sidewaysSilhouette = FaceOverlayGeometry.generateAnatomicalFaceSilhouette(sidewaysRect, isPet = false)
        assertTrue("Sideways fallback silhouette must stay within vertical box bounds (no upward shoulder spill!)",
            sidewaysSilhouette.minOf { it.y } >= sidewaysRect.top &&
                sidewaysSilhouette.maxOf { it.y } <= sidewaysRect.bottom
        )
        val uprightRect = Rect(360f, 520f, 480f, 670f) // width=120, height=150
        val uprightSilhouette = FaceOverlayGeometry.generateAnatomicalFaceSilhouette(uprightRect, isPet = false)
        assertTrue("Upright fallback silhouette must still lift crown above top eyebrow box edge",
            uprightSilhouette.minOf { it.y } < uprightRect.top - 8f
        )
    }
}
