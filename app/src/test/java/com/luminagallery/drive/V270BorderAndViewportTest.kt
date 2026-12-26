package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.MediaViewportPhotoClassifier
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectSaliencyScorer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V270BorderAndViewportTest {

    @Test
    fun canonicalBilateralCompletion_mirrorsLeftHalfIntoMissingRightWithoutBlackPixels() {
        // Construct a 100x100 bright skin-toned source representing the right side of a face
        val srcW = 60
        val srcH = 120
        val srcPx = IntArray(srcW * srcH) { (0xFF shl 24) or (210 shl 16) or (165 shl 8) or 140 }
        // Shift left half offscreen: tx = +46 means u < 46 maps to sx < 0 (out-of-bounds!).
        val out = FaceEmbeddingEngine.canonicalBilateralCompletePixels(
            srcPx = srcPx,
            srcW = srcW,
            srcH = srcH,
            outSize = 112,
            adjA = 1.0f,
            adjB = 0.0f,
            adjTx = 46f,
            adjTy = 0f,
            adjDet = 1.0f
        )
        assertEquals(112 * 112, out.size)
        var blackPixels = 0
        for (px in out) {
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            if (r == 0 && g == 0 && b == 0) blackPixels++
        }
        assertEquals("Canonical bilateral completion must leave zero black-slab pixels", 0, blackPixels)
        // Spot-check mirrored pixel (u=10 mirrored from u=101)
        val mirrPx = out[56 * 112 + 10]
        assertEquals(210, (mirrPx ushr 16) and 0xFF)
        assertEquals(165, (mirrPx ushr 8) and 0xFF)
    }

    @Test
    fun borderFaceGeometry_acceptsMidlineCut40PercentWithSingleMouthCorner() {
        // Simulate 42% visible left-edge face cut just right of nose midline on a 920x1638 photo
        // Clamped visible box: [0, 700, 96, 1000] (w=96, h=300, unclippedWidth=220)
        // Off-frame left eye at -48, visible right eye at +48, nose at -4 (just past x=0),
        // mouthLeft at -36, mouthRight at +38 (inside frame!).
        val valid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 0f,
            bboxTop = 700f,
            bboxRight = 96f,
            bboxBottom = 1000f,
            imageWidthPx = 920f,
            eulerY = 4f,
            eulerX = 0f,
            eyeA = FaceClusteringEngine.Point2D(-48f, 800f),
            eyeB = FaceClusteringEngine.Point2D(48f, 800f),
            nose = FaceClusteringEngine.Point2D(-4f, 860f),
            mouth = FaceClusteringEngine.Point2D(1f, 920f),
            hasClassification = true,
            minFacePx = 40f,
            isGroupPhoto = true,
            allowPartialForegroundLandmarks = true,
            imageHeightPx = 1638f,
            allowNeuralProfileGeometry = true,
            unclippedWidthPx = 220f,
            mouthLeft = FaceClusteringEngine.Point2D(-36f, 920f),
            mouthRight = FaceClusteringEngine.Point2D(38f, 920f)
        )
        assertTrue("42% midline-cut foreground face must pass Gate 1 geometry", valid)
    }

    @Test
    fun bodyMaskDepthAndSaliency_inheritInteriorTorsoForVerifiedBorderOwner() {
        val mw = 40
        val mh = 40
        // Depth map: column 0..2 (x < 0.075) corrupted to 0.25, interior torso 0.72
        val depthMap = FloatArray(mw * mh) { idx ->
            val x = idx % mw
            if (x <= 2) 0.25f else 0.72f
        }
        // Saliency map: edge 0..2 collapsed to 0.03, interior torso 0.88
        val salMap = FloatArray(mw * mh) { idx ->
            val x = idx % mw
            if (x <= 2) 0.03f else 0.88f
        }
        val personMask = FloatArray(20 * 20) { 0.92f }
        val borderPerson = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0f, 0.30f, 0.22f, 0.85f),
            score = 0.85f,
            mask = personMask,
            maskWidth = 20,
            maskHeight = 20
        )
        val borderFace = PersonMemoryEngine.FaceBox(0f, 0.32f, 0.06f, 0.48f)

        val inheritedDepth = DepthSubjectScorer.scoreFaceDepthWithMask(depthMap, mw, mh, borderFace, borderPerson)
        assertTrue("Expected border face to inherit interior torso depth (~0.72), got $inheritedDepth", inheritedDepth >= 0.65f)

        val inheritedSal = SubjectSaliencyScorer.scoreFaceSaliencyDetailed(
            mask = salMap, maskWidth = mw, maskHeight = mh,
            box = borderFace, person = borderPerson,
            depthMap = depthMap, depthWidth = mw, depthHeight = mh
        )
        assertTrue("Expected border face to inherit interior torso saliency (>=0.65 vs old ~0.14), got ${inheritedSal.combined}", inheritedSal.combined >= 0.65f)

        // Contrast: interior unverified face (no border zone) MUST keep strict faceDepth + 0.12 cap!
        val bgFace = PersonMemoryEngine.FaceBox(0.40f, 0.32f, 0.46f, 0.48f)
        val bgDepth = FloatArray(mw * mh) { idx -> if ((idx / mw) < 20) 0.25f else 0.72f }
        val cappedBgDepth = DepthSubjectScorer.scoreFaceDepthWithMask(bgDepth, mw, mh, bgFace, borderPerson.copy(box = PersonMemoryEngine.FaceBox(0.35f, 0.30f, 0.55f, 0.85f)))
        assertTrue("Non-border background head must remain capped <= 0.38, got $cappedBgDepth", cappedBgDepth <= 0.38f)
    }

    @Test
    fun otsuDepthSplit_keepsTwoArmsLengthSelfieFacesInForegroundPlane() {
        val analysis = DepthSubjectScorer.analyzePersonRelativeDepthPlanes(floatArrayOf(0.80f, 0.52f))
        assertTrue("Arm's-length 2-person selfie (0.80 vs 0.52) must keep both in foreground", analysis.inForegroundPlane[0] && analysis.inForegroundPlane[1])

        val genuineBg = DepthSubjectScorer.analyzePersonRelativeDepthPlanes(floatArrayOf(0.82f, 0.28f))
        assertTrue("Genuine foreground vs distant background (0.82 vs 0.28) must split", genuineBg.inForegroundPlane[0] && !genuineBg.inForegroundPlane[1])
    }

    @Test
    fun mediaViewportClassifier_distinguishesPhotoWithChromeFromFlatUi() {
        val w = 96
        val h = 160
        // Natural multi-orientation textured photo with thin top/bottom dark OS bars
        val photoPx = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                if (y < 10 || y >= h - 14) {
                    photoPx[y * w + x] = (0xFF shl 24) or (12 shl 16) or (12 shl 8) or 14
                } else {
                    val v1 = (kotlin.math.sin(x * 0.23 + y * 0.17) * 55 + 128).toInt().coerceIn(0, 255)
                    val v2 = (kotlin.math.cos(x * 0.31 - y * 0.29) * 55 + 128).toInt().coerceIn(0, 255)
                    val v3 = (kotlin.math.sin((x - y) * 0.19) * 55 + 128).toInt().coerceIn(0, 255)
                    photoPx[y * w + x] = (0xFF shl 24) or (v1 shl 16) or (v2 shl 8) or v3
                }
            }
        }
        val photoRes = MediaViewportPhotoClassifier.analyzePixels(photoPx, w, h)
        assertTrue("Natural photo with thin dark OS bars must pass viewport check: $photoRes", photoRes.looksLikeRealPhotoCanvas)
        assertTrue("Should detect trimmed chrome > 0.08: $photoRes", photoRes.trimmedChromeFrac >= 0.08f)

        // Flat solid app UI card background
        val uiPx = IntArray(w * h) { (0xFF shl 24) or (245 shl 16) or (245 shl 8) or 245 }
        val uiRes = MediaViewportPhotoClassifier.analyzePixels(uiPx, w, h)
        assertFalse("Flat solid UI screenshot must fail natural photo canvas check: $uiRes", uiRes.looksLikeRealPhotoCanvas)
    }

    @Test
    fun qwenResidualRoleDecision_neverVetoesWhenQwenVotesSubjectAtHighConfidence() {
        val edgeFace = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 3,
            somNumber = 4,
            faceId = "f3",
            bgFaceId = null,
            left = 0.007f, top = 0.507f, right = 0.102f, bottom = 0.633f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = true,
            relW = 0.095f,
            aiDepth = 0.282f,
            aiSaliency = 0.049f,
            matchedPersonHeight = 0.23f,
            sharpness = 18.9f,
            absEulerY = 3.8f,
            edgeOrProfileDegraded = true,
            setTransformerProb = 0.089f
        )
        val decision95 = QwenRoleReasonerCore.residualRoleDecision(
            face = edgeFace,
            allFaces = listOf(edgeFace),
            scenePersonCount = 4,
            probability = 0.95f
        )
        val decision85 = QwenRoleReasonerCore.residualRoleDecision(
            face = edgeFace,
            allFaces = listOf(edgeFace),
            scenePersonCount = 4,
            probability = 0.85f
        )
        assertEquals("Qwen 95% Subject must KEEP edge-clipped beforePrimary face", QwenRoleReasonerCore.VlmRoleDecision.KEEP, decision95)
        assertEquals("Qwen 85% Subject must KEEP edge-clipped beforePrimary face", QwenRoleReasonerCore.VlmRoleDecision.KEEP, decision85)
    }

    @Test
    fun origin5WaySoftmax_separatesRealPhotoFromPosterAndAppUi() {
        val realPhoto = MediaViewportPhotoClassifier.OriginProbabilities.fromCosines(
            realCameraCos = 0.16f, appUiCos = 0.05f, printedPosterCos = 0.07f, documentCos = 0.03f, comicArtCos = 0.04f
        )
        assertTrue("Expected real photo verdict: $realPhoto", realPhoto.isLikelyRealPhoto)
        assertFalse(realPhoto.isLikelyPrintedOrArt)

        val poster = MediaViewportPhotoClassifier.OriginProbabilities.fromCosines(
            realCameraCos = 0.06f, appUiCos = 0.05f, printedPosterCos = 0.18f, documentCos = 0.07f, comicArtCos = 0.06f
        )
        assertFalse("Poster must NOT classify as real photo: $poster", poster.isLikelyRealPhoto)
        assertTrue("Poster must classify as printed/art: $poster", poster.isLikelyPrintedOrArt)
    }

    @Test
    fun srs4WithUnclippedRelWidth_scoresBoth4BoyPhotosNativelyAndRejectsBorderBystander() {
        val snapchatInputs = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.57f, 0.42f, 0.82f, 0.51f),
                sharpnessScore = 15.2f, edgeAcuityScore = 29.1f, rawFeatureNorm = 21.6f,
                matchedPersonHeight = 0.25f, yoloPersonScore = 0.60f, absEulerY = 8.4f,
                aiSubjectSaliency = 0.71f, aiDepthScore = 0.46f, scenePersonCount = 4,
                maskForegroundFraction = 0.42f, scenePosedGroupProb = 0.45f, sceneCandidGroupProb = 0.35f, scenePortraitFgProb = 0.15f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.17f, 0.54f, 0.32f, 0.65f),
                sharpnessScore = 10.2f, edgeAcuityScore = 24.5f, rawFeatureNorm = 21.6f,
                matchedPersonHeight = 0.21f, yoloPersonScore = 0.55f, absEulerY = 22.2f,
                aiSubjectSaliency = 0.66f, aiDepthScore = 0.37f, scenePersonCount = 4,
                maskForegroundFraction = 0.42f, scenePosedGroupProb = 0.45f, sceneCandidGroupProb = 0.35f, scenePortraitFgProb = 0.15f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 2, box = PersonMemoryEngine.FaceBox(0.44f, 0.56f, 0.64f, 0.67f),
                sharpnessScore = 17.4f, edgeAcuityScore = 28.2f, rawFeatureNorm = 23.1f,
                matchedPersonHeight = 0.35f, yoloPersonScore = 0.93f, absEulerY = 7.4f,
                aiSubjectSaliency = 0.93f, aiDepthScore = 0.50f, scenePersonCount = 4,
                maskForegroundFraction = 0.42f, scenePosedGroupProb = 0.45f, sceneCandidGroupProb = 0.35f, scenePortraitFgProb = 0.15f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 3, box = PersonMemoryEngine.FaceBox(0.00f, 0.50f, 0.10f, 0.63f),
                sharpnessScore = 18.9f, edgeAcuityScore = 25.4f, rawFeatureNorm = 18.5f,
                matchedPersonHeight = 0.23f, yoloPersonScore = 0.80f, absEulerY = 4.0f,
                aiSubjectSaliency = 0.72f, faceOnlySaliency = 0.05f, aiDepthScore = 0.48f, scenePersonCount = 4,
                maskForegroundFraction = 0.42f, scenePosedGroupProb = 0.45f, sceneCandidGroupProb = 0.35f, scenePortraitFgProb = 0.15f,
                unclippedRelWidth = 0.24f
            )
        )
        val snapProbs = com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer.scoreSceneFaces(snapchatInputs)
        assertTrue("SRS4 model must load", snapProbs != null && snapProbs.size == 4)
        for (i in 0..3) {
            assertTrue("Snapchat face $i must score >= 0.55, got ${snapProbs?.get(i)}", (snapProbs?.get(i) ?: 0f) >= 0.55f)
        }

        val boatInputs = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.00f, 0.42f, 0.11f, 0.61f),
                sharpnessScore = 18.0f, edgeAcuityScore = 30.0f, rawFeatureNorm = 19.0f,
                matchedPersonHeight = 0.48f, yoloPersonScore = 0.85f, absEulerY = 5.0f,
                aiSubjectSaliency = 0.96f, aiDepthScore = 0.64f, scenePersonCount = 4,
                maskForegroundFraction = 0.48f, scenePosedGroupProb = 0.40f, sceneCandidGroupProb = 0.45f, scenePortraitFgProb = 0.12f,
                unclippedRelWidth = 0.22f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.15f, 0.32f, 0.26f, 0.40f),
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, rawFeatureNorm = 21.0f,
                matchedPersonHeight = 0.28f, yoloPersonScore = 0.80f, absEulerY = 8.0f,
                aiSubjectSaliency = 0.82f, aiDepthScore = 0.48f, scenePersonCount = 4,
                maskForegroundFraction = 0.48f, scenePosedGroupProb = 0.40f, sceneCandidGroupProb = 0.45f, scenePortraitFgProb = 0.12f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 2, box = PersonMemoryEngine.FaceBox(0.83f, 0.27f, 0.96f, 0.38f),
                sharpnessScore = 16.0f, edgeAcuityScore = 28.0f, rawFeatureNorm = 22.0f,
                matchedPersonHeight = 0.35f, yoloPersonScore = 0.88f, absEulerY = 6.0f,
                aiSubjectSaliency = 0.86f, aiDepthScore = 0.50f, scenePersonCount = 4,
                maskForegroundFraction = 0.48f, scenePosedGroupProb = 0.40f, sceneCandidGroupProb = 0.45f, scenePortraitFgProb = 0.12f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 3, box = PersonMemoryEngine.FaceBox(0.75f, 0.43f, 1.00f, 0.73f),
                sharpnessScore = 22.0f, edgeAcuityScore = 36.0f, rawFeatureNorm = 24.0f,
                matchedPersonHeight = 0.55f, yoloPersonScore = 0.94f, absEulerY = 4.0f,
                aiSubjectSaliency = 0.98f, aiDepthScore = 0.82f, scenePersonCount = 4,
                maskForegroundFraction = 0.48f, scenePosedGroupProb = 0.40f, sceneCandidGroupProb = 0.45f, scenePortraitFgProb = 0.12f
            )
        )
        val boatProbs = com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer.scoreSceneFaces(boatInputs)
        assertTrue("SRS4 model must load for boat", boatProbs != null && boatProbs.size == 4)
        for (i in 0..3) {
            assertTrue("PedalBoat face $i must score >= 0.70, got ${boatProbs?.get(i)}", (boatProbs?.get(i) ?: 0f) >= 0.70f)
        }

        // Negative control: tiny low-saliency distant border bystander must remain strongly rejected!
        val bgInputs = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.40f, 0.30f, 0.62f, 0.58f),
                sharpnessScore = 24.0f, edgeAcuityScore = 40.0f, rawFeatureNorm = 24.0f,
                matchedPersonHeight = 0.70f, yoloPersonScore = 0.96f, absEulerY = 5.0f,
                aiSubjectSaliency = 0.98f, aiDepthScore = 0.85f, scenePersonCount = 2,
                scenePortraitFgProb = 0.85f, inForegroundDepthPlane = true
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.00f, 0.45f, 0.025f, 0.49f),
                sharpnessScore = 6.0f, edgeAcuityScore = 10.0f, rawFeatureNorm = 11.0f,
                matchedPersonHeight = 0.08f, yoloPersonScore = 0.25f, absEulerY = 50.0f,
                aiSubjectSaliency = 0.02f, aiDepthScore = 0.10f, scenePersonCount = 2,
                scenePortraitFgProb = 0.85f, inForegroundDepthPlane = false
            )
        )
        val bgProbs = com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer.scoreSceneFaces(bgInputs)
        assertTrue("Tiny distant border bystander must score < 0.15, got ${bgProbs?.get(1)}", (bgProbs?.get(1) ?: 1f) < 0.15f)
    }

    @Test
    fun saliencyMapFromHighResMatte_boxAverages1024To256Accurately() {
        val w = 1024
        val h = 1024
        val alpha = FloatArray(w * h) { idx ->
            val x = idx % w
            if (x < w / 2) 0.90f else 0.10f
        }
        val map = com.luminagallery.drive.data.repository.ai.SubjectSaliencyEngine.SaliencyMap.fromHighResMatte(alpha, w, h, 256)
        assertEquals(256, map.width)
        assertEquals(256, map.height)
        assertEquals(0.90f, map.values[128 * 256 + 64], 1e-3f)
        assertEquals(0.10f, map.values[128 * 256 + 192], 1e-3f)
        assertEquals(0.50f, map.foregroundCoverage, 0.02f)
    }
}
