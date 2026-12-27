package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.BodyPoseOrientationScorer
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.PhotoExifSignals
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class V292DynamicUpgradesTest {

    @Test
    fun `PhotoExifSignals fixes multi-lens tele focal length and computes physical softness and EV100`() {
        // Samsung 3x optical tele: f35=69, dz=3.0 -> 69mm (NOT 207mm!)
        val tele3x = PhotoExifSignals(hasCameraExif = true, focalLength35mm = 69, digitalZoomRatio = 3.0f)
        assertEquals(69f, tele3x.effectiveFocal35mm, 0.5f)
        assertEquals(1.0f, tele3x.trueDigitalCropFactor, 0.05f)

        // Samsung 10x periscope + 2.3x digital: f35=230, dz=23.05 -> ~553mm (NOT 5,301mm!)
        val tele10x = PhotoExifSignals(hasCameraExif = true, focalLength35mm = 230, digitalZoomRatio = 23.05f)
        assertTrue(tele10x.effectiveFocal35mm in 540f..565f)
        assertTrue(tele10x.trueDigitalCropFactor in 2.2f..2.6f)

        // Ultrawide 13mm vs Dark bar EV100 vs Bright daylight
        val ultraWide = PhotoExifSignals(hasCameraExif = true, focalLength35mm = 13)
        assertTrue(ultraWide.isUltrawideLens)

        val darkBar = PhotoExifSignals(
            hasCameraExif = true,
            fNumber = 1.8f,
            exposureTimeSec = 1f / 11f,
            isoSpeed = 1250,
            digitalZoomRatio = 2.0f,
            jpegDqtLumaSum = 1109
        )
        assertTrue(darkBar.isPhysicallyDarkScene)
        assertTrue(darkBar.isLowLightOrSlowShutter)
        assertTrue(darkBar.isHeavilyRecompressedJpeg)
        assertTrue("Expected attenuated physicalSoftnessFactor < 0.80, got ${darkBar.physicalSoftnessFactor}", darkBar.physicalSoftnessFactor < 0.80f)

        val brightDay = PhotoExifSignals(hasCameraExif = true, brightnessValueApex = 10.1f, jpegDqtLumaSum = 280)
        assertTrue(brightDay.isPhysicallyBrightDaylight)
        assertFalse(brightDay.isPhysicallyDarkScene)
        assertEquals(1.0f, brightDay.physicalSoftnessFactor, 1e-4f)
    }

    @Test
    fun `PhotoExifSignalExtractor parses JPEG DQT luma sum and Samsung SEFT markers`() {
        // Minimal valid JPEG SOI + DQT (64 entries of value 10 -> sum 640) + SOS
        val header = ByteArray(2 + 2 + 2 + 1 + 64 + 2)
        var p = 0
        header[p++] = 0xFF.toByte(); header[p++] = 0xD8.toByte()
        header[p++] = 0xFF.toByte(); header[p++] = 0xDB.toByte()
        header[p++] = 0x00; header[p++] = 67
        header[p++] = 0x00 // 8-bit, tableId=0
        repeat(64) { header[p++] = 10 }
        header[p++] = 0xFF.toByte(); header[p++] = 0xDA.toByte()
        assertEquals(640, PhotoExifSignalExtractor.parseJpegDqtLumaSum(header, header.size))

        val tail = "padding Front_Cam_Selfie_Info PhotoEditor_Re_Edit_Data end".toByteArray(Charsets.US_ASCII)
        val parsed = PhotoExifSignalExtractor.parseTailMetadata(tail, tail.size, PhotoExifSignals())
        assertTrue(parsed.isFrontCameraSelfie)
        assertTrue(parsed.isEditedCameraPhoto)
    }

    @Test
    fun `classifyMediaProvenance respects ownerPackageName and edited camera photos`() {
        assertEquals(
            FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "20230501_182648.jpg",
                hasCameraExif = false,
                isEditedCameraPhoto = true
            )
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.NON_CAMERA_CLUTTER,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "img.png",
                hasCameraExif = false,
                ownerPackageName = "com.android.systemui"
            )
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.MESSENGER_SHARED,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "snap.jpg",
                hasCameraExif = false,
                ownerPackageName = "com.snapchat.android"
            )
        )
    }

    @Test
    fun `border-clipped half-face dead code fix accepts valid edge face and rejects non-border slivers`() {
        val eye = FaceClusteringEngine.Point2D(32f, 155f)
        val nose = FaceClusteringEngine.Point2D(18f, 195f)
        val mouth = FaceClusteringEngine.Point2D(22f, 232f)
        val ok = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 0f, bboxTop = 100f, bboxRight = 50f, bboxBottom = 280f,
            imageWidthPx = 1000f, imageHeightPx = 1800f,
            eulerY = 18f, eulerX = 0f,
            eyeA = eye, eyeB = null, nose = nose, mouth = mouth,
            hasClassification = false, minFacePx = 52f, isGroupPhoto = true,
            allowPartialForegroundLandmarks = true, allowNeuralProfileGeometry = true,
            unclippedWidthPx = 128f
        )
        assertTrue("Valid border-clipped half-face (w=50 < minFacePx=52) should survive clipped-width check", ok)

        // Same narrow width away from the border MUST still be rejected!
        val sliverMidFrame = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 400f, bboxTop = 100f, bboxRight = 450f, bboxBottom = 280f,
            imageWidthPx = 1000f, imageHeightPx = 1800f,
            eulerY = 18f, eulerX = 0f,
            eyeA = FaceClusteringEngine.Point2D(432f, 155f), eyeB = null,
            nose = FaceClusteringEngine.Point2D(418f, 195f),
            mouth = FaceClusteringEngine.Point2D(422f, 232f),
            hasClassification = false, minFacePx = 52f, isGroupPhoto = true,
            allowPartialForegroundLandmarks = true, allowNeuralProfileGeometry = true,
            unclippedWidthPx = 128f
        )
        assertFalse(sliverMidFrame)
    }

    @Test
    fun `reconcileCrossDetectorPose dampens noisy ML Kit spikes on frontal SCRFD geometry`() {
        val (yaw, pitch) = FaceClusteringEngine.reconcileCrossDetectorPose(
            scrfdYaw = 8f, scrfdPitch = -4f,
            mlKitYaw = 54f, mlKitPitch = 39f,
            eyeA = FaceClusteringEngine.Point2D(40f, 40f),
            eyeB = FaceClusteringEngine.Point2D(80f, 40f),
            nose = FaceClusteringEngine.Point2D(60f, 60f),
            mouth = FaceClusteringEngine.Point2D(60f, 82f)
        )
        assertTrue("Noisy ML Kit yaw spike should blend toward SCRFD: $yaw", yaw < 30f)
        assertTrue("Noisy ML Kit pitch spike should blend toward SCRFD: $pitch", pitch < 18f)
    }

    @Test
    fun `smooth exposure-gain and PhotoFocusContext pass soft in-focus subjects and drop bokeh`() {
        val softCtx = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(3.8f, 3.5f, 3.9f),
            faceEdgeAcuities = listOf(18f, 16f, 20f),
            faceRelWidths = listOf(0.08f, 0.07f, 0.08f),
            wholePhotoMedianSharpness = 5.0f,
            photoMeanLuma = 55f,
            physicalSoftnessFactor = 0.72f
        )
        assertFalse(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 120f, faceHeightPx = 140f, imageWidthPx = 1500f,
                sharpnessScore = 3.8f, contrastScore = 22f, isGroupPhoto = true,
                edgeAcuityScore = 18f, minAxisEdgeAcuity = 11f, maxAxisEdgeAcuity = 16f,
                isConfirmedForegroundSubject = true, meanLuma = 55f, photoFocusContext = softCtx
            )
        )
        val sharpCtx = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(28f, 24f, 3.8f),
            faceEdgeAcuities = listOf(60f, 55f, 18f),
            faceRelWidths = listOf(0.14f, 0.13f, 0.05f),
            wholePhotoMedianSharpness = 22f
        )
        assertTrue(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 75f, faceHeightPx = 90f, imageWidthPx = 1500f,
                sharpnessScore = 3.8f, contrastScore = 22f, isGroupPhoto = true,
                edgeAcuityScore = 18f, minAxisEdgeAcuity = 11f, maxAxisEdgeAcuity = 16f,
                isConfirmedForegroundSubject = true, meanLuma = 128f, photoFocusContext = sharpCtx
            )
        )
    }

    @Test
    fun `buildSocialContactGraph ranks dominant component by prominence over raw spectator headcount`() {
        // 2 large foreground hugging subjects (idx 0,1) vs 3 tiny touching spectators (idx 2,3,4)
        val boxes = listOf(
            PersonMemoryEngine.FaceBox(0.35f, 0.30f, 0.50f, 0.52f),
            PersonMemoryEngine.FaceBox(0.48f, 0.30f, 0.63f, 0.52f),
            PersonMemoryEngine.FaceBox(0.05f, 0.25f, 0.09f, 0.31f),
            PersonMemoryEngine.FaceBox(0.08f, 0.25f, 0.12f, 0.31f),
            PersonMemoryEngine.FaceBox(0.11f, 0.25f, 0.15f, 0.31f)
        )
        val depths = floatArrayOf(0.82f, 0.80f, 0.25f, 0.24f, 0.26f)
        val prom = listOf(2.2f, 2.1f, 0.35f, 0.32f, 0.30f)
        val res = SemanticSegmentationEngine.buildSocialContactGraph(
            faceBoxes = boxes,
            matchedPersons = List(5) { null },
            faceDepths = depths,
            knownAnchorIndices = setOf(0),
            faceProminenceScores = prom
        )
        assertTrue(res[0].inDominantContactComponent)
        assertTrue(res[1].inDominantContactComponent)
        assertTrue(res[1].touchingKnownAnchor)
        assertFalse(res[2].inDominantContactComponent)
        assertFalse(res[4].inDominantContactComponent)
    }

    @Test
    fun `directed 2_5D attention credits focal targets and parent looking down at child`() {
        val parent = FaceClusteringEngine.FaceSalienceInput(
            index = 0, box = PersonMemoryEngine.FaceBox(0.42f, 0.18f, 0.56f, 0.36f),
            sharpnessScore = 20f, ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            cameraGazeYawDeg = 0f, cameraGazePitchDeg = -65f, aiDepthScore = 0.80f, aiSubjectSaliency = 0.80f
        )
        val baby = FaceClusteringEngine.FaceSalienceInput(
            index = 1, box = PersonMemoryEngine.FaceBox(0.43f, 0.48f, 0.55f, 0.62f),
            sharpnessScore = 18f, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            aiDepthScore = 0.78f, aiSubjectSaliency = 0.85f
        )
        val graph = FaceGazeScorer.computeDirectedAttentionGraph(listOf(parent, baby))
        assertTrue(graph[0]!!.lookingAtForegroundTarget)
        assertTrue(graph[1]!!.attentionInDegree >= 0.65f)
    }

    @Test
    fun `SRS5 tauLow floor is calibrated above 0_1054 and behavioral shift boosts subjects`() {
        assertTrue("Dead tauLow=0.05 must be lifted >= 0.12", SceneRoleSetTransformer.tauLow >= 0.12f)
        val boosted = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = 0.50f, knownCompanionPrior = 0f, burstMotionState = 0,
            hasBehavioralSigLip = true, behavioralRoleMargin = 0.045f, semanticCentralityRel = 0.08f
        )
        val demoted = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = 0.50f, knownCompanionPrior = 0f, burstMotionState = 0,
            hasBehavioralSigLip = true, behavioralRoleMargin = -0.030f, semanticCentralityRel = -0.08f
        )
        assertTrue(boosted > 0.70f)
        assertTrue(demoted < 0.30f)
    }

    @Test
    fun `Qwen single-pass Platt calibration reduces raw v1 Subject bias`() {
        val raw = 0.60f
        val calV1 = QwenRoleReasonerCore.calibrateSingleViewPlatt(raw, usedDenseCrowdPrompt = false)
        assertTrue("Single-pass v1 Platt should temper raw S-bias: $calV1 vs $raw", calV1 < raw)

        val ev = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, left = 0.4f, top = 0.2f, right = 0.48f, bottom = 0.35f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name, beforePrimary = false,
            relW = 0.08f, aiDepth = 0.5f, aiSaliency = 0.5f, matchedPersonHeight = 0.3f,
            sharpness = 12f, absEulerY = 10f, setTransformerProb = 0.65f
        )
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY,
            QwenRoleReasonerCore.residualRoleDecision(
                face = ev, allFaces = listOf(ev), scenePersonCount = 2,
                probability = 0.80f, isAlreadyPlattCalibrated = true
            )
        )
    }

    @Test
    fun `DepthSubjectScorer evaluatePetSurfaceFlatness grants 3D relief override in front of TV`() {
        val livingCatInFrontOfTv = DepthSubjectScorer.DepthFlatnessMetrics(
            innerMedian = 0.78f, ringMedian = 0.55f, depthJump = 0.14f, innerStdDev = 0.06f,
            planeResidualRms = 0.045f, planeR2 = 0.35f, centerConvexity = 0.03f,
            protrusionAboveWallPlane = 0.11f, minBoxDimPx = 40, minRelDim = 0.18f
        )
        val (flatLive, printLive) = DepthSubjectScorer.evaluatePetSurfaceFlatness(livingCatInFrontOfTv, isYoloPrintSurface = true)
        assertFalse(flatLive)
        assertFalse(printLive)

        val flatTvPet = DepthSubjectScorer.DepthFlatnessMetrics(
            innerMedian = 0.62f, ringMedian = 0.62f, depthJump = 0.004f, innerStdDev = 0.006f,
            planeResidualRms = 0.004f, planeR2 = 0.94f, centerConvexity = 0.001f,
            protrusionAboveWallPlane = 0.004f, minBoxDimPx = 40, minRelDim = 0.18f
        )
        val (flatTv, printTv) = DepthSubjectScorer.evaluatePetSurfaceFlatness(flatTvPet, isYoloPrintSurface = true)
        assertTrue(flatTv)
        assertTrue(printTv)
    }
}
