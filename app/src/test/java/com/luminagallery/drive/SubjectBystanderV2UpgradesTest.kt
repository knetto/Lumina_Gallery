package com.luminagallery.drive

import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.repository.ai.BodyPoseOrientationScorer
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.PhotoExifSignals
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectSaliencyScorer
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class SubjectBystanderV2UpgradesTest {

    @Test
    fun `mask-clipped saliency excludes closer foreground object mask bleed`() {
        val mw = 40
        val mh = 40
        // Giant bright foreground car roof filling bottom half (y >= 0.35), dim spectator peeking at y in [0.15..0.35]
        val salMask = FloatArray(mw * mh) { idx ->
            val y = (idx / mw).toFloat() / mh
            if (y >= 0.35f) 0.98f else 0.12f
        }
        val depthMap = FloatArray(mw * mh) { idx ->
            val y = (idx / mw).toFloat() / mh
            if (y >= 0.35f) 0.90f else 0.25f
        }
        val carObj = SemanticSegmentationEngine.SceneForegroundObject(
            classId = 2,
            label = "car",
            score = 0.95f,
            box = PersonMemoryEngine.FaceBox(0f, 0.35f, 1f, 1f),
            mask = FloatArray(16 * 16) { 0.98f },
            maskW = 16,
            maskH = 16
        )
        val spectatorBox = PersonMemoryEngine.FaceBox(0.45f, 0.18f, 0.55f, 0.34f)
        val detailed = SubjectSaliencyScorer.scoreFaceSaliencyDetailed(
            mask = salMask,
            maskWidth = mw,
            maskHeight = mh,
            box = spectatorBox,
            person = null,
            depthMap = depthMap,
            depthWidth = mw,
            depthHeight = mh,
            foregroundObjects = listOf(carObj),
            foregroundObjectDepths = floatArrayOf(0.90f)
        )
        assertTrue("Expected spectator faceOnly saliency <= 0.20, got ${detailed.faceOnly}", detailed.faceOnly <= 0.20f)
        assertTrue("Expected car-roof-excluded combined saliency <= 0.25, got ${detailed.combined}", detailed.combined <= 0.25f)
    }

    @Test
    fun `optical focus plane locks onto sharp foreground plane`() {
        val dw = 32
        val dh = 32
        // Top half = distant flat wall (depth 0.15, low texture), bottom half = sharp checkerboard subject (depth 0.85)
        val depth = FloatArray(dw * dh) { i -> if (i / dw >= 16) 0.85f else 0.15f }
        val luma = FloatArray(dw * dh) { i ->
            val y = i / dw
            val x = i % dw
            if (y >= 16) {
                if ((x + y) % 2 == 0) 240f else 15f
            } else {
                128f
            }
        }
        val fp = DepthSubjectScorer.estimateOpticalFocusPlane(depth, dw, dh, luma, dw, dh)
        assertTrue("Expected zFocus near 0.85, got ${fp.zFocus}", fp.zFocus >= 0.72f)
        assertTrue("Expected high focus confidence, got ${fp.confidence}", fp.confidence >= 0.60f)
    }

    @Test
    fun `gaze confidence separates peaked softmax from uniform distribution`() {
        val peaked = FloatArray(90) { i -> if (i == 45) 12f else -4f }
        val flat = FloatArray(90) { 0f }
        val (pAngle, pConf) = FaceGazeScorer.decodeGazeAngleWithConfidence(peaked)
        val (_, fConf) = FaceGazeScorer.decodeGazeAngleWithConfidence(flat)
        assertTrue("Expected peaked angle near 0, got $pAngle", abs(pAngle) < 1f)
        assertTrue("Expected peaked confidence > 0.85, got $pConf", pConf > 0.85f)
        assertTrue("Expected flat confidence < 0.05, got $fConf", fConf < 0.05f)
    }

    @Test
    fun `mutual gaze detects person looking toward same-plane peer`() {
        val leftFace = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.15f, 0.30f, 0.25f, 0.45f),
            inForegroundDepthPlane = true
        )
        val rightFace = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.65f, 0.30f, 0.75f, 0.45f),
            inForegroundDepthPlane = true
        )
        // MobileOne-S0 sign convention: negative yaw = looking viewer's RIGHT (+X)
        val lookingTowardPeer = FaceGazeScorer.computeMutualOrFocalGazeScore(
            faceIdx = 0,
            box = leftFace.box,
            gazeYawDeg = -35f,
            gazeConfidence = 0.9f,
            allFaces = listOf(leftFace, rightFace)
        )
        val lookingAway = FaceGazeScorer.computeMutualOrFocalGazeScore(
            faceIdx = 0,
            box = leftFace.box,
            gazeYawDeg = +35f,
            gazeConfidence = 0.9f,
            allFaces = listOf(leftFace, rightFace)
        )
        assertTrue("Expected strong mutual gaze score >= 0.65, got $lookingTowardPeer", lookingTowardPeer >= 0.65f)
        assertEquals(0f, lookingAway, 1e-4f)
    }

    @Test
    fun `MoveNet full upper body detects raised waving arm vs resting arms`() {
        val face = PersonMemoryEngine.FaceBox(0.40f, 0.20f, 0.60f, 0.38f)
        fun mkKp(wristY: Float): Array<FloatArray> = Array(17) { FloatArray(3) }.apply {
            this[5] = floatArrayOf(0.68f, 0.44f, 0.95f) // L shoulder (viewer right)
            this[6] = floatArrayOf(0.32f, 0.44f, 0.95f) // R shoulder (viewer left)
            this[7] = floatArrayOf(0.74f, 0.56f, 0.90f)
            this[8] = floatArrayOf(0.26f, 0.56f, 0.90f)
            this[9] = floatArrayOf(0.72f, wristY, 0.92f) // L wrist
            this[10] = floatArrayOf(0.28f, 0.78f, 0.92f)
            this[11] = floatArrayOf(0.62f, 0.82f, 0.90f)
            this[12] = floatArrayOf(0.38f, 0.82f, 0.90f)
        }
        val raised = BodyPoseOrientationScorer.scoreFullUpperBodyPose(mkKp(0.24f), face)
        val resting = BodyPoseOrientationScorer.scoreFullUpperBodyPose(mkKp(0.80f), face)
        assertTrue("Expected raised arm score >= 0.65, got ${raised.armsEngagedScore}", raised.armsEngagedScore >= 0.65f)
        assertTrue("Expected resting arm score <= 0.10, got ${resting.armsEngagedScore}", resting.armsEngagedScore <= 0.10f)
    }

    @Test
    fun `PhotoExifSignals detects dynamic depth markers and reads Drive EXIF fallback`() {
        val ddf = """<Item:Semantic="Depth" Item:Mime="image/png"/>""".toByteArray(Charsets.US_ASCII)
        val samsung = "Samsung LiveFocus metadata".toByteArray(Charsets.US_ASCII)
        val plain = "Plain JPEG header bytes".toByteArray(Charsets.US_ASCII)
        assertTrue(PhotoExifSignalExtractor.containsDynamicDepthOrPortraitMarker(ddf, ddf.size))
        assertTrue(PhotoExifSignalExtractor.containsDynamicDepthOrPortraitMarker(samsung, samsung.size))
        assertFalse(PhotoExifSignalExtractor.containsDynamicDepthOrPortraitMarker(plain, plain.size))

        val item = MediaItem(
            id = "drive_1",
            parentId = "p",
            name = "IMG_001.JPG",
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = 1000L,
            createdTimeEpochMs = 1000L,
            monthYearLabel = "Dec 2026",
            fullDateLabel = "Dec 25, 2026",
            thumbnailLink = null,
            width = 4000,
            height = 3000,
            rotation = 0,
            durationMillis = null,
            exif = ExifMetadata(
                cameraMake = "Google",
                cameraModel = "Pixel 9 Pro",
                lens = "Pixel Front Camera",
                aperture = 1.7f,
                exposureTime = 0.05f,
                isoSpeed = 1600,
                focalLength = 24f,
                dateTakenDisplay = "Dec 25, 2026",
                focalLength35mm = 24,
                software = "PortraitHDR+"
            ),
            isLocal = false,
            ownerPackageName = "com.snapchat.android"
        )
        val sig = PhotoExifSignals.fromDriveExif(item)
        assertTrue(sig.hasCameraExif)
        assertTrue(sig.isFrontCameraSelfie)
        assertTrue(sig.expectsOpticalBokeh)
        assertTrue(sig.isLowLightOrSlowShutter)
        assertTrue(sig.isHardwarePortraitMode)
        assertEquals("com.snapchat.android", sig.ownerPackageName)
    }

    @Test
    fun `burst motion handles dt=0 distinct itemId and detects steady vs walking passerby`() {
        val hash = 0x0F0F0F0F0F0F0F0FL
        val steadyBox = PersonMemoryEngine.FaceBox(0.42f, 0.30f, 0.50f, 0.45f)
        val snapSameSec = FaceClusteringEngine.BurstFrameSnapshot(
            albumId = "cam",
            epochMs = 10_000L,
            dHash64 = hash,
            faceBoxes = listOf(steadyBox),
            absEulerY = listOf(6f),
            itemId = "photo_a"
        )
        val steadyRes = FaceClusteringEngine.assessBurstFaceMotion(
            targetBox = steadyBox,
            targetAbsEulerY = 5f,
            targetAlbumId = "cam",
            targetEpochMs = 10_000L,
            targetDHash64 = hash,
            history = listOf(snapSameSec),
            targetItemId = "photo_b"
        )
        assertEquals("Distinct photos within the same second (dt=0) must match!", 2, steadyRes.matchedFrames)
        assertEquals(1, steadyRes.burstMotionState)
    }

    @Test
    fun `PeopleViewModel hides unnamed 2-frame burst strangers under 60 seconds`() {
        fun person(count: Int, spanMs: Long, named: Boolean = false) = PersonSummary(
            personId = "p",
            name = if (named) "Alice" else "",
            isHidden = false,
            isFavorite = false,
            coverCropPath = null,
            coverPhotoId = null,
            photoCount = count,
            photoIds = (1..count).map { "i$it" }.toSet(),
            minPhotoEpochMs = 1_000_000L,
            maxPhotoEpochMs = 1_000_000L + spanMs
        )
        assertFalse(PeopleViewModel.isPrimaryVisibleGroup(person(2, spanMs = 400L)))
        assertTrue(PeopleViewModel.isPrimaryVisibleGroup(person(2, spanMs = 120_000L)))
        assertTrue(PeopleViewModel.isPrimaryVisibleGroup(person(3, spanMs = 400L)))
        assertTrue(PeopleViewModel.isPrimaryVisibleGroup(person(2, spanMs = 400L, named = true)))
    }

    @Test
    fun `Qwen gate unlocks tinyLowSal when SRS2 or group scene disagrees and shifts seeded priors`() {
        val lockedWithoutContext = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = false,
            isPosedGroup = false,
            isDistantBystander = false,
            relW = 0.022f,
            aiSaliency = 0.15f,
            aiDepth = 0.45f,
            sharpness = 16f,
            matchedPersonHeight = 0.25f,
            hasNoFg = false,
            posterCue = false,
            setTransformerProb = -1f,
            scenePersonCount = 2
        )
        val unlockedByGroup = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = false,
            isPosedGroup = true,
            isDistantBystander = false,
            relW = 0.022f,
            aiSaliency = 0.15f,
            aiDepth = 0.45f,
            sharpness = 16f,
            matchedPersonHeight = 0.25f,
            hasNoFg = false,
            posterCue = false,
            setTransformerProb = -1f,
            scenePersonCount = 6
        )
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B, lockedWithoutContext)
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, unlockedByGroup)

        val ev = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0,
            somNumber = 1,
            left = 0.4f, top = 0.4f, right = 0.5f, bottom = 0.55f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = false,
            relW = 0.10f,
            aiDepth = -1f,
            aiSaliency = -1f,
            matchedPersonHeight = 0f,
            sharpness = 15f,
            absEulerY = 5f
        )
        // Raw Qwen p=0.63 alone stays KEEP (< 0.70), but named person prior (+0.45 logit) rescues it!
        val noPrior = QwenRoleReasonerCore.residualRoleDecision(ev, listOf(ev), 2, 0.63f, seededFromLibrary = true)
        val withPrior = QwenRoleReasonerCore.residualRoleDecision(
            ev, listOf(ev), 2, 0.63f, seededFromLibrary = true,
            galleryPrior = QwenRoleReasonerCore.FaceGalleryPrior(isNamedOrFavorite = true, knownPhotoCount = 8)
        )
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.KEEP, noPrior)
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY, withPrior)
    }

    @Test
    fun `lego bugatti dominant car demotes peeking spectator and roleProb demotes lone leak`() {
        val spectator = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.75f, 0.08f, 0.79f, 0.13f),
            sharpnessScore = 14f,
            aiSubjectSaliency = 0.25f,
            faceOnlySaliency = 0.18f,
            aiDepthScore = 0.25f,
            dominantForegroundObjectArea = 0.45f,
            dominantForegroundObjectDepth = 0.85f
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(spectator))
        assertEquals(FaceClusteringEngine.PhotoSceneType.NON_FACE_MAIN_SUBJECT, decisions[0]?.sceneType)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, decisions[0]?.tier)

        val emb = FloatArray(512) { i -> if (i == 0) 1f else 0f }
        val otherEmb = FloatArray(512) { i -> if (i == 1) 1f else 0f }
        val lowProbLeak = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "leak",
            faceId = "f1",
            itemId = "i1",
            embedding = emb,
            bboxLeft = 0.75f, bboxTop = 0.08f, bboxRight = 0.79f, bboxBottom = 0.13f,
            qualityScore = 0.45f,
            photoActiveFaceCount = 1,
            roleProb = 0.22f
        )
        val highProbSubject = lowProbLeak.copy(personId = "keep", faceId = "f2", roleProb = 0.88f)
        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(lowProbLeak, highProbSubject),
            referenceEmbeddings = listOf(otherEmb),
            totalIndexedPhotos = 100
        )
        assertEquals(listOf("leak"), demoted.map { it.personId })
    }

    @Test
    fun `snapchat 4-friends border clipped close group classifies all as foreground`() {
        val f0 = FaceClusteringEngine.FaceSalienceInput(
            index = 0, box = PersonMemoryEngine.FaceBox(0.00f, 0.42f, 0.14f, 0.62f), // left-edge clipped!
            aiDepthScore = 0.85f, aiSubjectSaliency = 0.70f, inForegroundDepthPlane = true, yoloPersonScore = 0.88f
        )
        val f1 = FaceClusteringEngine.FaceSalienceInput(
            index = 1, box = PersonMemoryEngine.FaceBox(0.14f, 0.50f, 0.32f, 0.66f), // sunglasses
            aiDepthScore = 0.78f, aiSubjectSaliency = 0.68f, inForegroundDepthPlane = true, yoloPersonScore = 0.90f
        )
        val f2 = FaceClusteringEngine.FaceSalienceInput(
            index = 2, box = PersonMemoryEngine.FaceBox(0.38f, 0.52f, 0.64f, 0.72f),
            aiDepthScore = 0.82f, aiSubjectSaliency = 0.85f, inForegroundDepthPlane = true, yoloPersonScore = 0.94f
        )
        val f3 = FaceClusteringEngine.FaceSalienceInput(
            index = 3, box = PersonMemoryEngine.FaceBox(0.56f, 0.38f, 0.80f, 0.54f),
            aiDepthScore = 0.80f, aiSubjectSaliency = 0.82f, inForegroundDepthPlane = true, yoloPersonScore = 0.92f
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(f0, f1, f2, f3))
        assertEquals(FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP, decisions[0]?.sceneType)
        for (i in 0..3) {
            assertEquals("Friend $i must be PRIMARY_SUBJECT", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, decisions[i]?.tier)
        }
    }

    @Test
    fun `SRS2 Bayesian context prior shift raises companions and lowers unknown walkers`() {
        val boosted = SceneRoleSetTransformer.applyContextPriorShift(0.50f, knownCompanionPrior = 0.80f, burstMotionState = 0)
        val lowered = SceneRoleSetTransformer.applyContextPriorShift(0.50f, knownCompanionPrior = 0.0f, burstMotionState = -1)
        assertTrue("Expected boosted > 0.68, got $boosted", boosted > 0.68f)
        assertTrue("Expected lowered < 0.42, got $lowered", lowered < 0.42f)
        assertTrue("Expected GalleryDatabase MIGRATION_26_27 defined", GalleryDatabase.MIGRATION_26_27.endVersion == 27)
    }

    @Test
    fun `SRS3 binary loads cleanly, is permutation equivariant, mirror invariant, and reacts to foreground car anchor`() {
        assertTrue("Packaged /lumina/scene_role_set_transformer_v3.bin must load!", SceneRoleSetTransformer.isAvailable)
        val fA = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.35f, 0.25f, 0.55f, 0.50f),
            sharpnessScore = 24f,
            edgeAcuityScore = 26f,
            aiSubjectSaliency = 0.92f,
            faceOnlySaliency = 0.90f,
            aiDepthScore = 0.85f,
            yoloPersonScore = 0.95f,
            matchedPersonHeight = 0.65f,
            cameraEyeContactScore = 0.90f,
            rawFeatureNorm = 23f
        )
        val fB = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.05f, 0.10f, 0.08f, 0.14f),
            sharpnessScore = 8f,
            edgeAcuityScore = 10f,
            aiSubjectSaliency = 0.08f,
            faceOnlySaliency = 0.05f,
            aiDepthScore = 0.15f,
            yoloPersonScore = 0.20f,
            matchedPersonHeight = 0.10f,
            cameraEyeContactScore = 0.10f,
            rawFeatureNorm = 14f
        )
        val pAB = SceneRoleSetTransformer.scoreSceneFaces(listOf(fA, fB))!!
        val pBA = SceneRoleSetTransformer.scoreSceneFaces(listOf(fB, fA))!!
        assertEquals("Permutation equivariance failed for face A", pAB[0], pBA[1], 1e-4f)
        assertEquals("Permutation equivariance failed for face B", pAB[1], pBA[0], 1e-4f)
        assertTrue("Expected clear foreground subject A > distant bystander B (A=${pAB[0]}, B=${pAB[1]})", pAB[0] > pAB[1] + 0.30f)

        // Horizontal mirror invariance (|cx - 0.5|)
        val fAMir = fA.copy(box = PersonMemoryEngine.FaceBox(1f - fA.box.right, fA.box.top, 1f - fA.box.left, fA.box.bottom))
        val fBMir = fB.copy(box = PersonMemoryEngine.FaceBox(1f - fB.box.right, fB.box.top, 1f - fB.box.left, fB.box.bottom))
        val pMir = SceneRoleSetTransformer.scoreSceneFaces(listOf(fAMir, fBMir))!!
        assertEquals("Mirror invariance failed for face A", pAB[0], pMir[0], 1e-4f)
        assertEquals("Mirror invariance failed for face B", pAB[1], pMir[1], 1e-4f)

        // Foreground car/exhibit anchor: giant closer car behind spectator stays firmly bystander (< 0.44)
        val specWithCar = fB.copy(
            box = PersonMemoryEngine.FaceBox(0.72f, 0.10f, 0.77f, 0.16f),
            aiDepthScore = 0.25f,
            dominantForegroundObjectArea = 0.55f,
            dominantForegroundObjectDepth = 0.90f,
            sceneIncidentalScenicProb = 0.85f
        )
        val pWithCar = SceneRoleSetTransformer.scoreSceneFaces(listOf(specWithCar))!![0]
        assertTrue("Expected spectator behind giant car anchor to stay bystander (< 0.44), got $pWithCar", pWithCar < 0.44f)
    }

    @Test
    fun `SRS4 Kotlin forwardEnsembleLogits matches PyTorch reference within 1e-3`() {
        val fixtureFile = java.io.File("build/eval/srs4_parity_fixture.json")
            .takeIf { it.isFile }
            ?: java.io.File("../build/eval/srs4_parity_fixture.json").takeIf { it.isFile }
            ?: return
        val bytes = SceneRoleSetTransformer::class.java
            .getResourceAsStream("/lumina/scene_role_set_transformer_v4.bin")!!.use { it.readBytes() }
        val w = SceneRoleSetTransformer.decodeWeights(bytes)!!
        val doc = kotlinx.serialization.json.Json.parseToJsonElement(fixtureFile.readText())
            as kotlinx.serialization.json.JsonObject
        val xFaceRows = doc["X_face"] as kotlinx.serialization.json.JsonArray
        val xSceneRow = doc["X_scene"] as kotlinx.serialization.json.JsonArray
        val eEdgeRows = doc["E_edge"] as kotlinx.serialization.json.JsonArray
        val expectedLogits = (doc["logits"] as kotlinx.serialization.json.JsonArray).map {
            (it as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
        }
        val nFaces = expectedLogits.size
        val flatFace = FloatArray(xFaceRows.size * w.dFace)
        for (r in xFaceRows.indices) {
            val row = xFaceRows[r] as kotlinx.serialization.json.JsonArray
            for (c in 0 until w.dFace) {
                flatFace[r * w.dFace + c] = (row[c] as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
            }
        }
        val sceneVec = FloatArray(w.dScene) { c ->
            (xSceneRow[c] as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
        }
        val flatEdge = FloatArray(nFaces * nFaces * w.dEdge)
        for (i in 0 until nFaces) {
            val rowI = eEdgeRows[i] as kotlinx.serialization.json.JsonArray
            for (j in 0 until nFaces) {
                val vecIJ = rowI[j] as kotlinx.serialization.json.JsonArray
                val off = (i * nFaces + j) * w.dEdge
                for (d in 0 until w.dEdge) {
                    flatEdge[off + d] = (vecIJ[d] as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
                }
            }
        }
        val actualLogits = SceneRoleSetTransformer.forwardEnsembleLogits(w, flatFace, sceneVec, flatEdge, nFaces)
        var maxDiff = 0f
        for (i in 0 until nFaces) {
            val diff = abs(actualLogits[i] - expectedLogits[i])
            if (diff > maxDiff) maxDiff = diff
        }
        assertTrue("PyTorch vs Kotlin SRS4 logit maxDiff=$maxDiff exceeded 1e-3!", maxDiff < 1e-3f)
    }

    @Test
    fun `v250 Jury Branch 5 overrides OOD occlusion dip on high-certainty group face`() {
        val ok = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.86f,
            landmarkCompletenessCount = 5,
            yoloPersonScore = 0.25f,
            matchedPersonHeight = 0.12f,
            confirmedHumanGroupScene = true,
            realHumanProb = 0.84f,
            topNonHumanProb = 0.06f,
            clearFaceOccProb = 0.42f,
            dominantOccProb = 0.24f,
            tightRealHumanScore = 0.075f
        )
        assertTrue("Expected Branch 5 to rescue high-certainty human group face", ok)
        val blocked = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.86f,
            landmarkCompletenessCount = 5,
            yoloPersonScore = 0.25f,
            matchedPersonHeight = 0.12f,
            confirmedHumanGroupScene = false,
            realHumanProb = 0.84f,
            topNonHumanProb = 0.06f,
            clearFaceOccProb = 0.42f,
            dominantOccProb = 0.24f,
            tightRealHumanScore = 0.075f
        )
        assertFalse("Branch 5 must not fire outside confirmed human group scenes", blocked)
    }

    @Test
    fun `v250 dominant foreground object includes animals and vlmr protects rescued singletons`() {
        val animal = SemanticSegmentationEngine.SceneAnimal(
            box = PersonMemoryEngine.FaceBox(0.20f, 0.20f, 0.80f, 0.85f),
            score = 0.91f,
            cocoClassId = 16
        )
        val overview = SemanticSegmentationEngine.SceneOverview(
            persons = emptyList(),
            animals = listOf(animal)
        )
        val (area, _) = SemanticSegmentationEngine.computeDominantForegroundObject(overview, depthMap = null)
        assertTrue("Expected dominant foreground animal area > 0.35, got $area", area > 0.35f)

        val emb = FloatArray(512) { i -> if (i == 0) 1f else 0f }
        val otherEmb = FloatArray(512) { i -> if (i == 1) 1f else 0f }
        val vlmrNormal = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "vlmr_keep",
            faceId = "f1",
            itemId = "i1",
            embedding = emb,
            bboxLeft = 0.40f, bboxTop = 0.30f, bboxRight = 0.45f, bboxBottom = 0.38f,
            qualityScore = 0.40f,
            photoActiveFaceCount = 4,
            isCrowdOrStageOrVenueScene = false,
            isDegradedNoDrift = true,
            isVlmRescuedSubject = true,
            roleProb = 0.35f
        )
        val vlmrCrowd = vlmrNormal.copy(personId = "vlmr_crowd", faceId = "f2", isCrowdOrStageOrVenueScene = true)
        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(vlmrNormal, vlmrCrowd),
            referenceEmbeddings = listOf(otherEmb),
            totalIndexedPhotos = 100
        )
        assertFalse("vlmr rescue in normal scene must be protected", demoted.any { it.personId == "vlmr_keep" })
        assertTrue("vlmr rescue in crowd scene may still be demoted", demoted.any { it.personId == "vlmr_crowd" })
    }

    @Test
    fun `dining table furniture is excluded from FOREGROUND_OBJECT_LABELS while car exhibit remains active`() {
        val labels = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.FOREGROUND_OBJECT_LABELS
        assertTrue("car exhibit (2) must remain active", labels.containsKey(2))
        assertFalse("dining table (60) must not act as exhibit blocker", labels.containsKey(60))
        assertFalse("couch (57) must not act as exhibit blocker", labels.containsKey(57))
        assertFalse("laptop (63) must not act as exhibit blocker", labels.containsKey(63))
    }

    @Test
    fun `shouldShowUnlinkedBackgroundFace keeps crisp SRS2-rescued profile subject at 60deg visible and drops low roleProb`() {
        val rescued = com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
            hasAssignedPerson = false,
            isVideo = false,
            isDistantBystander = false,
            sceneType = FaceClusteringEngine.PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS,
            isViewerOnlyRecovery = false,
            isBackgroundPasserby = false,
            confirmedFace = true,
            isSideProfileOnly = false,
            isUnclearBlurryOnly = false,
            aiSubjectSaliency = 0.01f,
            aiDepthScore = 0.14f,
            isDepictedIdentityOnly = false,
            isNonCameraClutterPhoto = false,
            isPrintedPortraitLayout = false,
            yoloPersonScore = 0.95f,
            relWidth = 0.061f,
            absEulerY = 60.1f,
            isDegradedNoDrift = true,
            rawFeatureNorm = 21.3f,
            scrfdConfidence = 0.79f,
            juryRealHumanProb = 0.98f,
            roleProb = 0.724f
        )
        val lowProb = com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
            hasAssignedPerson = false,
            isVideo = false,
            isDistantBystander = false,
            sceneType = FaceClusteringEngine.PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS,
            isViewerOnlyRecovery = false,
            isBackgroundPasserby = false,
            confirmedFace = true,
            isSideProfileOnly = false,
            isUnclearBlurryOnly = false,
            aiSubjectSaliency = 0.01f,
            aiDepthScore = 0.14f,
            isDepictedIdentityOnly = false,
            isNonCameraClutterPhoto = false,
            isPrintedPortraitLayout = false,
            yoloPersonScore = 0.95f,
            relWidth = 0.061f,
            absEulerY = 60.1f,
            isDegradedNoDrift = true,
            rawFeatureNorm = 21.3f,
            scrfdConfidence = 0.79f,
            juryRealHumanProb = 0.98f,
            roleProb = 0.30f
        )
        assertTrue("Expected crisp SRS2-rescued 60deg subject to stay visible", rescued)
        assertFalse("Expected low roleProb face to stay hidden", lowProb)
    }
}
