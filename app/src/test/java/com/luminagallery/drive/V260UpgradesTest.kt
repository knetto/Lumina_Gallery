package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.BorderReflectionHelper
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.PhotoExifSignals
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SocialCoOccurrenceGraph
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class V260UpgradesTest {

    // --- Phase 1: Pig / Swine / Livestock / Statue-as-Dog Hardening ---

    @Test
    fun `pig taxonomy exposes piggyBankProb and statueOrToyMass and blocks dog misclassification`() {
        val probs = FloatArray(1000)
        probs[719] = 0.28f // piggy bank
        probs[850] = 0.14f // teddy bear
        val a = AnimalTaxonomy.analyze(probs)
        assertEquals(0.28f, a.piggyBankProb, 1e-4f)
        assertTrue("Expected statueOrToyMass >= 0.40, got ${a.statueOrToyMass}", a.statueOrToyMass >= 0.40f)
    }

    @Test
    fun `guinea pig label never expands single-word pig synonym tokens`() {
        val tokens = SmartObjectVocabulary.buildSearchTokens(listOf("Guinea Pig"))
        assertTrue("Expected cavia/guinea tokens present", tokens.contains("cavia") && tokens.contains("guinea"))
        assertFalse("Guinea pig must NEVER expand swine keyword 'varken'", tokens.contains("varken"))
        assertFalse("Guinea pig must NEVER expand swine keyword 'boar'", tokens.contains("boar"))
    }

    @Test
    fun `SubjectVerificationJury vetoes pig-as-dog and recognizes non-pet wild rejection prefixes`() {
        assertTrue(SubjectVerificationJury.isNonPetWildRejectionReason("masked-wild-printed-or-screen"))
        assertTrue(SubjectVerificationJury.isNonPetWildRejectionReason("tagger-statue-or-toy"))
        assertTrue(SubjectVerificationJury.isNonPetWildRejectionReason("flat-depiction"))
        assertTrue(SubjectVerificationJury.isNonPetWildRejectionReason("masked-comb-wild"))

        val wildScores = FloatArray(SubjectVerificationJury.PetConcept.entries.size)
        wildScores[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.080f
        wildScores[SubjectVerificationJury.PetConcept.PIG_BOAR.ordinal] = 0.078f
        wildScores[SubjectVerificationJury.PetConcept.FARM_ANIMAL.ordinal] = 0.072f
        val verdict = SubjectVerificationJury.judgePet(
            tightScores = wildScores,
            wideScores = wildScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            hasLivestockOrZooInScene = false,
            temperature = SubjectVerificationJury.DEFAULT_TEMPERATURE,
            strongDualDetectorConfirmation = false,
            isPrintedOrScreenDepiction = false,
            isDepthFlatPlane = false
        )
        assertTrue("Expected pig+farm rival to veto DOG claim, got $verdict", verdict.reject)
    }

    // --- Phase 2: Half-Offscreen Edge Face & Screenshot Rescue ---

    @Test
    fun `BorderReflectionHelper reflectIndex reflects symmetrically across both edges`() {
        assertEquals(0, BorderReflectionHelper.reflectIndex(-1, 5))
        assertEquals(1, BorderReflectionHelper.reflectIndex(-2, 5))
        assertEquals(4, BorderReflectionHelper.reflectIndex(-5, 5))
        assertEquals(0, BorderReflectionHelper.reflectIndex(0, 5))
        assertEquals(4, BorderReflectionHelper.reflectIndex(4, 5))
        assertEquals(4, BorderReflectionHelper.reflectIndex(5, 5))
        assertEquals(3, BorderReflectionHelper.reflectIndex(6, 5))
    }

    @Test
    fun `border-clipped foreground companion is exempted from attach-only blur and profile gates`() {
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.55f,
                faceWidthPx = 80f,
                faceHeightPx = 120f,
                imageWidthPx = 1080f,
                isBorderClippedFace = true
            )
        )
        assertFalse(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 85f,
                faceHeightPx = 135f,
                imageWidthPx = 1080f,
                sharpnessScore = 8f,
                contrastScore = 15f,
                rawFeatureNorm = 15.0f,
                isFlagshipR50OrR100 = true,
                isFlagshipR100 = true,
                scrfdConfidence = 0.56f,
                isBorderClippedForeground = true
            )
        )
    }

    // --- Phase 3: Optical Bokeh, Hardware Depth Trailers, 2D/3D Gaze, Contact Graph & Social Graph ---

    @Test
    fun `computeFaceLocalBokehRatio separates sharp foreground subject from blurry background ring`() {
        val gw = 64
        val gh = 64
        val luma = FloatArray(gw * gh) { idx ->
            val x = idx % gw
            val y = idx / gw
            // Sharp checkerboard inside center face [24..40, 24..40]; smooth gradient outside
            if (x in 24..40 && y in 24..40) {
                if ((x + y) % 2 == 0) 240f else 15f
            } else {
                128f
            }
        }
        val ratio = DepthSubjectScorer.computeFaceLocalBokehRatio(
            lumaGrid = luma,
            gridW = gw,
            gridH = gh,
            faceBox = PersonMemoryEngine.FaceBox(0.375f, 0.375f, 0.625f, 0.625f)
        )
        assertTrue("Expected crisp foreground bokeh ratio > 1.5, got $ratio", ratio > 1.5f)
    }

    @Test
    fun `PhotoExifSignalExtractor finds embedded DDF JPEG and Samsung SEFT PNG trailer ranges`() {
        val marker = "Item:Semantic=\"Depth\"".toByteArray(Charsets.US_ASCII)
        val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte()) +
            ByteArray(80) { 0x11 } +
            byteArrayOf(0xFF.toByte(), 0xD9.toByte())
        val tail = ByteArray(16) + marker + ByteArray(8) + fakeJpeg + ByteArray(4)
        val range = PhotoExifSignalExtractor.findEmbeddedTrailerDepthImageRange(tail, tail.size)
        assertNotNull("Expected DDF trailer JPEG range to be detected", range)
        assertEquals(fakeJpeg.size, (range!!.last - range.first + 1))

        val seftMarker = "DepthMap_Data".toByteArray(Charsets.US_ASCII)
        val pngHeader = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)
        val pngIend = byteArrayOf(0x49, 0x45, 0x4E, 0x44, 0xAE.toByte(), 0x42, 0x60, 0x82.toByte())
        val fakePng = pngHeader + ByteArray(72) { 0x22 } + pngIend
        val seftTail = seftMarker + ByteArray(4) + fakePng
        val pngRange = PhotoExifSignalExtractor.findEmbeddedTrailerDepthImageRange(seftTail, seftTail.size)
        assertNotNull("Expected Samsung SEFT PNG range to be detected", pngRange)
        assertEquals(fakePng.size, (pngRange!!.last - pngRange.first + 1))

        assertNull(PhotoExifSignalExtractor.findEmbeddedTrailerDepthImageRange(ByteArray(100), 100))

        val sig = PhotoExifSignals(focalLength35mm = 26, digitalZoomRatio = 2.0f)
        assertEquals(52f, sig.effectiveFocal35mm, 1e-3f)
    }

    @Test
    fun `FaceGazeScorer calibrates FOV with focal length and detects shared attention vs downward bystander`() {
        // Off-center face at x=0.80: wider 14mm expects stronger yaw toward lens than 85mm telephoto
        val (sWide, angWide) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 16f, gazePitchDeg = 0f, centerX = 0.80f, centerY = 0.50f, effectiveFocal35mm = 14f
        )
        val (sTele, angTele) = FaceGazeScorer.scoreCameraEyeContact(
            gazeYawDeg = 16f, gazePitchDeg = 0f, centerX = 0.80f, centerY = 0.50f, effectiveFocal35mm = 85f
        )
        assertTrue("Expected distinct optical-axis angles for 14mm vs 85mm ($angWide vs $angTele)", abs(angWide - angTele) > 2.5f)
        assertTrue(sWide in 0f..1f && sTele in 0f..1f)

        val fA = FaceClusteringEngine.FaceSalienceInput(
            index = 0, box = PersonMemoryEngine.FaceBox(0.20f, 0.30f, 0.30f, 0.45f),
            cameraGazeYawDeg = -25f, cameraGazePitchDeg = -14f, cameraEyeContactScore = 0.70f, inForegroundDepthPlane = true
        )
        val fB = FaceClusteringEngine.FaceSalienceInput(
            index = 1, box = PersonMemoryEngine.FaceBox(0.70f, 0.30f, 0.80f, 0.45f),
            cameraGazeYawDeg = 25f, cameraGazePitchDeg = -14f, cameraEyeContactScore = 0.70f, inForegroundDepthPlane = true
        )
        val fBg = FaceClusteringEngine.FaceSalienceInput(
            index = 2, box = PersonMemoryEngine.FaceBox(0.05f, 0.45f, 0.09f, 0.52f),
            cameraGazeYawDeg = 5f, cameraGazePitchDeg = -32f, gazeConfidence = 0.80f, inForegroundDepthPlane = false
        )
        val (shared, _) = FaceGazeScorer.computeSharedAttentionAndDisengagement(
            faceIdx = 0, box = fA.box, gazeYawDeg = -25f, gazePitchDeg = -14f, gazeConfidence = 0.9f,
            allFaces = listOf(fA, fB, fBg)
        )
        val (_, soloDown) = FaceGazeScorer.computeSharedAttentionAndDisengagement(
            faceIdx = 2, box = fBg.box, gazeYawDeg = 5f, gazePitchDeg = -32f, gazeConfidence = 0.80f,
            allFaces = listOf(fA, fB, fBg)
        )
        assertTrue("Expected shared attention > 0.3 between converging peers, got $shared", shared > 0.3f)
        assertTrue("Expected peripheral downward-looking face flagged as soloDownwardDisengaged", soloDown)
    }

    @Test
    fun `SemanticSegmentationEngine buildSocialContactGraph links same-depth huddle and flags occluded bystander`() {
        val b0 = PersonMemoryEngine.FaceBox(0.30f, 0.30f, 0.45f, 0.55f)
        val b1 = PersonMemoryEngine.FaceBox(0.42f, 0.30f, 0.57f, 0.55f)
        val b2 = PersonMemoryEngine.FaceBox(0.38f, 0.25f, 0.48f, 0.45f) // overlaps foreground at far depth!
        val res = SemanticSegmentationEngine.buildSocialContactGraph(
            faceBoxes = listOf(b0, b1, b2),
            matchedPersons = listOf(null, null, null),
            faceDepths = floatArrayOf(0.80f, 0.78f, 0.28f),
            knownAnchorIndices = setOf(0)
        )
        assertTrue("Same-depth touching pair must form dominant contact component", res[0].inDominantContactComponent && res[1].inDominantContactComponent)
        assertTrue("Friend touching known anchor must inherit touchingKnownAnchor", res[1].touchingKnownAnchor)
        assertTrue("Far face behind closer occluder must set depthDisjointOccluderOverlap", res[2].depthDisjointOccluderOverlap)
    }

    @Test
    fun `SocialCoOccurrenceGraph identifies ego from selfies and computes multi-day PMI affinity`() {
        val day = 86_400_000L
        val apps = listOf(
            Triple("p1", "ego", 1L * day), Triple("p1", "friend", 1L * day),
            Triple("p2", "ego", 4L * day), Triple("p2", "friend", 4L * day),
            Triple("p3", "ego", 9L * day), Triple("p3", "friend", 9L * day),
            Triple("p4", "stranger", 12L * day)
        )
        val g = SocialCoOccurrenceGraph.buildFromAppearances(
            appearances = apps,
            frontSelfieCounts = mapOf("ego" to 5, "friend" to 1),
            namedOrFavoritePersonIds = emptySet()
        )
        assertEquals("ego", g.egoPersonId)
        val fAff = g.scoreCandidateAffinity("friend", setOf("ego"))
        val sAff = g.scoreCandidateAffinity("stranger", setOf("ego"))
        assertTrue("Expected multi-day companion affinity >= 0.50, got $fAff", fAff >= 0.50f)
        assertEquals(0f, sAff, 1e-4f)
    }

    @Test
    fun `QwenRoleReasonerCore zoomed crop selection, prompt note and 2-view flip ensembling`() {
        val fSmall = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, left = 0.01f, top = 0.40f, right = 0.05f, bottom = 0.48f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name, beforePrimary = false,
            relW = 0.04f, aiDepth = 0.5f, aiSaliency = 0.4f, matchedPersonHeight = 0.2f, sharpness = 12f, absEulerY = 10f
        )
        val fBig = fSmall.copy(faceIndex = 1, somNumber = 2, left = 0.40f, right = 0.60f, relW = 0.20f)
        val selected = QwenRoleReasonerCore.selectZoomedCropFaces(listOf(fSmall, fBig), posterCue = false)
        assertEquals(listOf(1), selected.map { it.somNumber })

        val prompt = QwenRoleReasonerCore.buildUserPromptWithContext(
            faces = listOf(fSmall, fBig),
            galleryPriors = mapOf(0 to QwenRoleReasonerCore.FaceGalleryPrior(socialAffinityScore = 0.80f)),
            hasZoomedCropStrip = true
        )
        assertTrue(prompt.contains("zoomed high-resolution crops"))
        assertTrue(prompt.contains("frequent companion"))

        assertTrue(QwenRoleReasonerCore.needsSecondViewEnsemble(0.50f, 0.50f))
        assertTrue(QwenRoleReasonerCore.needsSecondViewEnsemble(0.90f, 0.30f))
        assertFalse(QwenRoleReasonerCore.needsSecondViewEnsemble(0.92f, 0.88f))

        val mirrored = QwenRoleReasonerCore.mirrorFacesHorizontally(listOf(fSmall))
        assertEquals(0.95f, mirrored[0].left, 1e-4f)
        assertEquals(0.99f, mirrored[0].right, 1e-4f)
        assertEquals(0.50f, QwenRoleReasonerCore.combineTwoViewLogOdds(0.20f, 0.80f), 1e-3f)
    }

    @Test
    fun `MotionPhoto parallax distinguishes steady subject from walking passerby under camera pan`() {
        val base = listOf(
            PersonMemoryEngine.FaceBox(0.30f, 0.30f, 0.38f, 0.42f), // steady subject A
            PersonMemoryEngine.FaceBox(0.50f, 0.30f, 0.58f, 0.42f), // steady subject B
            PersonMemoryEngine.FaceBox(0.70f, 0.30f, 0.76f, 0.40f)  // walking passerby C
        )
        // Global camera pan +0.02 X, +0.005 Y; passerby C moves an extra +0.05 X!
        val alt = listOf(
            PersonMemoryEngine.FaceBox(0.32f, 0.305f, 0.40f, 0.425f),
            PersonMemoryEngine.FaceBox(0.52f, 0.305f, 0.60f, 0.425f),
            PersonMemoryEngine.FaceBox(0.77f, 0.305f, 0.83f, 0.405f)
        )
        val states = FaceClusteringEngine.classifyMotionPhotoParallax(base, listOf(alt))
        assertEquals(1, states[0])
        assertEquals(1, states[1])
        assertEquals(-1, states[2])
    }

    @Test
    fun `PetRecognitionEngine classifyPetSalience suppresses only tiny distant background animals`() {
        val human = listOf(PersonMemoryEngine.FaceBox(0.4f, 0.3f, 0.6f, 0.6f))
        val tinyBg = PersonMemoryEngine.FaceBox(0.05f, 0.40f, 0.10f, 0.48f) // area = 0.004
        assertFalse(
            PetRecognitionEngine.classifyPetSalience(
                box = tinyBg, aiDepth = 0.20f, aiSaliency = 0.08f,
                sceneMaxDepth = 0.80f, humanFaceBoxes = human, hasStrongDomesticSpeciesConfirm = false
            )
        )
        val fgDog = PersonMemoryEngine.FaceBox(0.20f, 0.40f, 0.60f, 0.85f)
        assertTrue(
            PetRecognitionEngine.classifyPetSalience(
                box = fgDog, aiDepth = 0.75f, aiSaliency = 0.85f,
                sceneMaxDepth = 0.80f, humanFaceBoxes = human, hasStrongDomesticSpeciesConfirm = true
            )
        )
    }

    @Test
    fun `SceneRoleSetTransformer applyContextPriorShift boosts contact and penalizes occluder backlit screen and pure poster`() {
        val base = 0.50f
        val boosted = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = base, knownCompanionPrior = 0.8f, burstMotionState = 1,
            inDominantContactComponent = true, localBokehRatio = 1.9f, sharedAttentionScore = 0.8f
        )
        val occluded = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = base, knownCompanionPrior = 0f, burstMotionState = 0,
            depthDisjointOccluderOverlap = true, soloDownwardDisengaged = true
        )
        val backlit = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = base, knownCompanionPrior = 0f, burstMotionState = 0, isBacklitScreenCue = true
        )
        val poster = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = 0.70f, knownCompanionPrior = 0f, burstMotionState = 0, scenePrintedDepictionProb = 0.75f
        )
        assertTrue("Expected companion+steady+contact boost > 0.82, got $boosted", boosted > 0.82f)
        assertTrue("Expected occluder+disengaged penalty < 0.30, got $occluded", occluded < 0.30f)
        assertTrue("Expected backlit screen penalty < 0.35, got $backlit", backlit < 0.35f)
        assertTrue("Expected pure poster (>=0.65) suppression < 0.25, got $poster", poster < 0.25f)
    }
}
