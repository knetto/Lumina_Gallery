package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.DepthSubjectEngine
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class RecognitionUpgradesTest {

    private fun arcVec(vararg weights: Pair<Int, Float>): FloatArray {
        val v = FloatArray(512)
        for ((idx, w) in weights) v[idx] = w
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun petVec(dim: Int, visualAxis: Int, coatBin: Int = 2): FloatArray {
        val v = FloatArray(dim)
        val coatBase = PetRecognitionEngine.PET_BREED_SLOTS
        v[coatBase + coatBin] = 0.25f
        v[coatBase + 24 + coatBin] = 0.25f
        val spatialBase = PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS
        v[spatialBase] = 0.20f
        val visStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        v[visStart + visualAxis] = 1.0f
        if (dim == PetRecognitionEngine.PET_HYBRID_EMBEDDING_DIM) {
            v[visStart + PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS + visualAxis] = 0.55f
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    @Test
    fun exifSubjectAreaParserRotatesAndFlipsIntoUprightCoordinates() {
        assertTrue(PhotoExifSignalExtractor.isFrontCameraLens("iPhone 15 Pro front TrueDepth camera 2.69mm f/1.9"))
        assertTrue(PhotoExifSignalExtractor.isFrontCameraLens("Front Camera"))
        assertFalse(PhotoExifSignalExtractor.isFrontCameraLens("iPhone 15 Pro back triple camera 6.765mm f/1.78"))

        // 4000x3000 landscape sensor with rect at (1000, 1500, 400x400) -> center (0.25, 0.50)
        val upright = PhotoExifSignalExtractor.parseSubjectAreaBox("1000,1500,400,400", 4000, 3000, rotationDegrees = 0)
        assertNotNull(upright)
        assertEquals(0.25f, upright!!.centerX, 0.01f)
        assertEquals(0.50f, upright.centerY, 0.01f)

        // Rotated 90 degrees CW: (x, y) -> (1 - y, x) => (0.50, 0.25)
        val rot90 = PhotoExifSignalExtractor.parseSubjectAreaBox("1000,1500,400,400", 4000, 3000, rotationDegrees = 90)
        assertNotNull(rot90)
        assertEquals(0.50f, rot90!!.centerX, 0.01f)
        assertEquals(0.25f, rot90.centerY, 0.01f)

        // Rotated 270 degrees CW: (x, y) -> (y, 1 - x) => (0.50, 0.75)
        val rot270 = PhotoExifSignalExtractor.parseSubjectAreaBox("1000,1500,400,400", 4000, 3000, rotationDegrees = 270)
        assertNotNull(rot270)
        assertEquals(0.50f, rot270!!.centerX, 0.01f)
        assertEquals(0.75f, rot270.centerY, 0.01f)
    }

    @Test
    fun personRelativeDepthPlanesHandleTableCompressionAndBimodalCrowds() {
        // 4 seated dinner companions compressed by a near foreground table to raw depths 0.30..0.44:
        // span is small (< 0.18), so NO bimodal split — everyone stays in the foreground plane!
        val compressed = DepthSubjectScorer.analyzePersonRelativeDepthPlanes(floatArrayOf(0.32f, 0.36f, 0.40f, 0.44f))
        assertEquals(0f, compressed.planeGap, 1e-4f)
        assertTrue(compressed.inForegroundPlane.all { it })

        // 2 foreground subjects (0.82, 0.78) + 2 distant background bystanders (0.20, 0.25):
        // strong bimodal split cleanly separates foreground plane from background plane!
        val bimodal = DepthSubjectScorer.analyzePersonRelativeDepthPlanes(floatArrayOf(0.82f, 0.78f, 0.20f, 0.25f))
        assertTrue("Expected large bimodal gap, got ${bimodal.planeGap}", bimodal.planeGap >= 0.40f)
        assertTrue(bimodal.inForegroundPlane[0])
        assertTrue(bimodal.inForegroundPlane[1])
        assertFalse(bimodal.inForegroundPlane[2])
        assertFalse(bimodal.inForegroundPlane[3])
        assertTrue(bimodal.relativeDepths[0] > 0.90f)
        assertTrue(bimodal.relativeDepths[2] < 0.15f)
    }

    @Test
    fun oneToOneMaskVerifiedPersonMatcherBlocksShoulderPeekingBystander() {
        // Foreground person occupies x=[0.20..0.60], y=[0.15..0.95] with a 24x24 pixel mask that
        // covers the head in the center (x=0.35..0.45, y=0.18..0.32) and torso below, while the
        // upper-right corner (x=0.52..0.58, y=0.16..0.24) is empty background air!
        val maskW = 24
        val maskH = 24
        val mask = FloatArray(maskW * maskH)
        for (my in 0 until maskH) {
            for (mx in 0 until maskW) {
                val nx = (mx + 0.5f) / maskW
                val ny = (my + 0.5f) / maskH
                // Head centered at nx=0.50 (ny=0..0.25), torso wider below (ny >= 0.25)
                val inHead = ny < 0.28f && nx in 0.28f..0.72f
                val inTorso = ny >= 0.28f && nx in 0.12f..0.88f
                mask[my * maskW + mx] = if (inHead || inTorso) 0.95f else 0.02f
            }
        }
        val fgPerson = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.20f, 0.15f, 0.60f, 0.95f),
            score = 0.92f,
            mask = mask,
            maskWidth = maskW,
            maskHeight = maskH
        )
        val fgFace = PersonMemoryEngine.FaceBox(0.35f, 0.18f, 0.45f, 0.30f)
        // Tiny bystander peeking in the upper-right empty corner of fgPerson's bounding box
        val peekerFace = PersonMemoryEngine.FaceBox(0.52f, 0.16f, 0.56f, 0.21f)

        val matched = SemanticSegmentationEngine.matchFacesToScenePersons(
            faceBoxes = mapOf(0 to fgFace, 1 to peekerFace),
            persons = listOf(fgPerson)
        )
        assertNotNull("Foreground face must claim its person", matched[0])
        assertNull("Shoulder-peeking bystander must NOT steal foreground person", matched[1])
    }

    @Test
    fun fFormationAndSoloPhotobomberAndLargePosedGroupSalienceWorkCleanly() {
        // 1. Two mutually facing partners (left person looking right +25°, right person looking left -25°)
        val partnerL = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.25f, 0.30f, 0.37f, 0.45f),
            signedEulerY = 25f,
            absEulerY = 25f
        )
        val partnerR = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.55f, 0.31f, 0.67f, 0.46f),
            signedEulerY = -25f,
            absEulerY = 25f
        )
        val turnedAway = FaceClusteringEngine.FaceSalienceInput(
            index = 2,
            box = PersonMemoryEngine.FaceBox(0.82f, 0.34f, 0.87f, 0.41f),
            signedEulerY = 48f,
            absEulerY = 48f
        )
        val fForm = FaceClusteringEngine.computeFFormationCohesionIds(listOf(partnerL, partnerR, turnedAway))
        assertTrue(0 in fForm)
        assertTrue(1 in fForm)
        assertFalse(2 in fForm)

        // 2. Solo close-up portrait + 1 tiny blurry photobomber behind them (2-face photo)
        val soloHero = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.32f, 0.22f, 0.58f, 0.54f), // 26% wide
            sharpnessScore = 24f,
            matchedPersonHeight = 0.72f,
            aiSubjectSaliency = 0.92f,
            aiDepthScore = 0.88f,
            yoloPersonScore = 0.94f
        )
        val photobomber = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.76f, 0.38f, 0.81f, 0.44f), // 5% wide (ratio 0.19)
            sharpnessScore = 9f,
            matchedPersonHeight = 0.12f,
            aiSubjectSaliency = 0.08f,
            aiDepthScore = 0.18f,
            yoloPersonScore = 0.45f,
            relativeDepthInGroup = 0.0f,
            inForegroundDepthPlane = false,
            depthPlaneGap = 0.65f
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(soloHero, photobomber))
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, decisions[0]?.tier)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, decisions[1]?.tier)
        assertTrue("Photobomber behind solo portrait should be marked isDistantBystander", decisions[1]?.isDistantBystander == true)

        // 3. 36-person wedding/graduation group must NOT hit the old 30-person ceiling
        val bigGroup = (0 until 36).map { idx ->
            val col = idx % 12
            val row = idx / 12
            val l = 0.04f + col * 0.075f
            val t = 0.25f + row * 0.12f
            FaceClusteringEngine.FaceSalienceInput(
                index = idx,
                box = PersonMemoryEngine.FaceBox(l, t, l + 0.045f, t + 0.060f),
                sharpnessScore = 18f,
                matchedPersonHeight = 0.22f,
                aiSubjectSaliency = 0.55f,
                aiDepthScore = 0.52f,
                yoloPersonScore = 0.80f,
                scenePersonCount = 36
            )
        }
        val groupDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(bigGroup)
        val keptCount = groupDecisions.values.count { it.tier == FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT }
        assertTrue("Expected >= 30 of 36 posed group members kept, got $keptCount", keptCount >= 30)
    }

    @Test
    fun scrfdOnlyQualityScorePreservesHighQualityWhileLegacyBlazeFaceStaysLow() {
        val scrfdScore = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 180f,
            faceHeightPx = 220f,
            imageWidthPx = 1000f,
            eulerY = 8f,
            eulerX = 4f,
            leftEyeOpen = null,
            rightEyeOpen = null,
            smilingProb = null,
            sharpnessScore = 24f,
            detectedByMlKit = false,
            landmarkCompletenessCount = 5,
            scrfdConfidence = 0.88f,
            rawFeatureNorm = 23.5f
        )
        val legacyBlazeScore = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 180f,
            faceHeightPx = 220f,
            imageWidthPx = 1000f,
            eulerY = 8f,
            eulerX = 4f,
            leftEyeOpen = null,
            rightEyeOpen = null,
            smilingProb = null,
            sharpnessScore = 24f,
            detectedByMlKit = false,
            landmarkCompletenessCount = 4
        )
        assertTrue("Crisp SCRFD+FIQA face should score >= 0.70, got $scrfdScore", scrfdScore >= 0.70f)
        assertTrue("Legacy BlazeFace-only without SCRFD/norm must stay penalized (< 0.52), got $legacyBlazeScore", legacyBlazeScore < 0.52f)
    }

    @Test
    fun torsoCodecRoundTripsAndMaskFiltersBackgroundColor() {
        val w = 16
        val h = 16
        // Center person wears bright red shirt (0xFFE02020), exterior background is bright blue (0xFF1030E0)
        val pixelsA = IntArray(w * h)
        val pixelsB = IntArray(w * h)
        val mask = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val inside = x in 4..11
                mask[y * w + x] = if (inside) 0.95f else 0.05f
                pixelsA[y * w + x] = if (inside) 0xFFE02020.toInt() else 0xFF1030E0.toInt() // blue bg
                pixelsB[y * w + x] = if (inside) 0xFFE02020.toInt() else 0xFF10D030.toInt() // green bg
            }
        }
        val descA = FaceClusteringEngine.computeTorsoClothingDescriptor(pixelsA, w, h, mask)
        val descB = FaceClusteringEngine.computeTorsoClothingDescriptor(pixelsB, w, h, mask)
        assertEquals(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, descA.size)
        val simMasked = FaceClusteringEngine.computeTorsoSimilarity(descA, descB)
        assertTrue("Mask-clean torso across completely different backgrounds must match (~1.0), got $simMasked", simMasked >= 0.98f)

        val encoded = FaceClusteringEngine.encodeTorsoDescriptor(descA)
        assertEquals(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, encoded.size)
        val decoded = FaceClusteringEngine.decodeTorsoDescriptor(encoded)
        assertNotNull(decoded)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(descA, decoded) >= 0.995f)
    }

    @Test
    fun recurringBackgroundDiscoveryFindsCompanionsAndRejectsBursts() {
        val vFriend = arcVec(0 to 0.95f, 1 to 0.31f)
        val vFriend2 = arcVec(0 to 0.92f, 1 to 0.39f)
        val vFriend3 = arcVec(0 to 0.94f, 2 to 0.34f)
        val t0 = 1_720_000_000_000L
        val sightings = listOf(
            FaceClusteringEngine.BackgroundMemorySighting("b1", "img1", vFriend, 0.2f, 0.2f, 0.25f, 0.27f, 0.55f, photoEpochMs = t0),
            FaceClusteringEngine.BackgroundMemorySighting("b2", "img2", vFriend2, 0.3f, 0.2f, 0.35f, 0.27f, 0.52f, photoEpochMs = t0 + 15 * 60_000L),
            FaceClusteringEngine.BackgroundMemorySighting("b3", "img3", vFriend3, 0.4f, 0.2f, 0.45f, 0.27f, 0.50f, photoEpochMs = t0 + 40 * 60_000L)
        )
        val found = FaceClusteringEngine.discoverRecurringBackgroundClusters(sightings)
        assertEquals(1, found.size)
        assertEquals(3, found.first().size)

        // Rapid 2-second burst of a passing stranger must NOT be promoted
        val burstStranger = listOf(
            FaceClusteringEngine.BackgroundMemorySighting("s1", "p1", vFriend, 0.2f, 0.2f, 0.25f, 0.27f, 0.55f, photoEpochMs = t0),
            FaceClusteringEngine.BackgroundMemorySighting("s2", "p2", vFriend2, 0.2f, 0.2f, 0.25f, 0.27f, 0.55f, photoEpochMs = t0 + 1_000L),
            FaceClusteringEngine.BackgroundMemorySighting("s3", "p3", vFriend3, 0.2f, 0.2f, 0.25f, 0.27f, 0.55f, photoEpochMs = t0 + 2_000L)
        )
        assertTrue(FaceClusteringEngine.discoverRecurringBackgroundClusters(burstStranger).isEmpty())
    }

    @Test
    fun crossDimPetMergeSuggestionsBridge608dDogAnd1376dCat() {
        val catCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_main",
            centroid = petVec(PetRecognitionEngine.PET_HYBRID_EMBEDDING_DIM, visualAxis = 0),
            sampleCount = 8,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p1", "p2", "p3")
        )
        val misclassifiedDog = FaceClusteringEngine.ClusterCandidate(
            personId = "dog_err",
            centroid = petVec(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, visualAxis = 0),
            sampleCount = 1,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            photoIds = setOf("p9")
        )
        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(catCluster, misclassifiedDog))
        assertEquals("Expected cross-dim 608-d <-> 1,376-d pet suggestion", 1, suggestions.size)
        assertEquals("cat_main", suggestions.first().targetPersonId)
        assertEquals("dog_err", suggestions.first().sourcePersonId)
    }

    @Test
    fun petPreJuryDeferralsAndPrintedDepictionVetoesWorkSafely() {
        // 1. Fluffy Poodle with probs[850] (teddy) = 0.40f deferred when deferWildToJury = true, blocked when false
        val poodleProbs = FloatArray(1000).apply {
            this[265] = 0.45f // toy poodle
            this[850] = 0.40f // teddy bear confusion
        }
        val poodleAnalysis = AnimalTaxonomy.analyze(poodleProbs)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = poodleProbs,
                analysis = poodleAnalysis,
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
                semanticScore = 0.80f,
                deferWildToJury = false
            )
        )
        assertEquals(
            PetRecognitionEngine.PetSpecies.DOG,
            PetRecognitionEngine.detectDomesticPet(
                probs = poodleProbs,
                analysis = poodleAnalysis,
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
                semanticScore = 0.80f,
                deferWildToJury = true
            )?.species
        )

        // 2. Budgie / cockatiel (mix of parrot + small colorful songbird) deferred when deferWildToJury = true
        val budgieProbs = FloatArray(1000).apply {
            this[90] = 0.16f // lorikeet
            this[11] = 0.24f // goldfinch
            this[92] = 0.14f // bee eater
        }
        val budgieAnalysis = AnimalTaxonomy.analyze(budgieProbs)
        assertEquals(
            PetRecognitionEngine.PetSpecies.BIRD,
            PetRecognitionEngine.detectDomesticPet(
                probs = budgieProbs,
                analysis = budgieAnalysis,
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_BIRD,
                semanticScore = 0.74f,
                deferWildToJury = true
            )?.species
        )
        // Wild duck / owl must still be strictly vetoed even with deferWildToJury = true!
        val duckProbs = FloatArray(1000).apply {
            this[97] = 0.65f // drake (duck)
            this[90] = 0.10f
        }
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = duckProbs,
                analysis = AnimalTaxonomy.analyze(duckProbs),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_BIRD,
                semanticScore = 0.75f,
                deferWildToJury = true
            )
        )

        // 3. Printed/screen pet veto in SubjectVerificationJury.judgePet
        val petScores = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.02f }
        petScores[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.22f
        val liveVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores,
            wideScores = petScores,
            claimed = SubjectVerificationJury.PetConcept.DOG
        )
        assertFalse(liveVerdict.reject)

        val printedVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores,
            wideScores = petScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            isPrintedOrScreenDepiction = true
        )
        assertTrue("Printed/screen pet must be rejected", printedVerdict.reject)
        assertEquals("printed-or-screen", printedVerdict.reason)

        // Borderline pet on a flat wall/poster plane (`isDepthFlatPlane = true`) is vetoed,
        // whereas the same scores on a 3D living pet (`isDepthFlatPlane = false`) are accepted!
        val borderlinePetScores = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.02f }.apply {
            this[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.21f
            this[SubjectVerificationJury.PetConcept.NO_ANIMAL.ordinal] = 0.202f
        }
        val flatVerdict = SubjectVerificationJury.judgePet(
            tightScores = borderlinePetScores,
            wideScores = borderlinePetScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            isDepthFlatPlane = true
        )
        assertTrue("Flat printed plane pet must be rejected", flatVerdict.reject)
        assertEquals("flat-depiction", flatVerdict.reason)
    }

    @Test
    fun qwenUpgradesAdaptiveResolutionContextPromptAndSubsetBurstDedup() {
        val smallUncertain = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, faceId = "f0", bgFaceId = null,
            left = 0.40f, top = 0.30f, right = 0.435f, bottom = 0.35f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = false, relW = 0.035f, aiDepth = 0.42f, aiSaliency = 0.18f,
            matchedPersonHeight = 0.16f, sharpness = 14f, absEulerY = 12f,
            relativeDepth = 0.72f, inForegroundDepthPlane = true
        )
        val bigFg = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 1, somNumber = 2, faceId = "f1", bgFaceId = null,
            left = 0.15f, top = 0.25f, right = 0.32f, bottom = 0.48f,
            gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S.name,
            beforePrimary = true, relW = 0.17f, aiDepth = 0.85f, aiSaliency = 0.90f,
            matchedPersonHeight = 0.65f, sharpness = 24f, absEulerY = 5f
        )

        // Verified optimal resolution keeps 768px whenever any face is small (< 8% width) or posterCue,
        // and steps down to fast 512px when every face is already large (relW >= 0.08f, verified 0 extra errors on DEV & -3 on V2)
        assertEquals(QwenRoleReasonerCore.VERIFIED_MAX_EDGE, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(smallUncertain, bigFg)))
        assertEquals(QwenRoleReasonerCore.LARGE_FACE_FAST_MAX_EDGE, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(bigFg)))
        assertEquals(QwenRoleReasonerCore.VERIFIED_MAX_EDGE, QwenRoleReasonerCore.adaptiveResolutionForFaces(listOf(bigFg), posterCue = true))

        // Table-compressed face in foreground depth plane stays UNCERTAIN (whereas without
        // relativeDepth it would lock to CONFIDENT_B due to raw aiDepth=0.32!)
        val rawCompressedLocked = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = false,
            isPosedGroup = false,
            isDistantBystander = false,
            relW = 0.032f,
            aiSaliency = 0.08f,
            aiDepth = 0.32f,
            sharpness = 14f,
            matchedPersonHeight = 0.15f,
            hasNoFg = false,
            posterCue = false
        )
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B, rawCompressedLocked)
        val tableCompressedGate = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = false,
            isPosedGroup = false,
            isDistantBystander = false,
            relW = 0.032f,
            aiSaliency = 0.08f,
            aiDepth = 0.32f,
            sharpness = 14f,
            matchedPersonHeight = 0.15f,
            hasNoFg = false,
            posterCue = false,
            relativeDepth = 0.68f,
            inForegroundDepthPlane = true
        )
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, tableCompressedGate)

        // Personal-gallery prior prompt injects concise cross-photo memory cues ONLY when priors exist,
        // and keeps the clean base prompt (never noisy single-frame depth text) when priors are empty!
        val prompt = QwenRoleReasonerCore.buildUserPromptWithContext(
            faces = listOf(smallUncertain, bigFg),
            galleryPriors = mapOf(
                0 to QwenRoleReasonerCore.FaceGalleryPrior(
                    isNamedOrFavorite = true,
                    knownPhotoCount = 42,
                    distinctDays = 18,
                    burstAppearances = 3,
                    burstTotalFrames = 3
                )
            )
        )
        assertTrue(prompt.contains("known saved person"))
        assertTrue(prompt.contains("42 photos"))
        assertTrue(prompt.contains("steady across burst"))
        val noPriorPrompt = QwenRoleReasonerCore.buildUserPromptWithContext(
            faces = listOf(smallUncertain, bigFg),
            galleryPriors = emptyMap()
        )
        assertEquals(QwenRoleReasonerCore.buildUserPrompt(2), noPriorPrompt)

        // Tier-2 flickering bystander burst dedup: keyframe has 3 faces, sibling has 2 faces
        // (1 distant bystander flickered out), yet sibling's UNCERTAIN face maps cleanly at IoU >= 0.32!
        val flickerBystander = smallUncertain.copy(
            faceIndex = 2, somNumber = 3, left = 0.85f, right = 0.88f, top = 0.40f, bottom = 0.44f,
            gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B.name
        )
        val kfPayload = QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "kf", totalFaces = 3, scenePersonCount = 3, hasNoFg = false, posterCue = false,
            faces = listOf(smallUncertain, bigFg, flickerBystander)
        )
        val sibPayload = QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "sib", totalFaces = 2, scenePersonCount = 2, hasNoFg = false, posterCue = false,
            faces = listOf(smallUncertain.copy(left = 0.402f, right = 0.437f), bigFg)
        )
        val t = 1_720_000_000_000L
        val plan = QwenRoleReasonerCore.selectBurstKeyframesAndSiblings(
            listOf(
                QwenRoleReasonerCore.BurstReviewCandidate("kf", "DCIM", t, 0x12345678L, kfPayload),
                QwenRoleReasonerCore.BurstReviewCandidate("sib", "DCIM", t + 2_000L, 0x12345679L, sibPayload)
            )
        )
        assertEquals(listOf("kf"), plan.keyframeItemIds)
        assertEquals("kf", plan.siblingToKeyframeFaceMap["sib"]?.first)
    }

    @Test
    fun memoryReconciliationBlocksSingleStaleAutoAnchorHijack() {
        val faces = (1..10).map { i ->
            PersonMemoryEngine.ActiveFaceSnapshot(
                faceId = "f$i",
                itemId = "item$i",
                personId = "p_large",
                box = PersonMemoryEngine.FaceBox(0.3f, 0.3f, 0.5f, 0.5f),
                qualityScore = 0.8f,
                cropPath = null
            )
        }
        val largeCluster = PersonMemoryEngine.ActiveClusterSnapshot(
            personId = "p_large",
            memoryId = null,
            name = "",
            isFavorite = false,
            isHidden = false,
            coverFaceId = "f1",
            coverPhotoId = "item1",
            sampleCount = 10,
            photoIds = faces.mapTo(HashSet()) { it.itemId },
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        val staleMem = SavedPersonMemoryEntity(
            memoryId = "mem_stale",
            name = "WrongPerson",
            isFavorite = false,
            isHidden = false,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            updatedAtEpochMs = 1L
        )
        val singleAutoAnchor = SavedPersonAnchorEntity(
            anchorId = "a1",
            memoryId = "mem_stale",
            itemId = "item1",
            bboxLeft = 0.3f,
            bboxTop = 0.3f,
            bboxRight = 0.5f,
            bboxBottom = 0.5f,
            isExcluded = false,
            isUserAssigned = false,
            originGroupId = "g1",
            qualityScore = 0.8f,
            updatedAtEpochMs = 1L
        )
        val planBlocked = PersonMemoryEngine.planReconciliation(
            memories = listOf(staleMem),
            anchors = listOf(singleAutoAnchor),
            clusters = listOf(largeCluster),
            faces = faces
        )
        assertTrue("1 stale auto-anchor must NOT hijack a 10-photo cluster", planBlocked.links.isEmpty())

        // Explicit user-assigned anchor MUST still reconcile immediately!
        val explicitAnchor = singleAutoAnchor.copy(isUserAssigned = true)
        val planAllowed = PersonMemoryEngine.planReconciliation(
            memories = listOf(staleMem),
            anchors = listOf(explicitAnchor),
            clusters = listOf(largeCluster),
            faces = faces
        )
        assertEquals(1, planAllowed.links.size)
        assertEquals("WrongPerson", planAllowed.links.first().memory.name)
    }
}
