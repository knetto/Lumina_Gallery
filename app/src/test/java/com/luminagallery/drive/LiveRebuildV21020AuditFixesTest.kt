package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.SingleShotBystanderCandidate
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetVerdict
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.WildRivalEvidence
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class LiveRebuildV21020AuditFixesTest {

    private fun unitVec512(seed: Int): FloatArray {
        val out = FloatArray(512)
        out[seed % 512] = 1f
        return out
    }

    private fun blendedVec512(a: FloatArray, b: FloatArray, cosWithA: Float): FloatArray {
        val sinPart = sqrt((1f - cosWithA * cosWithA).coerceAtLeast(0f))
        return FloatArray(512) { i -> a[i] * cosWithA + b[i] * sinPart }
    }

    private fun faceScores(vararg entries: Pair<FaceConcept, Float>): FloatArray {
        val out = FloatArray(FaceConcept.entries.size) { 0.01f }
        for ((c, v) in entries) out[c.ordinal] = v
        return out
    }

    private fun petScores(vararg entries: Pair<PetConcept, Float>): FloatArray {
        val out = FloatArray(PetConcept.entries.size) { 0.01f }
        for ((c, v) in entries) out[c.ordinal] = v
        return out
    }

    private fun imageNetProbs(vararg entries: Pair<Int, Float>): FloatArray {
        val out = FloatArray(1000)
        for ((idx, v) in entries) out[idx] = v
        return out
    }

    @Test
    fun `occluded foreground mirror selfie person passes non-face-object check while pareidolia stays blocked`() {
        // Real Snapchat-544411768.jpg mirror selfie metrics (phone held over lower face)
        val mirrorSelfieCorroborated = SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.76f,
            landmarkCompletenessCount = 4,
            yoloPersonScore = 0.88f,
            matchedPersonHeight = 0.37f,
            confirmedHumanGroupScene = true,
            realHumanProb = 0.91f,
            topNonHumanProb = 0.04f,
            clearFaceOccProb = 0.57f,
            dominantOccProb = 0.39f,
            tightRealHumanScore = 0.073f,
            dualDetectorCorroborated = true,
            nonFaceObjectScore = 0.081f
        )
        assertTrue("Occluded living mirror-selfie face must be corroborated", mirrorSelfieCorroborated)
        assertFalse(
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.073f,
                nonFaceObjectCos = 0.081f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = mirrorSelfieCorroborated
            )
        )

        // Control: non-face object with huge nfo gap (> 0.015) or weak body / low realHumanProb stays blocked
        val pareidolia = SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.76f,
            landmarkCompletenessCount = 4,
            yoloPersonScore = 0.88f,
            matchedPersonHeight = 0.37f,
            confirmedHumanGroupScene = true,
            realHumanProb = 0.91f,
            topNonHumanProb = 0.04f,
            clearFaceOccProb = 0.57f,
            dominantOccProb = 0.39f,
            tightRealHumanScore = 0.073f,
            dualDetectorCorroborated = true,
            nonFaceObjectScore = 0.110f
        )
        assertFalse("Large nonFaceObject margin must NOT be rescued", pareidolia)
    }

    @Test
    fun `corroborated real close-up selfie survives tight CARTOON spike while true comic book stays rejected`() {
        // Real close-up glasses selfie (20250826_154414.jpg): wide view overwhelmingly real, tight spiked CARTOON
        val selfie = SubjectVerificationJury.judgeFace(
            tightScores = faceScores(FaceConcept.REAL_HUMAN to 0.100f, FaceConcept.CARTOON to 0.110f),
            wideScores = faceScores(FaceConcept.REAL_HUMAN to 0.130f, FaceConcept.CARTOON to 0.040f),
            isDepthFlatPlane = false,
            hasStrongLivingCorroboration = true,
            temperature = 112.8f
        )
        assertFalse("Corroborated real close-up selfie must not be killed by tight-CARTOON (reason=${selfie.reason})", selfie.reject)

        // Control: comic book cover (20240416_200142.jpg Witcher Ronin) stays rejected
        val comicBook = SubjectVerificationJury.judgeFace(
            tightScores = faceScores(FaceConcept.REAL_HUMAN to 0.060f, FaceConcept.ILLUSTRATION to 0.115f),
            wideScores = faceScores(FaceConcept.REAL_HUMAN to 0.055f, FaceConcept.ILLUSTRATION to 0.110f),
            isDepthFlatPlane = false,
            hasStrongLivingCorroboration = true,
            temperature = 112.8f
        )
        assertTrue("True comic book illustration must stay rejected", comicBook.reject)
    }

    @Test
    fun `foreground no-drift portraits and small-group high-roleProb ride subjects are not demoted as bystanders`() {
        val embSolo = unitVec512(1)
        val embLeftBoy = unitVec512(2)
        val embCoaster = unitVec512(3)
        val embCrowdStranger = unitVec512(4)
        val refs = listOf(unitVec512(99))

        val candidates = listOf(
            // Solo man unlocking van (20230713_165801.jpg): NEW_CLUSTER_SMALL_GROUP set isDegradedNoDrift=true
            SingleShotBystanderCandidate(
                personId = "p_van",
                faceId = "f_van",
                itemId = "i_van",
                embedding = embSolo,
                bboxLeft = 0.40f, bboxTop = 0.20f, bboxRight = 0.5506f, bboxBottom = 0.40f,
                qualityScore = 0.5570f,
                photoActiveFaceCount = 1,
                isCrowdOrStageOrVenueScene = false,
                isDegradedNoDrift = true,
                photoMaxFaceRelWidth = 0.1506f,
                roleProb = 0.6885f,
                hasKnownCoOccurringPerson = false
            ),
            // Left boy in 4-boy phone-chain photo (IMG_20190319_104454.jpg)
            SingleShotBystanderCandidate(
                personId = "p_chain",
                faceId = "f_chain",
                itemId = "i_chain",
                embedding = embLeftBoy,
                bboxLeft = 0.00f, bboxTop = 0.18f, bboxRight = 0.0622f, bboxBottom = 0.34f,
                qualityScore = 0.7734f,
                photoActiveFaceCount = 4,
                isCrowdOrStageOrVenueScene = false,
                isDegradedNoDrift = true,
                photoMaxFaceRelWidth = 0.2381f,
                roleProb = 0.9375f,
                hasKnownCoOccurringPerson = false
            ),
            // Rollercoaster front-row friend (20230501_182648.jpg) where ride label set isCrowdOrStageOrVenueScene=true
            SingleShotBystanderCandidate(
                personId = "p_coaster",
                faceId = "f_coaster",
                itemId = "i_coaster",
                embedding = embCoaster,
                bboxLeft = 0.68f, bboxTop = 0.36f, bboxRight = 0.7439f, bboxBottom = 0.48f,
                qualityScore = 0.46f,
                photoActiveFaceCount = 4,
                isCrowdOrStageOrVenueScene = true,
                isDegradedNoDrift = false,
                photoMaxFaceRelWidth = 0.0720f,
                roleProb = 0.9674f,
                hasKnownCoOccurringPerson = false
            ),
            // Control: 6-person crowd/parade bystander must STILL be demoted!
            SingleShotBystanderCandidate(
                personId = "p_parade",
                faceId = "f_parade",
                itemId = "i_parade",
                embedding = embCrowdStranger,
                bboxLeft = 0.25f, bboxTop = 0.15f, bboxRight = 0.3178f, bboxBottom = 0.22f,
                qualityScore = 0.55f,
                photoActiveFaceCount = 6,
                isCrowdOrStageOrVenueScene = true,
                isDegradedNoDrift = false,
                photoMaxFaceRelWidth = 0.0833f,
                roleProb = 0.92f,
                hasKnownCoOccurringPerson = false
            )
        )

        val demotedIds = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = candidates,
            referenceEmbeddings = refs,
            totalIndexedPhotos = 100
        ).map { it.personId }.toSet()

        assertFalse("Solo foreground portrait must stay", "p_van" in demotedIds)
        assertFalse("Sharp high-roleProb posed peer must stay", "p_chain" in demotedIds)
        assertFalse("4-person coaster front-row subject must stay", "p_coaster" in demotedIds)
        assertTrue("6-person crowd bystander must still be demoted", "p_parade" in demotedIds)
    }

    @Test
    fun `indoor dual-detector cat survives single-view Sloth or Hedgehog blip while zoo primates stay vetoed`() {
        // Real curled tabby cat in blanket (7fac20d7): YOLO+EffNet dual-confirmed indoor cat, tight view slightly favors Sloth
        val indoorCat = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.130f),
            wideScores = petScores(PetConcept.CAT to 0.135f),
            claimed = PetConcept.CAT,
            hasLivestockOrZooInScene = false,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true,
            wildRival = WildRivalEvidence(
                tightRivalLabel = "Sloth",
                tightRivalCos = 0.112f,
                tightClaimedCos = 0.105f,
                wideRivalLabel = "Sloth",
                wideRivalCos = 0.090f,
                wideClaimedCos = 0.125f,
                isSigLip2 = true
            )
        )
        assertFalse("Dual-detector indoor cat must not be killed by single-view Sloth blip (${indoorCat.reason})", indoorCat.reject)

        // Control 1: Zoo Monkey MUST still be rejected even with strongDualDetectorConfirmation=true!
        val zooMonkey = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.130f),
            wideScores = petScores(PetConcept.CAT to 0.120f),
            claimed = PetConcept.CAT,
            hasLivestockOrZooInScene = false,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true,
            wildRival = WildRivalEvidence(
                tightRivalLabel = "Monkey",
                tightRivalCos = 0.115f,
                tightClaimedCos = 0.105f,
                wideRivalLabel = "Monkey",
                wideRivalCos = 0.118f,
                wideClaimedCos = 0.095f,
                isSigLip2 = true
            )
        )
        assertTrue("Zoo monkey must stay rejected", zooMonkey.reject)

        // Control 2: Real hedgehog in wildlife/zoo scene (hasLivestockOrZooInScene=true) stays rejected!
        val wildHedgehog = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.130f),
            wideScores = petScores(PetConcept.CAT to 0.120f),
            claimed = PetConcept.CAT,
            hasLivestockOrZooInScene = true,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true,
            wildRival = WildRivalEvidence(
                tightRivalLabel = "Hedgehog",
                tightRivalCos = 0.112f,
                tightClaimedCos = 0.105f,
                wideRivalLabel = "Hedgehog",
                wideRivalCos = 0.090f,
                wideClaimedCos = 0.125f,
                isSigLip2 = true
            )
        )
        assertTrue("Wildlife scene hedgehog must stay rejected", wildHedgehog.reject)
    }

    @Test
    fun `resolveCorrectedPetSpecies flips DOG to CAT when both views overwhelmingly prefer CAT over DOG`() {
        // Real seq=1629/1632 metrics: dom=0.74, win=CAT:0.45, run=SMALL_PET:0.11, DOG=0.05, t=CAT, w=CAT
        val verdict = PetVerdict(
            domesticPetProb = 0.74f,
            claimedSpeciesProb = 0.05f,
            topNonPet = PetConcept.PERSON,
            topNonPetProb = 0.17f,
            reject = false,
            reason = "accept",
            resolvedDomesticConcept = PetConcept.CAT,
            resolvedDomesticProb = 0.45f,
            runnerUpDomesticConcept = PetConcept.SMALL_PET,
            runnerUpDomesticProb = 0.11f,
            winnerVsRunnerUpRawMargin = 0.025f,
            winnerVsClaimedRawMargin = 0.035f,
            tightTopDomesticConcept = PetConcept.CAT,
            wideTopDomesticConcept = PetConcept.CAT
        )
        assertEquals(
            PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                claimed = PetSpecies.DOG,
                verdict = verdict,
                detectorCorroboratesClaimed = false
            )
        )
    }

    @Test
    fun `shouldRunMultiPetLocalization skips disabled wild birds and reptiles while triggering enabled domestic pets`() {
        // Wild bird (ImageNet index 14 = indigo bunting) with BIRD disabled -> skip!
        val wildBirdAnalysis = AnimalTaxonomy.analyze(imageNetProbs(14 to 0.75f))
        assertFalse(
            "Disabled bird mass must not trigger multi-crop pet localization",
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = wildBirdAnalysis,
                rawMlLabels = listOf("Forest" to 0.90f, "Bird" to 0.85f),
                enabledSpecies = PetSpecies.DEFAULT_ENABLED
            )
        )
        // Reptile/crocodile (ImageNet index 49 = African crocodile) with REPTILE disabled -> skip!
        val reptileAnalysis = AnimalTaxonomy.analyze(imageNetProbs(49 to 0.65f))
        assertFalse(
            "Disabled reptile mass must not trigger multi-crop pet localization",
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = reptileAnalysis,
                rawMlLabels = listOf("Rock" to 0.85f, "River" to 0.80f),
                enabledSpecies = PetSpecies.DEFAULT_ENABLED
            )
        )
        // Enabled tabby cat (ImageNet index 281) -> MUST trigger!
        val catAnalysis = AnimalTaxonomy.analyze(imageNetProbs(281 to 0.45f))
        assertTrue(
            "Enabled domestic cat mass must trigger multi-crop pet localization",
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = catAnalysis,
                rawMlLabels = listOf("Room" to 0.75f),
                enabledSpecies = PetSpecies.DEFAULT_ENABLED
            )
        )
    }

    @Test
    fun `held ID card self-pair is detected while real same-scale siblings are not`() {
        val base = unitVec512(7)
        val orth = unitVec512(8)
        val idCardEmb = blendedVec512(base, orth, 0.70f)
        // Wilko (42% width, YOLO=0.93) holding Dutch ID card (5% width, YOLO=0.00)
        assertTrue(
            FaceClusteringEngine.isLikelyHeldPhotoOrIdCardSelfPair(
                widthA = 0.42f, yoloScoreA = 0.93f, personHeightA = 0.85f, embeddingA = base,
                widthB = 0.05f, yoloScoreB = 0.00f, personHeightB = 0.00f, embeddingB = idCardEmb
            )
        )
        // Real siblings standing together (comparable widths, both YOLO-backed, cos=0.52)
        val siblingEmb = blendedVec512(base, orth, 0.52f)
        assertFalse(
            FaceClusteringEngine.isLikelyHeldPhotoOrIdCardSelfPair(
                widthA = 0.24f, yoloScoreA = 0.90f, personHeightA = 0.65f, embeddingA = base,
                widthB = 0.20f, yoloScoreB = 0.88f, personHeightB = 0.60f, embeddingB = siblingEmb
            )
        )
    }

    @Test
    fun `same-era YOUNG_CHILD and STANDARD split matches cleanly and consolidates up to 10-photo youth split`() {
        val base = unitVec512(10)
        val orth = unitVec512(11)
        val sameDayMs = 1_730_000_000_000L

        // Same-era YOUNG_CHILD -> STANDARD threshold relaxes from 0.66 to 0.62
        val sameEraReq = FaceClusteringEngine.requiredMatchThresholdForPrototypeOrNull(
            faceAgeBand = FaceAgeBand.YOUNG_CHILD,
            faceQuality = 0.75f,
            photoEpochMs = sameDayMs,
            targetAgeBand = FaceAgeBand.STANDARD,
            targetSampleCount = 4,
            targetMinEpochMs = sameDayMs - 86_400_000L,
            targetMaxEpochMs = sameDayMs,
            embeddingDim = 512
        )
        assertEquals(0.62f, sameEraReq ?: -1f, 0.001f)

        // 8-photo YOUNG_CHILD split matching STANDARD cluster at 0.84 same-day is proposed to LVFace cross-band pass
        val stdCluster = ClusterCandidate(
            personId = "p_std",
            centroid = base,
            sampleCount = 12,
            ageBand = FaceAgeBand.STANDARD,
            minPhotoEpochMs = sameDayMs,
            maxPhotoEpochMs = sameDayMs
        )
        val childSplit = ClusterCandidate(
            personId = "p_child8",
            centroid = blendedVec512(base, orth, 0.84f),
            sampleCount = 8,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = sameDayMs,
            maxPhotoEpochMs = sameDayMs
        )
        val crossBand = FaceClusteringEngine.findLvFaceCrossBandFlickerCandidates(listOf(stdCluster, childSplit))
        assertEquals(1, crossBand.size)
        assertEquals("p_std", crossBand[0].targetPersonId)
        assertEquals("p_child8", crossBand[0].sourcePersonId)
        assertTrue(FaceClusteringEngine.areLikelySameIdentitySplitFragments(stdCluster, childSplit))
    }

    @Test
    fun `high-norm backlit portrait with edge 11_9 is preserved in background memory`() {
        // Real 20210510_205040.jpg sunset portrait metrics: relW=0.0281, sharp=6.1, edge=11.98, norm=23.02, minPx=54px
        assertTrue(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.5216f, 0.4160f, 0.5497f, 0.4684f),
                sharpnessScore = 6.1f,
                edgeAcuityScore = 11.9f,
                verifiedFaceMinSidePx = 54.0f,
                rawFeatureNorm = 23.02f,
                meanLuma = 97f
            )
        )
    }

    @Test
    fun `established multi-photo distinct human clusters do not trigger weak 0_359 merge prompts`() {
        val base = unitVec512(20)
        val orth = unitVec512(21)
        val pA = ClusterCandidate(
            personId = "p_a",
            centroid = base,
            sampleCount = 19,
            ageBand = FaceAgeBand.STANDARD,
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        val pB = ClusterCandidate(
            personId = "p_b",
            centroid = blendedVec512(base, orth, 0.36f),
            sampleCount = 5,
            ageBand = FaceAgeBand.STANDARD,
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(pA, pB))
        assertTrue("Weak 0.36 centroid similarity between established 19-photo and 5-photo clusters must not prompt", suggestions.isEmpty())

        val pBStrong = pB.copy(personId = "p_b_strong", centroid = blendedVec512(base, orth, 0.42f))
        val strongSuggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(pA, pBStrong))
        assertEquals("Genuine 0.42 similarity between established clusters must still suggest merge", 1, strongSuggestions.size)
    }

    @Test
    fun `Qwen secondLook never vetoes high-SRS2 foreground co-subject on Efteling rollercoaster or small-group photos`() {
        // Real 20230501_174140.jpg (Efteling Baron 1898 rollercoaster): idx=0 (0.0558) and idx=1 (0.0552)
        // sit side by side in the front row; Qwen got confused by the ride-screen frame (pSubject=0.0879)
        // even though SRS2 was 85.4% sure idx=1 was a primary subject!
        val ridePartner = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, faceId = "local_4046_f0",
            left = 0.354f, top = 0.479f, right = 0.410f, bottom = 0.536f,
            gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S.name,
            beforePrimary = true, relW = 0.0558f, aiDepth = 0.72f, aiSaliency = 0.88f,
            matchedPersonHeight = 0.34f, sharpness = 22f, absEulerY = 14.4f,
            setTransformerProb = 0.896f
        )
        val rideCoSubject = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 1, somNumber = 2, faceId = "local_4046_f1",
            left = 0.553f, top = 0.517f, right = 0.608f, bottom = 0.568f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = true, relW = 0.0552f, aiDepth = 0.70f, aiSaliency = 0.86f,
            matchedPersonHeight = 0.32f, sharpness = 24.2f, absEulerY = 2.5f,
            secondLook = true, setTransformerProb = 0.8537f
        )
        val transientOutingPrior = QwenRoleReasonerCore.FaceGalleryPrior(
            knownPhotoCount = 1, isOutingTransientStranger = true, outingTotalMoments = 6
        )
        assertEquals(
            "Efteling Baron 1898 front-row co-subject must NOT be vetoed by Qwen secondLook",
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = rideCoSubject,
                allFaces = listOf(ridePartner, rideCoSubject),
                scenePersonCount = 3,
                probability = 0.0879f,
                galleryPrior = transientOutingPrior,
                isCrowdOrPosterScene = false,
                isAlreadyPlattCalibrated = true
            )
        )

        // Real IMG_20170419_112745.jpg: two boys posing in wooden stocks; idx=0 is the largest face!
        val stocksCenterBoy = rideCoSubject.copy(
            faceIndex = 0, somNumber = 1, left = 0.498f, right = 0.535f,
            relW = 0.0366f, setTransformerProb = 0.9356f
        )
        val stocksLeftBoy = ridePartner.copy(
            faceIndex = 1, somNumber = 2, left = 0.345f, right = 0.377f,
            relW = 0.0319f, setTransformerProb = 0.9748f
        )
        assertEquals(
            "Center boy posing in wooden stocks must NOT be vetoed by Qwen secondLook",
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = stocksCenterBoy,
                allFaces = listOf(stocksCenterBoy, stocksLeftBoy),
                scenePersonCount = 3,
                probability = 0.1892f,
                galleryPrior = transientOutingPrior,
                isCrowdOrPosterScene = false,
                isAlreadyPlattCalibrated = true
            )
        )

        // Negative control 1: distant smaller photobomber behind a foreground subject MUST still be vetoed!
        val mainSubject = ridePartner.copy(relW = 0.18f, setTransformerProb = 0.95f)
        val distantPhotobomber = rideCoSubject.copy(relW = 0.040f, setTransformerProb = 0.58f)
        assertEquals(
            "Small distant photobomber behind foreground subject must still be vetoed",
            QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER,
            QwenRoleReasonerCore.residualRoleDecision(
                face = distantPhotobomber,
                allFaces = listOf(mainSubject, distantPhotobomber),
                scenePersonCount = 2,
                probability = 0.04f,
                isCrowdOrPosterScene = false,
                isAlreadyPlattCalibrated = true
            )
        )

        // Negative control 2: crowd/poster bystander MUST still be vetoed even if comparable width!
        val crowdBystander = rideCoSubject.copy(setTransformerProb = 0.65f)
        assertEquals(
            "Crowd/poster bystander must still be vetoed",
            QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER,
            QwenRoleReasonerCore.residualRoleDecision(
                face = crowdBystander,
                allFaces = listOf(ridePartner, crowdBystander),
                scenePersonCount = 8,
                probability = 0.04f,
                isCrowdOrPosterScene = true,
                isAlreadyPlattCalibrated = true
            )
        )
    }
}
