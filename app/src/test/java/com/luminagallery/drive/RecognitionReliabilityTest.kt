package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.ui.screens.viewer.buildOverlayFaceItems
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RecognitionReliabilityTest {
    @Test
    fun backgroundMatchUsesYouthFloorsAndKeepsClearKnownPeople() {
        val child = ClusterCandidate(
            personId = "child",
            centroid = embedding(1f),
            sampleCount = 4,
            isNamed = true,
            ageBand = FaceAgeBand.YOUNG_CHILD
        )
        val ambiguous = PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = embedding(0.59f),
            qualityScore = 0.9f,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            isBackgroundPasserby = true
        )
        val clear = ambiguous.copy(embedding = embedding(0.79f))
        assertTrue(FaceClusteringEngine.assignPhotoFacesToClusters(listOf(ambiguous), listOf(child)).isEmpty())
        assertEquals("child", FaceClusteringEngine.assignPhotoFacesToClusters(listOf(clear), listOf(child))[0]?.personId)
    }

    @Test
    fun aVerifiedFullResolutionBackgroundFaceCanBeReadableEvenInAWidePhoto() {
        val box = PersonMemoryEngine.FaceBox(0.3f, 0.3f, 0.324f, 0.325f)
        assertTrue(SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(box, 18f, 33f, 40f))
        assertFalse(SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(box, 18f, 33f, 24f))
        assertFalse(SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(box, 9f, 15f, 40f))
    }

    @Test
    fun earlierPhotosRankVisualEvidenceAboveSharedFamilyAndRespectCoOccurrence() {
        val earlier = 1_000_000_000_000L
        val later = 1_300_000_000_000L
        val sharedAdults = mapOf("parent1" to 12, "parent2" to 8, "grandparent" to 3)
        val target = ClusterCandidate(
            personId = "target", centroid = embedding(1f), sampleCount = 4,
            isNamed = true, minPhotoEpochMs = later, maxPhotoEpochMs = later,
            companionAdultCounts = sharedAdults, cannotLinkPersonIds = setOf("sibling-in-photo")
        )
        val samePersonEarlier = target.copy(
            personId = "earlier", centroid = embedding(0.54f), isNamed = false,
            ageBand = FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = earlier, maxPhotoEpochMs = earlier,
            companionAdultCounts = emptyMap()
        )
        val sibling = samePersonEarlier.copy(
            personId = "sibling", centroid = embedding(0.30f),
            ageBand = FaceAgeBand.INFANT_OR_TODDLER, companionAdultCounts = sharedAdults
        )
        val coOccurring = sibling.copy(personId = "sibling-in-photo", centroid = embedding(0.86f))
        val afterTarget = samePersonEarlier.copy(personId = "younger-era-later", centroid = embedding(0.64f),
            minPhotoEpochMs = later + (later - earlier), maxPhotoEpochMs = later + (later - earlier))
        val result = FaceClusteringEngine.rankLinkableEarlierCandidates(target, listOf(sibling, coOccurring, afterTarget, samePersonEarlier))
        assertEquals("earlier", result.first().personId)
        assertEquals(listOf("earlier"), result.filter { it.isRecommended }.map { it.personId })
        assertFalse(result.any { it.personId == coOccurring.personId })
    }

    @Test
    fun aDogLikeLangurCropNeedsIndependentEvidenceOfADog() {
        val scene = animal(368 to 0.30f, 373 to 0.26f, 200 to 0.062f)
        val dogLikeCrop = animal(200 to 0.531f, 373 to 0.012f)
        val dog = PetRecognitionEngine.PetSpecies.DOG
        val cocoDog = SemanticSegmentationEngine.COCO_CLASS_DOG
        assertFalse(PetRecognitionEngine.passesPrimateScenePetCheck(dog, scene, dogLikeCrop, cocoDog, 0.391f, null))
        assertTrue(PetRecognitionEngine.passesPrimateScenePetCheck(dog, scene, dogLikeCrop, cocoDog, 0.85f, null))
        assertTrue(PetRecognitionEngine.passesPrimateScenePetCheck(dog, null, dogLikeCrop, cocoDog, 0.391f, null))
        val catCrop = animal(283 to 0.727f)
        val cat = PetRecognitionEngine.PetSpecies.CAT
        assertTrue(PetRecognitionEngine.passesPrimateScenePetCheck(
            cat, scene, catCrop, SemanticSegmentationEngine.COCO_CLASS_CAT, 0.75f, null
        ))
    }

    @Test
    fun aStrongButConflictingPetRivalBlocksTheWeakerAssignment() {
        fun dogVector(visualSimilarity: Float, markingAxis: Int, visualAxis: Int): FloatArray =
            FloatArray(PetRecognitionEngine.PET_DEEP_EMBEDDING_DIM).apply {
                this[markingAxis] = 0.20f
                this[224] = kotlin.math.sqrt(0.96f) * visualSimilarity
                this[visualAxis] = kotlin.math.sqrt(0.96f * (1f - visualSimilarity * visualSimilarity))
            }
        val dog = PetRecognitionEngine.PetSpecies.DOG
        val probe = dogVector(1f, 118, 225)
        val plausible = ClusterCandidate("lookalike", dogVector(0.80f, 118, 226), 4, true, entityKind = dog.entityKind)
        val conflicting = ClusterCandidate("markings-conflict", dogVector(0.88f, 119, 225), 4, true, entityKind = dog.entityKind)
        assertEquals("lookalike", PetRecognitionEngine.findBestMatchingPetCluster(dog, probe, listOf(plausible))?.personId)
        assertEquals(null, PetRecognitionEngine.findBestMatchingPetCluster(dog, probe, listOf(plausible, conflicting)))
    }

    @Test
    fun deferringCalibrationPreservesEligibilityAndAmbiguity() {
        val profiles = listOf(
            ClusterCandidate("known", embedding(1f), 5, true),
            ClusterCandidate("rival", embedding(0.42f), 6, true),
            ClusterCandidate("unrelated", FloatArray(512).apply { this[5] = 1f }, 4, true)
        )
        val eager = FaceClusteringEngine.computeClusterCalibrations(profiles)
        for (probe in listOf(embedding(0.90f), embedding(0.60f), embedding(0.46f), embedding(0.20f))) {
            val calibrated = hashSetOf<String>()
            val eagerMatch = FaceClusteringEngine.findBestMatchingCluster(probe, profiles, calibrations = { eager[it.personId] })
            val onDemand = FaceClusteringEngine.onDemandClusterCalibrations(profiles)
            val deferredMatch = FaceClusteringEngine.findBestMatchingCluster(probe, profiles, calibrations = {
                calibrated.add(it.personId)
                onDemand(it)
            })
            assertEquals(eagerMatch, deferredMatch)
            assertFalse("Unrelated identities should never need calibration", "unrelated" in calibrated)
        }
    }

    @Test
    fun detectDomesticPetRejectsDiffuseDogSmearMonkeyAndFixesBengalAndSphynx() {
        // 1. Langur monkey diffuse dog-smear pattern (sum=0.531 across 10+ breeds, maxPeak=0.051 < 0.075, sc=0.391)
        val monkeySmearProbs = FloatArray(1000).apply {
            for (idx in 151..164) this[idx] = 0.038f
        }
        val monkeyDet = PetRecognitionEngine.detectDomesticPet(
            probs = monkeySmearProbs,
            analysis = AnimalTaxonomy.analyze(monkeySmearProbs),
            mlKitLabels = listOf("Dog" to 0.52f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
            semanticScore = 0.391f,
            deferWildToJury = false
        )
        assertEquals(null, monkeyDet)

        // 2. Bengal cat spotted coat vs big-cat leakage (catSum=0.125, lynx=0.045, nonLynx=0.059, sc=0.879)
        val bengalProbs = FloatArray(1000).apply {
            this[282] = 0.125f
            this[287] = 0.045f
            this[289] = 0.059f
        }
        val bengalDet = PetRecognitionEngine.detectDomesticPet(
            probs = bengalProbs,
            analysis = AnimalTaxonomy.analyze(bengalProbs),
            mlKitLabels = emptyList(),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.879f,
            deferWildToJury = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, bengalDet?.species)

        // 3. Hairless Sphynx cat confused with Mexican Hairless dog (probs[268]=0.297, YOLO CAT)
        val sphynxProbs = FloatArray(1000).apply {
            this[268] = 0.297f
            this[252] = 0.15f
            this[285] = 0.016f
        }
        val sphynxDet = PetRecognitionEngine.detectDomesticPet(
            probs = sphynxProbs,
            analysis = AnimalTaxonomy.analyze(sphynxProbs),
            mlKitLabels = emptyList(),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.340f,
            deferWildToJury = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, sphynxDet?.species)

        // 4. Primate scene check catches wild monkey regardless of domestic species (including RABBIT)
        val primateAnalysis = animal(370 to 0.20f)
        assertFalse(
            PetRecognitionEngine.passesPrimateScenePetCheck(
                species = PetRecognitionEngine.PetSpecies.RABBIT,
                scene = primateAnalysis,
                crop = primateAnalysis,
                semanticCocoClassId = null,
                semanticScore = 0f,
                verdict = null
            )
        )
    }

    @Test
    fun juryTightFastPathAndWideWildContextVetoWorkTogether() {
        val n = SubjectVerificationJury.PetConcept.entries.size
        val cleanDogScores = FloatArray(n) { -0.20f }.apply {
            this[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.90f
        }
        assertTrue(
            SubjectVerificationJury.isTightPetUnmistakablyDomestic(
                tightScores = cleanDogScores,
                claimed = SubjectVerificationJury.PetConcept.DOG
            )
        )

        val monkeyMaskScores = FloatArray(n) { 0f }.apply {
            this[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.18f
        }
        val wideMonkeyScores = FloatArray(n) { 0f }.apply {
            this[SubjectVerificationJury.PetConcept.PERSON.ordinal] = 0.85f
            this[SubjectVerificationJury.PetConcept.MONKEY.ordinal] = 0.90f
        }
        val verdict = SubjectVerificationJury.judgePet(
            tightScores = monkeyMaskScores,
            wideScores = wideMonkeyScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 10f
        )
        assertTrue(verdict.reject)
    }

    @Test
    fun batchRetroactivePullMatchesSingleAnchorAndRespectsCalibrationAndSafetyVeto() {
        fun orth(axis: Int): FloatArray = FloatArray(512).apply { this[axis] = 1f }
        val anchorEmb = orth(0)
        val rivalEmb = FloatArray(512).apply {
            this[0] = 0.44f
            this[1] = kotlin.math.sqrt(1f - 0.44f * 0.44f)
        }
        val anchor = ClusterCandidate("anchor", anchorEmb, 6, isNamed = true, ageBand = FaceAgeBand.STANDARD)
        val rival = ClusterCandidate("rival", rivalEmb, 6, isNamed = true, ageBand = FaceAgeBand.STANDARD)
        val singletonSrc = ClusterCandidate("src1", anchorEmb, 1, isNamed = false, ageBand = FaceAgeBand.STANDARD)
        val goodFaceEmb = FloatArray(512).apply {
            this[0] = 0.88f
            this[2] = kotlin.math.sqrt(1f - 0.88f * 0.88f)
        }
        val goodFace = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "f_good",
            itemId = "photo_good",
            sourcePersonId = "src1",
            embedding = goodFaceEmb,
            qualityScore = 0.85f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 1_000_000_000L
        )
        val single = FaceClusteringEngine.findRetroactiveFacesForAnchor(
            anchor = anchor,
            allClusters = listOf(anchor, rival, singletonSrc),
            candidateFaces = listOf(goodFace)
        )
        val batch = FaceClusteringEngine.findRetroactiveFacesForAnchorsBatch(
            anchors = listOf(anchor, rival),
            allClusters = listOf(anchor, rival, singletonSrc),
            candidateFaces = listOf(goodFace)
        )
        assertEquals(single.map { it.faceId }, batch["anchor"].orEmpty().map { it.faceId })
        assertTrue(batch["rival"].isNullOrEmpty())

        // Focus-scoped consolidation matches unfiltered pairs touching focusPersonId
        val focused = FaceClusteringEngine.findAutoConsolidationPairs(
            clusters = listOf(anchor, rival, singletonSrc),
            focusPersonId = "anchor"
        )
        assertEquals(listOf("src1"), focused.map { it.sourcePersonId })
    }

    @Test
    fun scrfdContinuousPitchAndViewerHiddenFilterWorkAccurately() {
        val pitchUp = ScrfdFaceDecoder.estimatePitchFromFivePoints(
            eyeA = FaceClusteringEngine.Point2D(38f, 40f),
            eyeB = FaceClusteringEngine.Point2D(74f, 40f),
            nose = FaceClusteringEngine.Point2D(56f, 56f),
            mouthMid = FaceClusteringEngine.Point2D(56f, 76f)
        )
        val pitchDown = ScrfdFaceDecoder.estimatePitchFromFivePoints(
            eyeA = FaceClusteringEngine.Point2D(38f, 40f),
            eyeB = FaceClusteringEngine.Point2D(74f, 40f),
            nose = FaceClusteringEngine.Point2D(56f, 72f),
            mouthMid = FaceClusteringEngine.Point2D(56f, 76f)
        )
        assertTrue(pitchUp > pitchDown)

        val visiblePerson = PersonClusterEntity("vis", "Alex", false, false, null, null, null, ByteArray(0), 2, 1L)
        val hiddenPerson = PersonClusterEntity("hid", "Hidden", true, false, null, null, null, ByteArray(0), 2, 1L)
        val f1 = DetectedFaceEntity("f1", "p1", "vis", ByteArray(0), 0.1f, 0.1f, 0.3f, 0.3f, 0.9f, null, false, 1L)
        val f2 = DetectedFaceEntity("f2", "p1", "hid", ByteArray(0), 0.4f, 0.1f, 0.6f, 0.3f, 0.9f, null, false, 1L)
        val overlay = buildOverlayFaceItems(listOf(f1, f2), mapOf("vis" to visiblePerson, "hid" to hiddenPerson))
        assertEquals(listOf("f1"), overlay.map { it.faceId })

        val vA = FloatArray(512) { i -> kotlin.math.sin(i * 0.1f) }
        val vB = FloatArray(512) { i -> kotlin.math.cos(i * 0.1f) }
        assertEquals(
            FaceClusteringEngine.cosineSimilarity(vA, vB),
            FaceClusteringEngine.fastCosineSimilarity(
                vA, FaceClusteringEngine.computeInvNorm(vA),
                vB, FaceClusteringEngine.computeInvNorm(vB)
            ),
            1e-4f
        )
    }

    @Test
    fun backRowSunglassesLadyDeferredCleanlyWhileMonkeysRemainRejected() {
        val cleanGroupScene = animal(819 to 0.078f)
        val primateHallucinatedCrop = animal(371 to 0.55f, 151 to 0.18f) // primate=0.55, ani=0.73

        // Full hotel.jpg parameters: YOLO11s-seg person=0.293, SCRFD-2.5G=0.821 / SCRFD-10G=0.860
        assertTrue(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = true,
                confirmedHumanGroupScene = true,
                humanFaceCount = 16,
                preGateScenePersonCount = 14,
                wholePhotoAnimal = cleanGroupScene,
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.821f,
                yoloPersonScore = 0.293f,
                corroborated = false,
                meshConfirmed = false
            )
        )

        // Even in slim mode (without SigLIP 2 flagship pack), zero-animal group + strong SCRFD + YOLO 0.293 protects the human
        assertFalse(
            AnimalTaxonomy.isNonHumanFace(
                crop = primateHallucinatedCrop,
                wholePhoto = cleanGroupScene,
                mlKitHumanConfidence = 0f,
                hasMlKitCropLabels = true,
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.85f,
                yoloPersonScore = 0.293f,
                deferAmbiguousToJury = false
            )
        )

        // Real monkey / zoo scenes stay strictly rejected both pre-Jury and in group deferral
        val monkeyScene = animal(370 to 0.45f)
        assertFalse(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = true,
                confirmedHumanGroupScene = true,
                humanFaceCount = 5,
                preGateScenePersonCount = 4,
                wholePhotoAnimal = monkeyScene,
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.85f,
                yoloPersonScore = 0.40f,
                corroborated = true,
                meshConfirmed = true
            )
        )
        assertTrue(
            AnimalTaxonomy.isNonHumanFace(
                crop = primateHallucinatedCrop,
                wholePhoto = monkeyScene,
                mlKitHumanConfidence = 0f,
                hasMlKitCropLabels = false,
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.85f,
                yoloPersonScore = 0.05f,
                deferAmbiguousToJury = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = true,
                confirmedHumanGroupScene = true,
                humanFaceCount = 8,
                preGateScenePersonCount = 6,
                wholePhotoAnimal = cleanGroupScene,
                overlapsSceneAnimal = true,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.86f,
                yoloPersonScore = 0.40f,
                corroborated = true,
                meshConfirmed = true
            )
        )
    }

    private fun embedding(similarity: Float) = FloatArray(512).apply {
        this[0] = similarity
        this[1] = kotlin.math.sqrt(1f - similarity * similarity)
    }

    private fun animal(vararg scores: Pair<Int, Float>): AnimalTaxonomy.Analysis =
        AnimalTaxonomy.analyze(FloatArray(1000).apply { scores.forEach { (index, score) -> this[index] = score } })
}
