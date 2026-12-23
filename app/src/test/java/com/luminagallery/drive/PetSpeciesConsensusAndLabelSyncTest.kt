package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PetSpeciesConsensusAndLabelSyncTest {

    private fun imageNetProbs(vararg entries: Pair<Int, Float>): FloatArray {
        val probs = FloatArray(1000)
        for ((idx, v) in entries) {
            probs[idx] = v
        }
        return probs
    }

    private fun verdict(
        catProb: Float,
        dogProb: Float,
        reason: String = "accept"
    ): SubjectVerificationJury.PetVerdict = SubjectVerificationJury.PetVerdict(
        domesticPetProb = (catProb + dogProb).coerceAtLeast(0.01f),
        claimedSpeciesProb = dogProb,
        topNonPet = SubjectVerificationJury.PetConcept.NO_ANIMAL,
        topNonPetProb = 0.02f,
        reject = false,
        reason = reason,
        resolvedDomesticConcept = if (dogProb >= catProb) SubjectVerificationJury.PetConcept.DOG else SubjectVerificationJury.PetConcept.CAT,
        resolvedDomesticProb = maxOf(catProb, dogProb),
        runnerUpDomesticConcept = if (dogProb >= catProb) SubjectVerificationJury.PetConcept.CAT else SubjectVerificationJury.PetConcept.DOG,
        runnerUpDomesticProb = minOf(catProb, dogProb),
        domesticConceptProbs = mapOf(
            SubjectVerificationJury.PetConcept.CAT to catProb,
            SubjectVerificationJury.PetConcept.DOG to dogProb
        )
    )

    @Test
    fun singlePetConsensus_correctsZoomedLoafCatMislabeledAsDogWhenWholePhotoIsCat() {
        val wholeCat = AnimalTaxonomy.analyze(imageNetProbs(281 to 0.56f, 207 to 0.12f))
        val noisyCropDog = AnimalTaxonomy.analyze(imageNetProbs(207 to 0.44f, 281 to 0.22f))

        // 1. Split Jury verdict on blurry cat loaf (0.48 dog vs 0.42 cat)
        assertEquals(
            PetSpecies.CAT,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = noisyCropDog,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = verdict(catProb = 0.42f, dogProb = 0.48f),
                singlePetInPhoto = true,
                petAreaFraction = 0.28f
            )
        )

        // 2. accept-dual-clutter verdict that skipped species override
        assertEquals(
            PetSpecies.CAT,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = noisyCropDog,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = verdict(catProb = 0.38f, dogProb = 0.46f, reason = "accept-dual-clutter"),
                singlePetInPhoto = true,
                petAreaFraction = 0.24f
            )
        )

        // 3. Compact mode without SigLIP Jury (juryVerdict == null)
        assertEquals(
            PetSpecies.CAT,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = noisyCropDog,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = null,
                singlePetInPhoto = true,
                petAreaFraction = 0.24f
            )
        )
    }

    @Test
    fun singlePetConsensus_keepsRealDogsMultiPetPhotosAndBackgroundPetsProtected() {
        val wholeCat = AnimalTaxonomy.analyze(imageNetProbs(281 to 0.58f, 207 to 0.10f))
        val mixedCrop = AnimalTaxonomy.analyze(imageNetProbs(207 to 0.44f, 281 to 0.22f))
        val strongDogCrop = AnimalTaxonomy.analyze(imageNetProbs(207 to 0.78f, 281 to 0.05f))

        // Strong SigLIP Dog confirmation (>= 0.65 and >= 4x cat) stays DOG
        assertEquals(
            PetSpecies.DOG,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = mixedCrop,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = verdict(catProb = 0.12f, dogProb = 0.74f),
                singlePetInPhoto = true,
                petAreaFraction = 0.30f
            )
        )

        // Strong EfficientNet Dog crop without Jury (>= 0.72 dog and < 0.15 cat) stays DOG
        assertEquals(
            PetSpecies.DOG,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = strongDogCrop,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = null,
                singlePetInPhoto = true,
                petAreaFraction = 0.30f
            )
        )

        // Multi-pet photo (e.g. cat + dog together) must NOT flip the dog to cat
        assertEquals(
            PetSpecies.DOG,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = mixedCrop,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = verdict(catProb = 0.42f, dogProb = 0.48f),
                singlePetInPhoto = false,
                petAreaFraction = 0.28f
            )
        )

        // Tiny distant background pet (< 8% area) must NOT flip based on foreground cat whole-photo context
        assertEquals(
            PetSpecies.DOG,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = mixedCrop,
                wholePhotoAnalysis = wholeCat,
                juryVerdict = verdict(catProb = 0.42f, dogProb = 0.48f),
                singlePetInPhoto = true,
                petAreaFraction = 0.05f
            )
        )
    }

    @Test
    fun reconcilePhotoPetLabels_dropsStaleDogTagsAndUpdatesSearchTokens() {
        // Case 1: Reported user scenario — "Cat, Pet, Dog" after merging Dog into Cat
        val reconciled1 = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Cat", "Pet", "Dog"),
            activeSpecies = setOf(PetSpecies.CAT),
            removedSpecies = setOf(PetSpecies.DOG)
        )
        assertEquals(listOf("Cat", "Pet"), reconciled1)
        val tokens1 = SmartObjectVocabulary.buildSearchTokens(reconciled1)
        assertFalse(tokens1.contains("dog"))
        assertFalse(tokens1.contains("hond"))
        assertTrue(tokens1.contains("cat"))
        assertTrue(tokens1.contains("kat"))

        // Case 2: Whole photo originally had only ["Dog", "Pet"] -> replaced cleanly by ["Cat", "Pet"]
        val reconciled2 = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Dog", "Pet"),
            activeSpecies = setOf(PetSpecies.CAT),
            removedSpecies = setOf(PetSpecies.DOG)
        )
        assertEquals(listOf("Cat", "Pet"), reconciled2)

        // Case 3: Scene tag preserved alongside corrected species
        val reconciled3 = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Indoor", "Dog", "Pet"),
            activeSpecies = setOf(PetSpecies.CAT),
            removedSpecies = setOf(PetSpecies.DOG)
        )
        assertEquals(listOf("Indoor", "Cat", "Pet"), reconciled3)

        // Case 4: Multi-pet photo with both a Cat and a Dog keeps both tags
        val reconciled4 = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Cat", "Pet", "Dog"),
            activeSpecies = setOf(PetSpecies.CAT, PetSpecies.DOG),
            removedSpecies = setOf(PetSpecies.DOG)
        )
        assertEquals(listOf("Cat", "Pet", "Dog"), reconciled4)

        // Case 5: Bird-to-Cat correction drops Parrot/Bird/Pet Bird
        val reconciled5 = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Parrot", "Bird", "Pet Bird", "Pet"),
            activeSpecies = setOf(PetSpecies.CAT),
            removedSpecies = setOf(PetSpecies.BIRD)
        )
        assertEquals(listOf("Cat", "Pet"), reconciled5)

        // Case 6: Purging a false pig (was Dog) or random wild bird (was Pet Bird) removes stale Pet/Dog/Pet Bird tags
        val reconciledPurgedPig = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Outdoor", "Dog", "Pet"),
            activeSpecies = emptySet(),
            removedSpecies = setOf(PetSpecies.DOG)
        )
        assertEquals(listOf("Outdoor"), reconciledPurgedPig)

        val reconciledPurgedWildBird = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Outdoor", "Pet Bird", "Bird", "Pet"),
            activeSpecies = emptySet(),
            removedSpecies = setOf(PetSpecies.BIRD)
        )
        assertEquals(listOf("Outdoor", "Bird"), reconciledPurgedWildBird)
    }

    @Test
    fun speciesHardening_rejectsBigPigsAndWildBirdsAndStopsCatsBeingMislabeledAsDogs() {
        fun petScores(vararg pairs: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray =
            FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.02f }.apply {
                for ((c, s) in pairs) this[c.ordinal] = s
            }

        // 1. Big pig: ImageNet hog (341) / wild boar (342) vetoes YOLO DOG misclassification
        val pigProbs = imageNetProbs(341 to 0.06f, 245 to 0.42f) // hog + French bulldog look-alike
        val pigAnalysis = AnimalTaxonomy.analyze(pigProbs)
        assertTrue(pigAnalysis.pigMass >= 0.05f)
        assertEquals(null, PetRecognitionEngine.detectDomesticPet(
            probs = pigProbs,
            analysis = pigAnalysis,
            mlKitLabels = listOf("Animal" to 0.85f),
            isLocalizedCrop = true,
            semanticCocoClassId = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.COCO_CLASS_DOG,
            semanticScore = 0.78f,
            deferWildToJury = true
        ))

        // 1B. Big pig reaching SigLIP 2 Jury with PIG_BOAR must be rejected decisively
        val pigTight = petScores(
            SubjectVerificationJury.PetConcept.PIG_BOAR to 0.135f,
            SubjectVerificationJury.PetConcept.DOG to 0.092f
        )
        val pigWide = petScores(
            SubjectVerificationJury.PetConcept.PIG_BOAR to 0.128f,
            SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.095f,
            SubjectVerificationJury.PetConcept.DOG to 0.085f
        )
        val pigVerdict = SubjectVerificationJury.judgePet(
            tightScores = pigTight,
            wideScores = pigWide,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertTrue("Big pig must be rejected by PIG_BOAR jury concept: $pigVerdict", pigVerdict.reject)
        assertTrue("Expected PIG_BOAR reason, got ${pigVerdict.reason}", pigVerdict.reason.contains("PIG_BOAR"))

        // 2. Random outdoor wild bird (robin/sparrow/pigeon/seagull): blocked pre-Jury AND by WILD_BIRD Jury!
        val wildRobinProbs = imageNetProbs(15 to 0.65f, 12 to 0.10f) // robin + house finch, zero parrot
        assertEquals(null, PetRecognitionEngine.detectDomesticPet(
            probs = wildRobinProbs,
            analysis = AnimalTaxonomy.analyze(wildRobinProbs),
            mlKitLabels = listOf("Bird" to 0.92f),
            isLocalizedCrop = true,
            semanticCocoClassId = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.COCO_CLASS_BIRD,
            semanticScore = 0.80f,
            deferWildToJury = true
        ))
        val wildBirdTight = petScores(
            SubjectVerificationJury.PetConcept.PET_BIRD to 0.098f,
            SubjectVerificationJury.PetConcept.WILD_BIRD to 0.095f
        )
        val wildBirdWide = petScores(
            SubjectVerificationJury.PetConcept.WILD_BIRD to 0.122f,
            SubjectVerificationJury.PetConcept.PET_BIRD to 0.088f
        )
        val wildBirdVerdict = SubjectVerificationJury.judgePet(
            tightScores = wildBirdTight,
            wideScores = wildBirdWide,
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f
        )
        assertTrue("Random wild bird must be rejected by WILD_BIRD guard: $wildBirdVerdict", wildBirdVerdict.reject)
        assertFalse(
            "PET_BIRD must never skip wide context check via tight fast path",
            SubjectVerificationJury.isTightPetUnmistakablyDomestic(
                tightScores = petScores(SubjectVerificationJury.PetConcept.PET_BIRD to 0.18f),
                claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
                temperature = 112.8f
            )
        )

        // 2B. Real pet parrot still passes cleanly
        val realParrotProbs = imageNetProbs(88 to 0.52f, 90 to 0.20f) // macaw + lorikeet
        assertEquals(
            PetSpecies.BIRD,
            PetRecognitionEngine.detectDomesticPet(
                probs = realParrotProbs,
                analysis = AnimalTaxonomy.analyze(realParrotProbs),
                mlKitLabels = listOf("Bird" to 0.90f),
                isLocalizedCrop = true,
                semanticCocoClassId = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.COCO_CLASS_BIRD,
                semanticScore = 0.72f,
                deferWildToJury = true
            )?.species
        )
        val realParrotVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(SubjectVerificationJury.PetConcept.PET_BIRD to 0.145f, SubjectVerificationJury.PetConcept.WILD_BIRD to 0.045f),
            wideScores = petScores(SubjectVerificationJury.PetConcept.PET_BIRD to 0.130f, SubjectVerificationJury.PetConcept.WILD_BIRD to 0.040f),
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f
        )
        assertFalse("Real pet parrot must be accepted: $realParrotVerdict", realParrotVerdict.reject)

        // 3. Cat with diffuse ImageNet 118-dog-class tail mass & YOLO COCO_CLASS_CAT=0.72 stays CAT (never DOG!)
        val blackCatProbs = imageNetProbs(
            281 to 0.08f, // tabby cat
            223 to 0.11f, // schipperke (dog)
            259 to 0.10f, // pomeranian (dog)
            151 to 0.07f  // chihuahua (dog) -> total dog=0.28 > 1.4*cat
        )
        assertEquals(
            PetSpecies.CAT,
            PetRecognitionEngine.detectDomesticPet(
                probs = blackCatProbs,
                analysis = AnimalTaxonomy.analyze(blackCatProbs),
                mlKitLabels = listOf("Pet" to 0.85f),
                isLocalizedCrop = true,
                semanticCocoClassId = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.72f,
                deferWildToJury = true
            )?.species
        )

        // 3B. Cat misclaimed as DOG where both tight & wide SigLIP 2 views clearly prefer CAT (+0.009) flips to CAT
        val catAsDogVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(SubjectVerificationJury.PetConcept.CAT to 0.129f, SubjectVerificationJury.PetConcept.DOG to 0.120f),
            wideScores = petScores(SubjectVerificationJury.PetConcept.CAT to 0.126f, SubjectVerificationJury.PetConcept.DOG to 0.117f),
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertEquals(
            PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                claimed = PetSpecies.DOG,
                verdict = catAsDogVerdict,
                detectorCorroboratesClaimed = true
            )
        )

        // 4. Combined non-pet animal mass veto: farm/wild animal splitting probability across
        //    FARM_ANIMAL + PIG_BOAR + WILD_ZOO_ANIMAL (each < 0.30 individually!) must still be rejected!
        val splitFarmScores = petScores(
            SubjectVerificationJury.PetConcept.DOG to 0.114f,
            SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.112f,
            SubjectVerificationJury.PetConcept.PIG_BOAR to 0.110f,
            SubjectVerificationJury.PetConcept.WILD_ZOO_ANIMAL to 0.106f
        )
        val splitFarmVerdict = SubjectVerificationJury.judgePet(
            tightScores = splitFarmScores,
            wideScores = splitFarmScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertTrue("Split non-pet farm/wild mass must reject animal: $splitFarmVerdict", splitFarmVerdict.reject)

        // 5. Fox (Group.FOX) and non-pet cold-blooded/aquatic animals (frog, fish, crab) remain blocked from Pets
        for (nonPetIdx in intArrayOf(277 /* red fox */, 31 /* tree frog */, 1 /* goldfish */, 118 /* crab */)) {
            val npProbs = imageNetProbs(nonPetIdx to 0.20f, 207 to 0.35f)
            assertEquals(
                "Non-pet ImageNet class $nonPetIdx must veto domestic pet detection",
                null,
                PetRecognitionEngine.detectDomesticPet(
                    probs = npProbs,
                    analysis = AnimalTaxonomy.analyze(npProbs),
                    isLocalizedCrop = true,
                    semanticCocoClassId = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.COCO_CLASS_DOG,
                    semanticScore = 0.65f
                )
            )
        }

        // 6. Bidirectional & multi-species whole-photo consensus fixes CAT->DOG, DOG->RABBIT, and DOG->GUINEA_PIG
        val wholeDog = AnimalTaxonomy.analyze(imageNetProbs(259 /* pomeranian */ to 0.68f, 281 to 0.08f))
        val noisyCatCrop = AnimalTaxonomy.analyze(imageNetProbs(281 to 0.32f, 259 to 0.28f))
        assertEquals(
            PetSpecies.DOG,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.CAT,
                cropAnalysis = noisyCatCrop,
                wholePhotoAnalysis = wholeDog,
                juryVerdict = verdict(catProb = 0.44f, dogProb = 0.42f),
                singlePetInPhoto = true,
                petAreaFraction = 0.30f
            )
        )

        val wholeRabbit = AnimalTaxonomy.analyze(imageNetProbs(330 /* wood rabbit */ to 0.64f, 207 to 0.08f))
        val weakDogCrop = AnimalTaxonomy.analyze(imageNetProbs(207 to 0.30f, 330 to 0.22f))
        val rabbitSplitVerdict = SubjectVerificationJury.PetVerdict(
            domesticPetProb = 0.85f,
            claimedSpeciesProb = 0.38f,
            topNonPet = SubjectVerificationJury.PetConcept.NO_ANIMAL,
            topNonPetProb = 0.04f,
            reject = false,
            reason = "accept",
            resolvedDomesticConcept = SubjectVerificationJury.PetConcept.RABBIT,
            resolvedDomesticProb = 0.45f,
            domesticConceptProbs = mapOf(
                SubjectVerificationJury.PetConcept.DOG to 0.38f,
                SubjectVerificationJury.PetConcept.RABBIT to 0.45f
            )
        )
        assertEquals(
            PetSpecies.RABBIT,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = weakDogCrop,
                wholePhotoAnalysis = wholeRabbit,
                juryVerdict = rabbitSplitVerdict,
                singlePetInPhoto = true,
                petAreaFraction = 0.28f
            )
        )

        val wholeGp = AnimalTaxonomy.analyze(imageNetProbs(338 /* guinea pig */ to 0.66f, 207 to 0.06f))
        val gpSplitVerdict = SubjectVerificationJury.PetVerdict(
            domesticPetProb = 0.86f,
            claimedSpeciesProb = 0.34f,
            topNonPet = SubjectVerificationJury.PetConcept.NO_ANIMAL,
            topNonPetProb = 0.03f,
            reject = false,
            reason = "accept",
            resolvedDomesticConcept = SubjectVerificationJury.PetConcept.GUINEA_PIG,
            resolvedDomesticProb = 0.48f,
            domesticConceptProbs = mapOf(
                SubjectVerificationJury.PetConcept.DOG to 0.34f,
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.48f
            )
        )
        assertEquals(
            PetSpecies.GUINEA_PIG,
            PetRecognitionEngine.resolveSinglePetWholePhotoSpeciesConsensus(
                detectedSpecies = PetSpecies.DOG,
                cropAnalysis = weakDogCrop,
                wholePhotoAnalysis = wholeGp,
                juryVerdict = gpSplitVerdict,
                singlePetInPhoto = true,
                petAreaFraction = 0.25f
            )
        )

        // 7. Dedicated BEAR_WILD PetConcept decisively rejects bears misclaimed as DOG
        val bearTight = petScores(
            SubjectVerificationJury.PetConcept.BEAR_WILD to 0.142f,
            SubjectVerificationJury.PetConcept.DOG to 0.095f
        )
        val bearWide = petScores(
            SubjectVerificationJury.PetConcept.BEAR_WILD to 0.135f,
            SubjectVerificationJury.PetConcept.WILD_ZOO_ANIMAL to 0.090f,
            SubjectVerificationJury.PetConcept.DOG to 0.082f
        )
        val bearVerdict = SubjectVerificationJury.judgePet(
            tightScores = bearTight,
            wideScores = bearWide,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertTrue("Wild bear must be rejected by BEAR_WILD concept: $bearVerdict", bearVerdict.reject)
        assertTrue(
            "Expected non-pet wild rejection reason, got ${bearVerdict.reason}",
            SubjectVerificationJury.isNonPetWildRejectionReason(bearVerdict.reason)
        )
    }
}
