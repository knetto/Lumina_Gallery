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
    }
}
