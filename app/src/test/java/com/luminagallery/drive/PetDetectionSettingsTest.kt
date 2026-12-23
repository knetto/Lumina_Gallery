package com.luminagallery.drive

import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.domain.model.UserPreferences
import com.luminagallery.drive.ui.screens.settings.formatEnabledPetsSummary
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PetDetectionSettingsTest {

    private fun probs(vararg entries: Pair<Int, Float>): FloatArray {
        val out = FloatArray(1000)
        for ((idx, v) in entries) out[idx] = v
        return out
    }

    @Test
    fun `preferences codec distinguishes unset default from explicitly empty set`() {
        assertEquals(
            UserPreferences.DEFAULT_ENABLED_PET_SPECIES,
            PreferencesManager.decodeEnabledPetSpecies(null)
        )
        assertEquals(5, UserPreferences.DEFAULT_ENABLED_PET_SPECIES.size)
        assertFalse(PersonClusterEntity.KIND_PET_BIRD in PreferencesManager.decodeEnabledPetSpecies(null))
        assertFalse(PersonClusterEntity.KIND_PET_HORSE in PreferencesManager.decodeEnabledPetSpecies(null))
        assertFalse(PersonClusterEntity.KIND_PET_REPTILE in PreferencesManager.decodeEnabledPetSpecies(null))

        val encodedEmpty = PreferencesManager.encodeEnabledPetSpecies(emptySet())
        assertEquals("", encodedEmpty)
        assertEquals(emptySet<String>(), PreferencesManager.decodeEnabledPetSpecies(encodedEmpty))
        assertEquals(emptySet<String>(), PreferencesManager.decodeEnabledPetSpecies("   "))

        val subset = setOf(PersonClusterEntity.KIND_PET_DOG, PersonClusterEntity.KIND_PET_HORSE)
        val encodedSubset = PreferencesManager.encodeEnabledPetSpecies(subset)
        assertEquals(subset, PreferencesManager.decodeEnabledPetSpecies(encodedSubset))

        // Unknown / malformed tokens are safely stripped
        assertEquals(
            setOf(PersonClusterEntity.KIND_PET_CAT),
            PreferencesManager.decodeEnabledPetSpecies("PET_CAT,PET_UNICORN,,INVALID")
        )
    }

    @Test
    fun `settings summary formats defaults, subsets, opt-ins, and all-off cleanly`() {
        assertEquals("Default pets (5)", formatEnabledPetsSummary(UserPreferences.DEFAULT_ENABLED_PET_SPECIES))
        assertEquals("All 8 pet types", formatEnabledPetsSummary(UserPreferences.ALL_PET_SPECIES))
        assertTrue(formatEnabledPetsSummary(emptySet()).startsWith("Off"))
        assertEquals(
            "Dogs, Cats",
            formatEnabledPetsSummary(setOf(PersonClusterEntity.KIND_PET_DOG, PersonClusterEntity.KIND_PET_CAT))
        )
        assertEquals(
            "Dogs, Cats, Horses",
            formatEnabledPetsSummary(
                setOf(
                    PersonClusterEntity.KIND_PET_DOG,
                    PersonClusterEntity.KIND_PET_CAT,
                    PersonClusterEntity.KIND_PET_HORSE
                )
            )
        )
        assertEquals(
            "4 selected · Dogs, Cats + 2 more",
            formatEnabledPetsSummary(
                setOf(
                    PersonClusterEntity.KIND_PET_DOG,
                    PersonClusterEntity.KIND_PET_CAT,
                    PersonClusterEntity.KIND_PET_RABBIT,
                    PersonClusterEntity.KIND_PET_BIRD
                )
            )
        )
    }

    @Test
    fun `disabling a pet species blocks detection while keeping other enabled pets active`() {
        val dogProbs = probs(207 to 0.86f) // Golden retriever
        val dogAnalysis = AnimalTaxonomy.analyze(dogProbs)
        val catProbs = probs(281 to 0.85f) // Tabby cat
        val catAnalysis = AnimalTaxonomy.analyze(catProbs)

        val catsOnly = setOf(PetSpecies.CAT)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = dogProbs,
                analysis = dogAnalysis,
                mlKitLabels = listOf("Dog" to 0.90f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
                semanticScore = 0.88f,
                enabledSpecies = catsOnly
            )
        )
        assertEquals(
            PetSpecies.CAT,
            PetRecognitionEngine.detectDomesticPet(
                probs = catProbs,
                analysis = catAnalysis,
                mlKitLabels = listOf("Cat" to 0.90f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.88f,
                enabledSpecies = catsOnly
            )?.species
        )

        // All pets disabled skips localization and detection completely
        assertFalse(
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = dogAnalysis,
                rawMlLabels = listOf("Dog" to 0.95f),
                hasSemanticAnimals = true,
                enabledSpecies = emptySet()
            )
        )
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = catProbs,
                analysis = catAnalysis,
                mlKitLabels = listOf("Cat" to 0.95f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.92f,
                enabledSpecies = emptySet()
            )
        )
    }

    @Test
    fun `opt-in horses are strictly rejected by default and cleanly detected only when enabled`() {
        val horseProbs = probs(339 to 0.72f) // Sorrel horse
        val horseAnalysis = AnimalTaxonomy.analyze(horseProbs)

        // Default OFF: strictly rejected
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = horseProbs,
                analysis = horseAnalysis,
                mlKitLabels = listOf("Horse" to 0.90f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_HORSE,
                semanticScore = 0.86f
            )
        )

        val withHorse = PetSpecies.DEFAULT_ENABLED + PetSpecies.HORSE
        assertTrue(
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = horseAnalysis,
                rawMlLabels = listOf("Horse" to 0.90f),
                enabledSpecies = withHorse
            )
        )
        val detected = PetRecognitionEngine.detectDomesticPet(
            probs = horseProbs,
            analysis = horseAnalysis,
            mlKitLabels = listOf("Horse" to 0.90f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_HORSE,
            semanticScore = 0.86f,
            enabledSpecies = withHorse
        )
        assertEquals(PetSpecies.HORSE, detected?.species)

        // Even with Horses enabled, zebras, cows, and pigs stay strictly rejected!
        val zebraProbs = probs(340 to 0.82f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = zebraProbs,
                analysis = AnimalTaxonomy.analyze(zebraProbs),
                mlKitLabels = listOf("Zebra" to 0.90f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_ZEBRA,
                semanticScore = 0.85f,
                enabledSpecies = withHorse
            )
        )
        val pigProbs = probs(341 to 0.85f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = pigProbs,
                analysis = AnimalTaxonomy.analyze(pigProbs),
                mlKitLabels = listOf("Pig" to 0.88f),
                isLocalizedCrop = true,
                enabledSpecies = withHorse
            )
        )
    }

    @Test
    fun `opt-in reptiles are strictly rejected by default and detect turtles or lizards while blocking crocodiles`() {
        val turtleProbs = probs(35 to 0.78f) // Mud turtle
        val turtleAnalysis = AnimalTaxonomy.analyze(turtleProbs)

        // Default OFF: strictly rejected
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = turtleProbs,
                analysis = turtleAnalysis,
                mlKitLabels = listOf("Turtle" to 0.85f),
                isLocalizedCrop = true
            )
        )

        val withReptile = PetSpecies.DEFAULT_ENABLED + PetSpecies.REPTILE
        val detected = PetRecognitionEngine.detectDomesticPet(
            probs = turtleProbs,
            analysis = turtleAnalysis,
            mlKitLabels = listOf("Turtle" to 0.85f),
            isLocalizedCrop = true,
            enabledSpecies = withReptile
        )
        assertEquals(PetSpecies.REPTILE, detected?.species)

        // Crocodiles & alligators stay strictly rejected even when Reptiles & Turtles are ON!
        val crocProbs = probs(49 to 0.82f) // African crocodile
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = crocProbs,
                analysis = AnimalTaxonomy.analyze(crocProbs),
                mlKitLabels = listOf("Crocodile" to 0.88f),
                isLocalizedCrop = true,
                enabledSpecies = withReptile
            )
        )
    }

    @Test
    fun `opt-in jury accepts genuine horses and reptiles while rejecting toys, rivals, and prints`() {
        val accept = SubjectVerificationJury.judgeOptInPet(
            tightTargetCos = 0.145f,
            tightBestRivalAnimalCos = 0.092f,
            tightBestContrastCos = 0.070f,
            tightToyContrastCos = 0.062f,
            wideTargetCos = 0.128f,
            wideBestRivalAnimalCos = 0.088f,
            wideToyContrastCos = 0.060f,
            isSigLip2 = true
        )
        assertFalse(accept.reject)
        assertEquals("accept-optin", accept.reason)
        assertEquals(
            PetSpecies.HORSE,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetSpecies.HORSE, accept)
        )

        val rivalReject = SubjectVerificationJury.judgeOptInPet(
            tightTargetCos = 0.110f,
            tightBestRivalAnimalCos = 0.132f,
            tightBestContrastCos = 0.065f,
            tightToyContrastCos = 0.060f,
            wideTargetCos = 0.105f,
            wideBestRivalAnimalCos = 0.135f,
            wideToyContrastCos = 0.058f,
            isSigLip2 = true
        )
        assertTrue(rivalReject.reject)
        assertEquals("optin-rival-animal", rivalReject.reason)

        val toyReject = SubjectVerificationJury.judgeOptInPet(
            tightTargetCos = 0.122f,
            tightBestRivalAnimalCos = 0.080f,
            tightBestContrastCos = 0.125f,
            tightToyContrastCos = 0.125f,
            wideTargetCos = 0.110f,
            wideBestRivalAnimalCos = 0.075f,
            wideToyContrastCos = 0.132f,
            isSigLip2 = true
        )
        assertTrue(toyReject.reject)
        assertEquals("wild-TOY_OR_STATUE", toyReject.reason)

        val printReject = SubjectVerificationJury.judgeOptInPet(
            tightTargetCos = 0.160f,
            tightBestRivalAnimalCos = 0.070f,
            tightBestContrastCos = 0.060f,
            tightToyContrastCos = 0.055f,
            wideTargetCos = 0.140f,
            wideBestRivalAnimalCos = 0.070f,
            wideToyContrastCos = 0.055f,
            isSigLip2 = true,
            isPrintedOrScreenDepiction = true
        )
        assertTrue(printReject.reject)
        assertEquals("printed-or-screen", printReject.reason)
    }

    @Test
    fun `opt-in species build valid embeddings and reconcile photo labels cleanly`() {
        val horseEmb = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetSpecies.HORSE,
            probs = probs(339 to 0.85f),
            coatDescriptor = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { 0.1f },
            spatialDescriptor = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { 0.1f },
            visualEmbedding = FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS) { 0.05f }
        )
        assertEquals(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, horseEmb.size)
        assertNotNull(PetSpecies.fromEntityKind(PersonClusterEntity.KIND_PET_HORSE))

        val reptileEmb = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetSpecies.REPTILE,
            probs = probs(35 to 0.80f),
            coatDescriptor = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { 0.1f },
            spatialDescriptor = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { 0.1f },
            visualEmbedding = FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS) { 0.05f }
        )
        assertEquals(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, reptileEmb.size)
        assertNotNull(PetSpecies.fromEntityKind(PersonClusterEntity.KIND_PET_REPTILE))

        val updated = PetRecognitionEngine.reconcilePhotoPetLabels(
            currentLabels = listOf("Grass", "Horse", "Pet"),
            activeSpecies = emptySet(),
            removedSpecies = setOf(PetSpecies.HORSE)
        )
        assertEquals(listOf("Grass"), updated)
    }
}
