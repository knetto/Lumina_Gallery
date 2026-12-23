package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.ImageNetObjectEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AnimalTaxonomyTest {

    private fun probs(vararg entries: Pair<Int, Float>): FloatArray =
        FloatArray(1000).also { arr -> entries.forEach { (i, p) -> arr[i] = p } }

    /** Monkey photo whose probability is spread over look-alike dog / primate classes. */
    private val spreadMonkey = probs(
        252 to 0.21f, // affenpinscher (dog)
        262 to 0.12f, // Brabancon griffon (dog)
        373 to 0.17f, // macaque
        380 to 0.14f, // titi
        378 to 0.12f, // capuchin
        382 to 0.08f  // squirrel monkey
    )

    @Test
    fun spreadMonkey_isLabelledMonkey_notDog() {
        val a = AnimalTaxonomy.analyze(spreadMonkey)
        assertEquals(AnimalTaxonomy.Group.PRIMATE, AnimalTaxonomy.confidentGroup(a, minMass = 0.40f, minLeadRatio = 1.5f))
        val labels = AnimalTaxonomy.displayLabels(a)
        assertFalse("Monkey must not be tagged Dog: $labels", "Dog" in labels)
        assertFalse("Bird" in labels)
    }

    @Test
    fun ambiguousAnimal_getsOnlyGenericOrNothing() {
        val a = AnimalTaxonomy.analyze(probs(207 to 0.30f, 373 to 0.28f, 88 to 0.20f))
        assertNull(AnimalTaxonomy.confidentGroup(a))
        val labels = AnimalTaxonomy.displayLabels(a)
        assertTrue(labels.none { it == "Dog" || it == "Monkey" || it == "Bird" })
    }

    @Test
    fun clearDogAndParrot_areStillRecognised() {
        val dog = AnimalTaxonomy.analyze(probs(207 to 0.62f, 208 to 0.20f))
        assertTrue("Dog" in AnimalTaxonomy.displayLabels(dog))
        val parrot = AnimalTaxonomy.analyze(probs(88 to 0.55f, 89 to 0.25f))
        val labels = AnimalTaxonomy.displayLabels(parrot)
        assertTrue("Parrot" in labels && "Bird" in labels)
    }

    @Test
    fun monkeyFaceCrop_isVetoedFromPeople() {
        val crop = AnimalTaxonomy.analyze(probs(373 to 0.08f, 380 to 0.06f, 252 to 0.10f, 903 to 0.04f))
        assertTrue(AnimalTaxonomy.isNonHumanFace(crop, wholePhoto = null))
    }

    @Test
    fun humanFaceCrop_withClothingCues_isKept() {
        val crop = AnimalTaxonomy.analyze(probs(903 to 0.30f, 837 to 0.20f, 457 to 0.10f, 254 to 0.05f))
        assertFalse(AnimalTaxonomy.isNonHumanFace(crop, wholePhoto = null))
    }

    @Test
    fun faceInsideMonkeyPhoto_isVetoed() {
        val whole = AnimalTaxonomy.analyze(probs(373 to 0.50f, 374 to 0.10f))
        val crop = AnimalTaxonomy.analyze(probs(373 to 0.04f, 252 to 0.03f, 600 to 0.20f))
        assertTrue(AnimalTaxonomy.isNonHumanFace(crop, whole))
    }

    @Test
    fun mlKitDogLabel_isDroppedWhenImageNetSaysMonkey() {
        val a = AnimalTaxonomy.analyze(spreadMonkey)
        assertFalse(SmartObjectVocabulary.isMlKitAnimalLabelConsistent("Dog", a))
        assertFalse(SmartObjectVocabulary.isMlKitAnimalLabelConsistent("Bird", a))
        assertTrue(SmartObjectVocabulary.isMlKitAnimalLabelConsistent("Beach", a))
    }

    @Test
    fun mergedLabels_forMonkeyPhoto_searchableAsAap_notHond() {
        val merged = SmartObjectVocabulary.mergeSceneAndObjectLabels(
            mlKitLabels = listOf("Dog" to 0.80f, "Tree" to 0.75f),
            imageNetLabels = emptyList(),
            animal = AnimalTaxonomy.analyze(spreadMonkey),
            animalSpecificLabel = null
        )
        assertTrue(merged.displayLabels.toString(), "Monkey" in merged.displayLabels)
        assertFalse("Dog" in merged.displayLabels)
        assertTrue(SmartObjectVocabulary.tokensMatch(merged.searchTokens, "aap"))
        assertFalse(SmartObjectVocabulary.tokensMatch(merged.searchTokens, "hond"))
        assertFalse(SmartObjectVocabulary.tokensMatch(merged.searchTokens, "dog"))
    }

    @Test
    fun tokensMatch_isWordAware() {
        assertFalse(SmartObjectVocabulary.tokensMatch("hotdog food eten", "dog"))
        assertFalse(SmartObjectVocabulary.tokensMatch("catamaran boat boot", "cat"))
        assertTrue(SmartObjectVocabulary.tokensMatch("dog hond honden pet", "dog"))
        assertTrue(SmartObjectVocabulary.tokensMatch("dog hond honden pet", "hond"))
        assertTrue(SmartObjectVocabulary.tokensMatch("Parrot,Bird", "parr"))
        assertTrue(SmartObjectVocabulary.tokensMatch("ice cream ijs dessert", "ice cream"))
    }

    @Test
    fun quantizedSoftmaxOutputsWithTruncatedTails_areNotDoubleSoftmaxed() {
        // Simulates an 8-bit quantized EfficientNet-Lite2 probability vector on a bare human face
        // where tail rounding leaves sum = 0.42 (< 0.90). Previously this ran a second softmax,
        // flattening all 1,000 classes to ~0.001 and causing 398 animal classes to sum to 0.398!
        val quantizedFaceOutput = probs(
            643 to 0.12f, // mask
            903 to 0.08f, // wig
            419 to 0.06f, // band aid
            373 to 0.04f, // stray primate noise
            207 to 0.02f  // stray dog noise
        )
        val normalized = ImageNetObjectEngine.normalizeOutputToProbabilities(quantizedFaceOutput)
        assertEquals(0.12f, normalized[643], 1e-4f)
        assertEquals(0.0f, normalized[0], 1e-6f)
        val analysis = AnimalTaxonomy.analyze(normalized)
        assertFalse(
            "Truncated quantized probabilities on a human face must NEVER be vetoed as animal (animalMass=${analysis.animalMass})",
            AnimalTaxonomy.isNonHumanFace(analysis, wholePhoto = null)
        )

        // All-zero quantized output must also stay zero (never softmaxed into 0.398 animalMass)
        val zeros = ImageNetObjectEngine.normalizeOutputToProbabilities(FloatArray(1000))
        assertEquals(0f, AnimalTaxonomy.analyze(zeros).animalMass, 1e-6f)

        // True unnormalized logits (negative values / > 1.0) MUST still be softmaxed properly
        val logits = FloatArray(1000) { -4.0f }.also { it[207] = 6.0f }
        val fromLogits = ImageNetObjectEngine.normalizeOutputToProbabilities(logits)
        assertTrue("Expected golden retriever logit to dominate after softmax, got ${fromLogits[207]}", fromLogits[207] > 0.90f)
    }

    @Test
    fun bareHumanFaceWithMlKitPortraitConfirmation_isNotVetoedByWeakStrayPrimateNoise() {
        // Close-up bare face with no clothing/glasses in frame: ImageNet has 0.12 stray primate mass
        // and 0 human clothing cue mass, while ML Kit strongly confirms Person/Smile/Forehead (0.85).
        val crop = AnimalTaxonomy.analyze(probs(373 to 0.07f, 380 to 0.05f))
        assertFalse(
            AnimalTaxonomy.isNonHumanFace(crop, wholePhoto = null, mlKitHumanConfidence = 0.85f)
        )
        // A real monkey (high primate mass 0.45) is STILL vetoed even if ML Kit guessed weakly
        val realMonkey = AnimalTaxonomy.analyze(probs(373 to 0.25f, 380 to 0.20f))
        assertTrue(
            AnimalTaxonomy.isNonHumanFace(realMonkey, wholePhoto = null, mlKitHumanConfidence = 0.70f)
        )
    }

    @Test
    fun pigAndWildBoar_areClassifiedAsPigAndSearchableAsVarkenNotDog() {
        val pig = AnimalTaxonomy.analyze(probs(341 to 0.58f, 342 to 0.16f, 245 to 0.08f))
        assertEquals(AnimalTaxonomy.Group.PIG, AnimalTaxonomy.confidentGroup(pig))
        val merged = SmartObjectVocabulary.mergeSceneAndObjectLabels(
            mlKitLabels = listOf("Dog" to 0.72f, "Pig" to 0.80f),
            imageNetLabels = emptyList(),
            animal = pig,
            animalSpecificLabel = "hog"
        )
        assertTrue("Expected Pig display label, got ${merged.displayLabels}", "Pig" in merged.displayLabels)
        assertFalse("Pig photo must never get Dog label: ${merged.displayLabels}", "Dog" in merged.displayLabels)
        assertTrue("Pig must be searchable in Dutch as varken: ${merged.searchTokens}", SmartObjectVocabulary.tokensMatch(merged.searchTokens, "varken"))
        assertFalse("Pig must not match dog/hond search: ${merged.searchTokens}", SmartObjectVocabulary.tokensMatch(merged.searchTokens, "hond"))
    }

    @Test
    fun wideVarietyOfAnimals_getSpecificLabelsAndBilingualDutchEnglishSearch() {
        val cases = listOf(
            Triple(277 /* red fox */, "Fox", "vos"),
            Triple(150 /* sea lion */, "Seal", "zeehond"),
            Triple(345 /* ox/cow */, "Cow", "koe"),
            Triple(348 /* ram/sheep */, "Sheep", "schaap"),
            Triple(350 /* ibex/goat */, "Goat", "geit"),
            Triple(354 /* camel */, "Camel", "kameel"),
            Triple(355 /* llama */, "Llama", "alpaca"),
            Triple(344 /* hippo */, "Hippo", "nijlpaard"),
            Triple(291 /* lion */, "Lion", "leeuw"),
            Triple(292 /* tiger */, "Tiger", "tijger"),
            Triple(145 /* king penguin */, "Penguin", "pinguin"),
            Triple(24 /* great grey owl */, "Owl", "uil"),
            Triple(33 /* loggerhead turtle */, "Turtle", "schildpad"),
            Triple(61 /* boa constrictor */, "Snake", "slang"),
            Triple(49 /* African crocodile */, "Crocodile", "krokodil"),
            Triple(360 /* otter */, "Otter", "otter"),
            Triple(104 /* wallaby/kangaroo */, "Kangaroo", "kangoeroe"),
            Triple(105 /* koala */, "Koala", "koala"),
            Triple(335 /* fox squirrel */, "Squirrel", "eekhoorn"),
            Triple(338 /* guinea pig */, "Guinea Pig", "cavia"),
            Triple(118 /* crab */, "Crab", "krab"),
            Triple(107 /* jellyfish */, "Jellyfish", "kwal"),
            Triple(2 /* great white shark */, "Shark", "haai"),
            Triple(72 /* spider */, "Spider", "spin"),
            Triple(366 /* gorilla */, "Gorilla", "gorilla"),
            Triple(383 /* Madagascar cat / lemur */, "Lemur", "maki")
        )
        for ((idx, expectedLabel, dutchToken) in cases) {
            val analysis = AnimalTaxonomy.analyze(probs(idx to 0.78f))
            val labels = AnimalTaxonomy.displayLabels(analysis)
            assertTrue("Index $idx should produce '$expectedLabel', got $labels", expectedLabel in labels)
            val tokens = SmartObjectVocabulary.buildSearchTokens(labels)
            assertTrue(
                "Expected '$expectedLabel' ($idx) to match Dutch query '$dutchToken' in tokens='$tokens'",
                SmartObjectVocabulary.tokensMatch(tokens, dutchToken)
            )
        }
        // Specific regression checks: Fox must NOT be labeled Wolf; Sea lion must NOT be labeled Whale!
        val foxLabels = AnimalTaxonomy.displayLabels(AnimalTaxonomy.analyze(probs(277 to 0.80f)))
        assertFalse("Fox must not be labeled Wolf: $foxLabels", "Wolf" in foxLabels)
        val sealLabels = AnimalTaxonomy.displayLabels(AnimalTaxonomy.analyze(probs(150 to 0.80f)))
        assertFalse("Sea lion must not be labeled Whale: $sealLabels", "Whale" in sealLabels)

        // Bilingual Dutch -> English semantic query translation covers wide animal variety
        val dutchChecks = mapOf(
            "varken" to "pig",
            "geit" to "goat",
            "cavia" to "guinea pig",
            "valkparkiet" to "cockatiel",
            "grasparkiet" to "budgie",
            "schildpad" to "turtle",
            "zeehond" to "seal",
            "kangoeroe" to "kangaroo",
            "luiaard" to "sloth",
            "kwal" to "jellyfish",
            "eekhoorn" to "squirrel",
            "uil" to "owl",
            "kip" to "chicken"
        )
        for ((nl, en) in dutchChecks) {
            assertTrue("Expected Dutch detection for '$nl'", com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.hasDutchQueryTerms(nl))
            assertEquals(en, com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.prepareSemanticQueryText(nl))
        }
    }

    @Test
    fun zeroShotSemanticAnimalTagger_mergeHygiene_andSearchableBreedTokens_workCleanly() {
        // 1. Open-set animal tag selector: clear Giraffe beats non-animal contrast cleanly; plush/non-animal rejected
        val giraffeScores = listOf("Giraffe" to 0.142f, "Zebra" to 0.088f, "Dog" to 0.040f)
        assertEquals(
            listOf("Giraffe"),
            com.luminagallery.drive.data.repository.ai.SemanticSearchEngine.selectQualifiedSemanticAnimalTags(
                animalScores = giraffeScores,
                maxNonAnimalScore = 0.085f,
                isSigLip2 = true
            )
        )
        // Plush teddy bear contrast (`0.118`) beats weak Bear score (`0.125`, margin 0.007 < 0.018) -> rejected!
        assertTrue(
            com.luminagallery.drive.data.repository.ai.SemanticSearchEngine.selectQualifiedSemanticAnimalTags(
                animalScores = listOf("Bear" to 0.125f, "Dog" to 0.080f),
                maxNonAnimalScore = 0.118f,
                isSigLip2 = true
            ).isEmpty()
        )
        // Two co-occurring animals (e.g. Zebra & Giraffe within 0.008) both survive
        assertEquals(
            listOf("Giraffe", "Zebra"),
            com.luminagallery.drive.data.repository.ai.SemanticSearchEngine.selectQualifiedSemanticAnimalTags(
                animalScores = listOf("Giraffe" to 0.136f, "Zebra" to 0.131f, "Dog" to 0.050f),
                maxNonAnimalScore = 0.080f,
                isSigLip2 = true
            )
        )

        // 2. Merging semantic non-pet Pig strips stale Dog/Pet tags when no pet was detected,
        //    while keeping real pet Dog tags intact when a pet actually exists in the photo!
        val pigMerged = SmartObjectVocabulary.mergeSemanticAnimalLabels(
            currentLabels = listOf("Outdoor", "Dog", "Pet"),
            semanticAnimalTags = listOf("Pig"),
            hasDetectedPet = false
        )
        assertEquals(listOf("Pig", "Outdoor"), pigMerged)

        val dogBesideCow = SmartObjectVocabulary.mergeSemanticAnimalLabels(
            currentLabels = listOf("Outdoor", "Dog", "Pet"),
            semanticAnimalTags = listOf("Cow"),
            hasDetectedPet = true
        )
        assertEquals(listOf("Cow", "Outdoor", "Dog", "Pet"), dogBesideCow)

        // 3. Searchable breed/pet-type token enrichment adds bilingual synonyms cleanly & idempotently
        val cockatielTokens = SmartObjectVocabulary.appendSearchableBreedTokens("pet bird vogel", "Cockatiel")
        assertTrue("Expected cockatiel in '$cockatielTokens'", SmartObjectVocabulary.tokensMatch(cockatielTokens, "cockatiel"))
        assertTrue("Expected valkparkiet in '$cockatielTokens'", SmartObjectVocabulary.tokensMatch(cockatielTokens, "valkparkiet"))
        assertEquals(
            "Appending same breed twice must be idempotent",
            cockatielTokens,
            SmartObjectVocabulary.appendSearchableBreedTokens(cockatielTokens, "Cockatiel")
        )
        val goldenTokens = SmartObjectVocabulary.appendSearchableBreedTokens("dog hond pet", "Golden Retriever")
        assertTrue("Expected 'golden retriever' in '$goldenTokens'", SmartObjectVocabulary.tokensMatch(goldenTokens, "golden retriever"))
    }
}
