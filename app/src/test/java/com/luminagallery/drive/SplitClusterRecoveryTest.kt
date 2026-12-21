package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.DogProfileMetric
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototypeSeed
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class SplitClusterRecoveryTest {
    private fun vector(sim: Float, dim: Int = 512, axis: Int = 1) = FloatArray(dim).apply {
        this[dim - 1] = sim
        this[dim - 1 - axis] = sqrt(1f - sim * sim)
    }

    private fun group(id: String, center: FloatArray, noiseAxis: Int): ClusterCandidate {
        val references = listOf(-0.1f, 0.1f).map { noise ->
            center.copyOf().apply { this[noiseAxis] = noise }
        }
        return ClusterCandidate(
            id, center, 2, photoIds = setOf("$id-1", "$id-2"),
            exemplarEmbeddings = references, prototypes = listOf(FacePrototype(center, sampleCount = 2))
        )
    }

    private val a = group("a", vector(1f), 2)
    private val b = group("b", vector(0.46f), 3)

    private fun merges(vararg groups: ClusterCandidate) =
        FaceClusteringEngine.findGlobalGraphConsolidationGroups(groups.toList())

    @Test
    fun recurringAdultCanRecoverAClearIsolatedMatchButCannotBridgeRivals() {
        val refs = (2..5).map { axis -> vector(0.94f, axis = axis) }
        val profile = a.copy(
            sampleCount = 4, exemplarEmbeddings = refs,
            photoIds = setOf("p1", "p2", "p3", "p4")
        )
        val probe = vector(0.39f)
        val fragment = ClusterCandidate("fragment", probe, 1, exemplarEmbeddings = listOf(probe))
        assertEquals(1, merges(profile, fragment).size)
        assertEquals(1, merges(fragment, profile).size)
        assertTrue(merges(a, fragment).isEmpty())
        assertTrue(merges(profile, fragment.copy(photoIds = setOf("p2"))).isEmpty())
        assertTrue(merges(profile, fragment.copy(ageBand = FaceAgeBand.YOUNG_CHILD)).isEmpty())
        assertTrue(merges(profile, fragment, group("rival", vector(0.32f, axis = 8), 6)).isEmpty())
        val inconsistent = profile.copy(exemplarEmbeddings = refs.take(2) + listOf(vector(0f), vector(0f)))
        assertTrue(merges(inconsistent, fragment).isEmpty())
        val rejected = setOf(FaceClusteringEngine.canonicalPairKey("a", "fragment"))
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(profile, fragment), rejected).isEmpty())

        // Also cover the 0.46..0.495 band when a 4+1 pair misses supportsBorderlineMerge's exemplar floor.
        val midRefs = (2..5).map { axis -> vector(0.70f, axis = axis) }
        val midProfile = profile.copy(exemplarEmbeddings = midRefs)
        val midProbe = vector(0.47f)
        val midFragment = ClusterCandidate("mid-fragment", midProbe, 1, exemplarEmbeddings = listOf(midProbe))
        assertEquals(1, merges(midProfile, midFragment).size)
        assertTrue(merges(midProfile, midFragment, group("rival-mid", vector(0.38f, axis = 8), 6)).isEmpty())
        assertTrue(merges(midProfile.copy(negativePrototypes = listOf(midProbe)), midFragment).isEmpty())
    }

    @Test
    fun threeAdultReferencesMustAgreeToRecoverOneIsolatedPhoto() {
        val views = (2..4).map { vector(0.94f, axis = it) }
        val profile = a.copy(sampleCount = 3, exemplarEmbeddings = views)
        val stray = ClusterCandidate("stray", vector(0.44f), 1, exemplarEmbeddings = listOf(vector(0.44f)))
        assertEquals(1, merges(stray, profile).size)
        assertEquals(1, merges(profile, stray).size)
        assertTrue(merges(profile.copy(exemplarEmbeddings = views.take(2)), stray).isEmpty())
        assertTrue(merges(profile.copy(exemplarEmbeddings = List(3) { views.first().copyOf() }), stray).isEmpty())
        assertTrue(merges(profile.copy(exemplarEmbeddings = views.take(2) + vector(0.7f, axis = 5)), stray).isEmpty())
        assertTrue(merges(profile, stray, group("rival", vector(0.35f, axis = 6), 7)).isEmpty())
        assertTrue(merges(profile, stray.copy(ageBand = FaceAgeBand.YOUNG_CHILD)).isEmpty())
        assertTrue(merges(profile, stray.copy(photoIds = profile.photoIds)).isEmpty())
    }

    @Test
    fun weakResemblanceCannotCombineTwoEstablishedPeople() {
        fun profile(id: String, sim: Float) = group(id, vector(sim), 6).copy(
            sampleCount = 8,
            exemplarEmbeddings = (2..6).map { axis -> vector(sim).apply { this[axis] = 0.1f } }
        )
        val first = profile("one", 1f)
        assertTrue(merges(first, profile("lookalike", 0.39f)).isEmpty())
        assertEquals(1, merges(first, profile("split", 0.71f)).size)
    }

    @Test
    fun secondModelCanCheckMissedAdultPairsButNeedsStrongerIndependentEvidence() {
        val profile = a.copy(sampleCount = 5)
        val fragment = ClusterCandidate("fragment", vector(0.385f), 1)
        val engine = FaceClusteringEngine
        val pair = engine.findAdaFaceConsolidationCandidates(listOf(profile, fragment)).single()
        assertEquals("a", pair.targetPersonId)
        assertTrue(engine.shouldAutoMergeWithAdaFaceConsensus(pair.glintSimilarity, 0.62f))
        assertTrue(!engine.shouldAutoMergeWithAdaFaceConsensus(pair.glintSimilarity, 0.55f))
        assertTrue(engine.findAdaFaceConsolidationCandidates(listOf(a, fragment)).isEmpty())
        val rival = group("rival", vector(0.29f, axis = 8), 6).copy(photoIds = a.photoIds)
        assertTrue(engine.findAdaFaceConsolidationCandidates(listOf(profile, fragment, rival)).isEmpty())
        assertTrue(engine.findAdaFaceConsolidationCandidates(listOf(profile.copy(negativePrototypes = listOf(fragment.centroid)), fragment)).isEmpty())
        val first = ClusterCandidate("one", vector(1f), 1)
        val second = ClusterCandidate("two", vector(0.51f), 1)
        assertEquals(1, engine.findAdaFaceConsolidationCandidates(listOf(first, second)).size)
        assertTrue(engine.findAdaFaceConsolidationCandidates(listOf(first, second.copy(centroid = vector(0.48f)))).isEmpty())
    }

    @Test
    fun repeatedAdultMatchesRecoverCloseSplitsInEitherOrder() {
        val named = a.copy(isNamed = true)
        for (pair in listOf(listOf(named, b), listOf(b, named))) {
            val result = FaceClusteringEngine.findGlobalGraphConsolidationGroups(pair).single()
            assertEquals("a", result.targetPersonId)
            assertEquals(listOf("b"), result.sourcePersonIds)
        }
        val single = b.copy(sampleCount = 1, exemplarEmbeddings = listOf(b.centroid), prototypes = emptyList())
        assertEquals(1, merges(named, single).size)
        assertTrue(merges(single, a.copy(sampleCount = 1, exemplarEmbeddings = listOf(a.centroid))).isEmpty())
    }

    @Test
    fun oneLuckyPhotoOrACloseRivalIsInsufficient() {
        assertTrue(merges(a, b.copy(exemplarEmbeddings = emptyList())).isEmpty())
        assertTrue(merges(a, b.copy(exemplarEmbeddings = listOf(b.centroid, vector(0f, axis = 4)))).isEmpty())
        val rival = group("rival", vector(0.43f, axis = 2), 5)
        assertTrue(merges(a, b, rival).isEmpty())
        assertTrue(merges(a, b, rival.copy(photoIds = a.photoIds)).isEmpty())
        assertTrue(merges(a, group("weak", vector(0.41f), 4)).isEmpty())
    }

    @Test
    fun closeMatchesRespectCorrectionsNamesAndAgeRestrictions() {
        assertTrue(merges(a.copy(isNamed = true), b.copy(isNamed = true)).isEmpty())
        assertTrue(merges(a, b.copy(photoIds = a.photoIds)).isEmpty())
        assertTrue(merges(a, b.copy(excludedPhotoIds = a.photoIds)).isEmpty())
        assertTrue(merges(a, b.copy(negativePrototypes = listOf(a.centroid))).isEmpty())
        assertTrue(merges(a, b.copy(cannotLinkPersonIds = setOf("a"))).isEmpty())
        val rejected = setOf(FaceClusteringEngine.canonicalPairKey("ma", "mb"))
        val remembered = listOf(a.copy(memoryId = "ma"), b.copy(memoryId = "mb"))
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(remembered, rejected).isEmpty())
        val child = FacePrototype(a.centroid, FaceAgeBand.YOUNG_CHILD)
        assertTrue(merges(a.copy(prototypes = a.prototypes + child), b).isEmpty())
    }

    @Test
    fun oneSoftViewCanCorroborateAStrongAdultPairButAnUnrelatedViewCannot() {
        val first = a.copy(prototypes = emptyList())
        fun second(weak: Float): ClusterCandidate {
            val views = listOf(vector(0.82f), vector(weak, axis = 2))
            return b.copy(
                centroid = FaceClusteringEngine.averageNormalizedEmbeddings(views),
                exemplarEmbeddings = views, prototypes = emptyList()
            )
        }
        assertEquals(1, merges(first, second(0.33f)).size)
        assertTrue(merges(first, second(0.10f)).isEmpty())
    }

    @Test
    fun strongestPetPairIsRebuiltBeforeTakingAWeakerLink() {
        fun dog(id: String, similarity: Float, axis: Int) =
            group(id, vector(similarity, 608, axis), 3).copy(entityKind = PetSpecies.DOG.entityKind)
        val first = dog("first", 1f, 1)
        val second = dog("second", 0.96f, 1)
        val third = dog("third", 0.81f, 2)
        val result = merges(first, second, third).single()
        assertEquals(setOf("first", "second"), (result.sourcePersonIds + result.targetPersonId).toSet())
    }

    @Test
    fun bodyOnlyDogsNeedReciprocalEvidenceBeforeCombiningGroups() {
        fun dog(id: String, similarity: Float, axis: Int, count: Int = 3) =
            group(id, vector(similarity, 608, axis), 4).copy(
                entityKind = PetSpecies.DOG.entityKind, sampleCount = count
            )
        val first = dog("first", 1f, 1)
        assertTrue(merges(first, dog("similar", 0.76f, 1)).isEmpty())
        assertEquals(1, merges(first, dog("strong", 0.94f, 1)).size)
        val tied = (1..3).map { dog("dog-$it", 0.91f, it, 2) }
        assertTrue(merges(*tied.toTypedArray()).isEmpty())
        assertEquals(1, merges(tied[0], tied[1]).size)
        assertTrue(merges(tied[0], tied[1].copy(photoIds = tied[0].photoIds)).isEmpty())
    }

    @Test
    fun similarCatFragmentsWaitForTheirOwnStrongestPartner() {
        fun cat(id: String, sim: Float, axis: Int) = group(id, vector(sim, 608, axis), 5).copy(
            entityKind = PetSpecies.CAT.entityKind, petHeadCentroid = vector(0.94f, 384, axis)
        )
        val first = cat("cat-a", 1f, 1)
        val second = cat("cat-b", 0.94f, 2)
        val third = cat("cat-c", 0.92f, 3)
        val result = merges(first, second, third).single()
        assertEquals(setOf("cat-a", "cat-b"), (result.sourcePersonIds + result.targetPersonId).toSet())
        val established = first.copy(sampleCount = 4)
        val lookalike = cat("other", 0.81f, 4).copy(sampleCount = 4, petHeadCentroid = vector(0.93f, 384, 4))
        assertTrue(merges(established, lookalike).isEmpty())
        assertEquals(1, merges(established, lookalike.copy(petHeadCentroid = established.petHeadCentroid)).size)
        val nearIdentical = (1..3).map { cat("view-$it", 0.99f, it).copy(petHeadCentroid = first.petHeadCentroid) }
        assertEquals(2, merges(*nearIdentical.toTypedArray()).single().sourcePersonIds.size)
    }

    @Test
    fun establishedPetsWithSimilarBodiesStillNeedCompatibleHeads() {
        for (species in listOf(PetSpecies.DOG, PetSpecies.CAT)) {
            val first = group("first", vector(1f, 608), 2).copy(
                entityKind = species.entityKind, sampleCount = 4, petHeadCentroid = vector(1f, 384)
            )
            val other = group("other", vector(0.91f, 608), 3).copy(
                entityKind = species.entityKind, sampleCount = 4, petHeadCentroid = vector(0.61f, 384)
            )
            assertTrue(merges(first, other).isEmpty())
            assertEquals(1, merges(first, other.copy(petHeadCentroid = vector(0.83f, 384))).size)
            assertEquals(1, merges(first, other.copy(petHeadPrototypes = listOf(vector(0.93f, 384)))).size)
        }
    }

    @Test
    fun similarLookingEstablishedDogsNeedHeadAgreementWhenTied() {
        // All three share the same body similarity, with no clear first choice.
        val dogs = (1..3).map { axis ->
            group("dog-$axis", vector(0.90f, 608, axis), 4).copy(
                entityKind = PetSpecies.DOG.entityKind,
                sampleCount = 3, petHeadCentroid = vector(0.8f, 384, axis)
            )
        }
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(dogs).isEmpty())
        val matching = dogs[1].copy(petHeadCentroid = dogs[0].petHeadCentroid)
        val result = merges(dogs[0], matching, dogs[2]).single()
        assertEquals(setOf("dog-1", "dog-2"), (result.sourcePersonIds + result.targetPersonId).toSet())
    }

    @Test
    fun petHeadCorroboratesNearThresholdBodyWithoutOverridingConflicts() {
        for ((species, similarity) in listOf(PetSpecies.DOG to 0.70f, PetSpecies.CAT to 0.76f)) {
            val first = group("pet1", vector(1f, 608), 2).copy(
                entityKind = species.entityKind, petHeadCentroid = vector(1f, 384)
            )
            val second = group("pet2", vector(similarity, 608), 3).copy(
                entityKind = species.entityKind, petHeadCentroid = vector(0.89f, 384)
            )
            assertEquals(1, merges(first, second).size)
            assertTrue(merges(first, second.copy(petHeadCentroid = null)).isEmpty())
            assertTrue(merges(first, second.copy(petHeadCentroid = vector(0.4f, 384))).isEmpty())
            assertTrue(merges(first, second.copy(photoIds = first.photoIds)).isEmpty())
            assertTrue(merges(first, second.copy(entityKind = PetSpecies.BIRD.entityKind)).isEmpty())
        }
    }

    @Test
    fun adaFaceIr101CalibratesAdultThresholdWithoutRelaxingYouth() {
        assertEquals(
            FaceClusteringEngine.ARCFACE_CLUSTER_MATCH_THRESHOLD,
            FaceClusteringEngine.adultVisualFloorForModelVersion(512, 3, isSingletonTarget = false),
            1e-5f
        )
        assertEquals(
            FaceClusteringEngine.ARCFACE_CLUSTER_MATCH_THRESHOLD + FaceClusteringEngine.ADAFACE_IR101_ADULT_COSINE_DELTA,
            FaceClusteringEngine.adultVisualFloorForModelVersion(512, FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101, isSingletonTarget = false),
            1e-5f
        )

        val anchorV3 = ClusterCandidate(
            personId = "p3",
            centroid = vector(1f),
            sampleCount = 4,
            photoIds = setOf("1", "2", "3", "4"),
            exemplarEmbeddings = listOf(vector(1f)),
            prototypes = listOf(FacePrototype(vector(1f), sampleCount = 4)),
            embeddingModelVersion = 3
        )
        val anchorV4 = anchorV3.copy(personId = "p4", embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101)
        val borderlineAdult = vector(0.448f)

        assertNull(FaceClusteringEngine.findBestMatchingCluster(embedding = borderlineAdult, candidates = listOf(anchorV3)))
        assertEquals("p4", FaceClusteringEngine.findBestMatchingCluster(embedding = borderlineAdult, candidates = listOf(anchorV4))?.personId)

        val childV4 = anchorV4.copy(
            personId = "c4",
            ageBand = FaceAgeBand.YOUNG_CHILD,
            prototypes = listOf(FacePrototype(vector(1f), ageBand = FaceAgeBand.YOUNG_CHILD, sampleCount = 4))
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = vector(0.55f),
                candidates = listOf(childV4),
                faceAgeBand = FaceAgeBand.YOUNG_CHILD
            )
        )

        val sPrimary = PersonSummary("p", "", false, false, null, null, 2, setOf("1", "2"))
        val sSingle = PersonSummary("q", "", false, false, null, null, 1, setOf("3"))
        val sSingle2 = PersonSummary("r", "", false, false, null, null, 1, setOf("4"))
        assertFalse(PeopleViewModel.shouldSurfaceMergeSuggestion(sPrimary, sSingle, 0.40f, 512, embeddingModelVersion = 3))
        assertTrue(
            PeopleViewModel.shouldSurfaceMergeSuggestion(
                sPrimary,
                sSingle,
                0.40f,
                512,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        )
        assertFalse(PeopleViewModel.shouldSurfaceMergeSuggestion(sSingle, sSingle2, 0.545f, 512, embeddingModelVersion = 3))
        assertTrue(
            PeopleViewModel.shouldSurfaceMergeSuggestion(
                sSingle,
                sSingle2,
                0.545f,
                512,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        )
        assertFalse(
            PeopleViewModel.shouldSurfaceMergeSuggestion(
                sPrimary.copy(ageBand = PersonClusterEntity.AGE_YOUNG_CHILD),
                sSingle.copy(ageBand = PersonClusterEntity.AGE_YOUNG_CHILD),
                0.40f,
                512,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        )
    }

    @Test
    fun userConfirmedPrototypeSurvivesAndReunitesDiverseSplits() {
        val primary = vector(1f, axis = 1)
        val sunglasses = vector(0.30f, axis = 10)
        val encodedV2 = FaceClusteringEngine.encodePrototypes(
            listOf(
                FacePrototype(primary, sampleCount = 4, isUserConfirmed = false),
                FacePrototype(sunglasses, sampleCount = 1, isUserConfirmed = true)
            )
        )
        val decodedV2 = FaceClusteringEngine.decodePrototypes(encodedV2)
        assertEquals(2, decodedV2.size)
        assertFalse(decodedV2[0].isUserConfirmed)
        assertTrue(decodedV2[1].isUserConfirmed)

        // Verify backward compatibility decoding legacy LPR1 blobs.
        val legacyBlob = ByteBuffer.allocate(8 + 25 + 512 * 4).order(ByteOrder.LITTLE_ENDIAN).apply {
            putInt(0x4C505231)
            putInt(1)
            put(FaceAgeBand.STANDARD.ordinal.toByte())
            putLong(100L)
            putLong(200L)
            putInt(3)
            putInt(512)
            primary.forEach { putFloat(it) }
        }.array()
        val decodedLegacy = FaceClusteringEngine.decodePrototypes(legacyBlob)
        assertEquals(1, decodedLegacy.size)
        assertFalse(decodedLegacy[0].isUserConfirmed)

        val adultBank = FaceClusteringEngine.buildPrototypeBankFromFaces(
            faces = listOf(
                FacePrototypeSeed(primary, FaceAgeBand.STANDARD, 100L, 0.9f),
                FacePrototypeSeed(primary, FaceAgeBand.STANDARD, 200L, 0.9f),
                FacePrototypeSeed(primary, FaceAgeBand.STANDARD, 300L, 0.9f),
                FacePrototypeSeed(primary, FaceAgeBand.STANDARD, 400L, 0.9f),
                FacePrototypeSeed(sunglasses, FaceAgeBand.STANDARD, 500L, 0.55f, isUserConfirmed = true)
            ),
            maxPrototypes = FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON,
            isPet = false
        )
        assertTrue(adultBank.any { it.isUserConfirmed && FaceClusteringEngine.cosineSimilarity(it.embedding, sunglasses) > 0.99f })

        val childBank = FaceClusteringEngine.buildPrototypeBankFromFaces(
            faces = listOf(
                FacePrototypeSeed(primary, FaceAgeBand.YOUNG_CHILD, 100L, 0.9f),
                FacePrototypeSeed(primary, FaceAgeBand.YOUNG_CHILD, 200L, 0.9f),
                FacePrototypeSeed(primary, FaceAgeBand.YOUNG_CHILD, 300L, 0.9f),
                FacePrototypeSeed(sunglasses, FaceAgeBand.YOUNG_CHILD, 400L, 0.55f, isUserConfirmed = true)
            ),
            maxPrototypes = FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON,
            isPet = false
        )
        assertTrue(childBank.any { it.isUserConfirmed && FaceClusteringEngine.cosineSimilarity(it.embedding, sunglasses) > 0.99f })

        val updatedLowQ = FaceClusteringEngine.updatePrototypeBank(
            existing = listOf(FacePrototype(primary, FaceAgeBand.STANDARD, 100L, 100L, 4, false)),
            newEmbedding = sunglasses,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 600L,
            sampleWeight = 0.29f,
            maxPrototypes = FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON,
            isPet = false,
            isUserConfirmed = true
        )
        assertTrue(updatedLowQ.any { it.isUserConfirmed && FaceClusteringEngine.cosineSimilarity(it.embedding, sunglasses) > 0.99f })

        val anchor = ClusterCandidate(
            personId = "anchor",
            centroid = primary,
            sampleCount = 5,
            isNamed = true,
            photoIds = setOf("a1", "a2", "a3", "a4", "a5"),
            exemplarEmbeddings = listOf(primary),
            prototypes = adultBank,
            isUserMerged = true
        )
        val frag = ClusterCandidate(
            personId = "frag",
            centroid = sunglasses,
            sampleCount = 1,
            photoIds = setOf("f1"),
            exemplarEmbeddings = listOf(sunglasses),
            prototypes = listOf(FacePrototype(sunglasses, sampleCount = 1))
        )
        assertEquals("anchor", FaceClusteringEngine.findBestMatchingCluster(embedding = sunglasses, candidates = listOf(anchor))?.personId)
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(anchor, frag)).size)
        assertEquals(1, merges(anchor, frag).size)

        // Firewalls remain intact even with user-confirmed sub-prototypes.
        val negAnchor = anchor.copy(negativePrototypes = listOf(sunglasses))
        assertNull(FaceClusteringEngine.findBestMatchingCluster(embedding = sunglasses, candidates = listOf(negAnchor)))
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(negAnchor, frag)).isEmpty())
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(anchor, frag), setOf(FaceClusteringEngine.canonicalPairKey("anchor", "frag"))).isEmpty())
        assertTrue(merges(anchor, frag.copy(photoIds = setOf("a1"))).isEmpty())
    }

    @Test
    fun petHeadPrototypesPairMetricAndAlphaQeImprovePetReId() {
        val sparsePetA = vector(0.95f, dim = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, axis = 1)
        val sparsePetB = vector(0.85f, dim = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, axis = 2)
        assertEquals(0f, DogProfileMetric.pairAdjustment(sparsePetA, sparsePetB, FaceClusteringEngine.cosineSimilarity(sparsePetA, sparsePetB)), 1e-6f)

        val denseA = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM) { i ->
            if (i < PetRecognitionEngine.PET_EMBEDDING_DIM) 0f else ((i % 7) - 3) * 0.1f + 0.05f
        }
        val denseB = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM) { i ->
            if (i < PetRecognitionEngine.PET_EMBEDDING_DIM) 0f else ((i % 7) - 3) * 0.1f + if (i % 2 == 0) 0.07f else 0.03f
        }
        val denseANorm = FaceClusteringEngine.l2Normalize(denseA)
        val denseBNorm = FaceClusteringEngine.l2Normalize(denseB)
        val denseRaw = FaceClusteringEngine.cosineSimilarity(denseANorm, denseBNorm)
        val adjAB = DogProfileMetric.pairAdjustment(denseANorm, denseBNorm, denseRaw)
        val adjBA = DogProfileMetric.pairAdjustment(denseBNorm, denseANorm, denseRaw)
        assertEquals(adjAB, adjBA, 1e-5f)
        assertTrue(adjAB in -0.045f..0.035f)
        val cache = DogProfileMetric.GraphCache()
        assertEquals(adjAB, cache.pairAdjustment(denseANorm, denseBNorm, denseRaw), 0f)
        assertEquals(adjBA, cache.pairAdjustment(denseBNorm, denseANorm, denseRaw), 0f)
        assertEquals(0f, cache.pairAdjustment(sparsePetA, sparsePetB, 0.81f), 0f)
        assertEquals(0f, cache.pairAdjustment(denseANorm, denseBNorm, 0.5f), 0f)

        val head1 = FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS).apply { this[0] = 1f }
        val head2 = FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS).apply { this[1] = 1f }
        val shiftedCentroid = FaceClusteringEngine.l2Normalize(
            FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS).apply { this[0] = 0.6f; this[1] = 0.6f }
        )
        val dogClusterA = ClusterCandidate(
            personId = "dogA",
            centroid = sparsePetA,
            sampleCount = 3,
            entityKind = PetSpecies.DOG.entityKind,
            petHeadCentroid = head1,
            petHeadPrototypes = listOf(head1, head2)
        )
        val dogClusterB = ClusterCandidate(
            personId = "dogB",
            centroid = sparsePetA,
            sampleCount = 2,
            entityKind = PetSpecies.DOG.entityKind,
            petHeadCentroid = shiftedCentroid,
            petHeadPrototypes = listOf(head2)
        )
        assertTrue(PetRecognitionEngine.evaluateDualPetHeadPair(dogClusterA, dogClusterB) >= 0.99f)

        fun petVec(sim: Float, axis: Int = 1): FloatArray = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM).apply {
            val idx = PetRecognitionEngine.PET_EMBEDDING_DIM
            this[idx] = sim
            this[idx + axis] = sqrt(1f - sim * sim)
        }

        val dogAnchor = ClusterCandidate(
            personId = "dogAnchor",
            centroid = petVec(1f),
            sampleCount = 4,
            photoIds = setOf("d1", "d2", "d3", "d4"),
            entityKind = PetSpecies.DOG.entityKind,
            exemplarEmbeddings = listOf(petVec(1f)),
            prototypes = listOf(FacePrototype(petVec(1f), sampleCount = 4))
        )
        val smallDog = RetroactiveFaceCandidate(
            faceId = "fDog1",
            itemId = "d5",
            sourcePersonId = "dogFrag",
            embedding = petVec(0.89f),
            qualityScore = 0.85f,
            entityKind = PetSpecies.DOG.entityKind
        )
        val dogMoves = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
            anchors = listOf(dogAnchor),
            smallFaces = listOf(smallDog)
        )
        assertEquals(1, dogMoves.size)
        assertEquals("dogAnchor", dogMoves.single().targetPersonId)

        // Wrong species & rejected pairs must be blocked.
        assertTrue(
            FaceClusteringEngine.refineUnconfirmedFaceAssignments(
                anchors = listOf(dogAnchor),
                smallFaces = listOf(smallDog.copy(entityKind = PetSpecies.CAT.entityKind))
            ).isEmpty()
        )
        assertTrue(
            FaceClusteringEngine.refineUnconfirmedFaceAssignments(
                anchors = listOf(dogAnchor),
                smallFaces = listOf(smallDog),
                rejectedPairs = setOf(FaceClusteringEngine.canonicalPairKey("dogAnchor", "dogFrag"))
            ).isEmpty()
        )

        val catAnchor = ClusterCandidate(
            personId = "catAnchor",
            centroid = petVec(1f),
            sampleCount = 4,
            photoIds = setOf("c1", "c2", "c3", "c4"),
            entityKind = PetSpecies.CAT.entityKind,
            exemplarEmbeddings = listOf(petVec(1f)),
            prototypes = listOf(FacePrototype(petVec(1f), sampleCount = 4))
        )
        val smallCat = smallDog.copy(faceId = "fCat1", itemId = "c5", sourcePersonId = "catFrag", entityKind = PetSpecies.CAT.entityKind)
        val catMoves = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
            anchors = listOf(catAnchor),
            smallFaces = listOf(smallCat)
        )
        assertEquals(1, catMoves.size)
        assertEquals("catAnchor", catMoves.single().targetPersonId)
    }

    @Test
    fun legacyMegaDescriptorFingerprintNormalizesWithoutDroppingBackboneUpgrade() {
        val v46 = "glintr100.onnx|pet_embedder_dinov2_small_int8.onnx+pet_embedder_megadescriptor_t_224_int8.onnx|siglip2_base_256|sota_v3"
        val v47 = "glintr100.onnx|pet_embedder_dinov2_small_int8.onnx|siglip2_base_256|sota_v3"
        val v48 = "adaface_ir_101_fp16.onnx|pet_embedder_dinov2_small_int8.onnx|siglip2_base_256|sota_v3"
        assertEquals(v47, SmartRecognitionManager.normalizeLegacyModelFingerprint(v46))
        assertEquals(v47, SmartRecognitionManager.normalizeLegacyModelFingerprint(v47))
        assertTrue(SmartRecognitionManager.normalizeLegacyModelFingerprint(v48) != SmartRecognitionManager.normalizeLegacyModelFingerprint(v47))
    }
}
