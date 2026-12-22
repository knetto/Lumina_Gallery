package com.luminagallery.drive

import com.luminagallery.drive.data.local.dao.LightFaceRow
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.ui.screens.people.buildRankedCombineCandidatesForMultiple
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.BackgroundMemorySighting
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RecentPhotoMoment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.PendingBodyMemoryStore
import com.luminagallery.drive.data.repository.ai.PersonBodyReIdEngine
import com.luminagallery.drive.data.repository.ai.PersonalLibraryCalibrator
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.PetVisualEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.RecognitionRecovery
import com.luminagallery.drive.data.repository.ai.DogProfileMetric
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.ScenePerson
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class RecognitionGroupingRegressionTest {
    private fun face(sim: Float = 1f) = FloatArray(512).apply {
        this[0] = sim
        this[1] = sqrt(1f - sim * sim)
    }

    private fun background(id: Int, time: Long, body: FloatArray? = null) =
        BackgroundMemorySighting("b$id", "p$id", face(), 0.1f, 0.2f, 0.16f, 0.28f,
            0.6f, photoEpochMs = time, torsoDescriptor = body)

    @Test
    fun burstLengthDoesNotProveRecurrenceEvenWithUnrelatedPhotos() {
        val burst = List(12) { background(it, 1000L + it * 300L) }
        val unrelated = background(13, 900_000L).copy(embedding = face(0f))
        assertTrue(FaceClusteringEngine.discoverRecurringBackgroundClusters(burst + unrelated).isEmpty())
        val repeat = background(14, 900_000L)
        assertEquals(13, FaceClusteringEngine.discoverRecurringBackgroundClusters(burst + repeat).single().size)
    }

    @Test
    fun twoIndependentSightingsRequireSameBodyModelAndStrongAgreement() {
        fun body(dim: Int) = FloatArray(dim).apply {
            this[0] = 1f
            this[dim - FaceClusteringEngine.TORSO_DESCRIPTOR_DIM] = 1f
        }
        val osnet = body(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM)
        val dino = body(FaceClusteringEngine.DEEP_TORSO_COMBINED_DIM)
        val a = background(1, 1000L, osnet)
        val b = background(2, 901_000L, osnet)
        fun groups(other: BackgroundMemorySighting) =
            FaceClusteringEngine.discoverRecurringBackgroundClusters(listOf(a, other))
        assertEquals(2, groups(b).single().size)
        assertTrue(groups(b.copy(itemId = a.itemId)).isEmpty())
        assertTrue(groups(b.copy(photoEpochMs = 0L)).isEmpty())
        assertTrue(groups(b.copy(torsoDescriptor = dino)).isEmpty())
        assertTrue(groups(b.copy(torsoDescriptor = null)).isEmpty())
        assertTrue(groups(b.copy(torsoDescriptor = osnet.copyOf().apply { this[0] = 0.79f })).isEmpty())
        assertTrue(groups(b.copy(embedding = face(0.53f))).isEmpty())
    }

    @Test
    fun overlappingBodiesDoNotShareOneFaceOrStealAnExclusiveMatch() {
        val left = ScenePerson(FaceBox(0.20f, 0.1f, 0.46f, 0.94f), 0.96f)
        val right = ScenePerson(FaceBox(0.32f, 0.1f, 0.58f, 0.94f), 0.84f)
        val shared = FaceBox(0.32f, 0.15f, 0.40f, 0.25f)
        val exclusive = FaceBox(0.22f, 0.15f, 0.30f, 0.25f)
        for (people in listOf(listOf(left, right), listOf(right, left))) {
            val tile = SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
                people, listOf(shared), 1000, 1000
            ).single()
            assertTrue(tile.left + tile.width / 2 in 449..451)
            val owners = SemanticSegmentationEngine.matchFacesToScenePersons(
                mapOf(1 to shared, 2 to exclusive), people
            )
            assertEquals(left, owners[2]?.person)
            assertEquals(right, owners[1]?.person)
            assertTrue(SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
                people, listOf(shared, exclusive), 1000, 1000
            ).isEmpty())
        }
    }

    @Test
    fun faceBehindAnotherSurvivesDetectorAndTileFusionWhileRepeatedHitDisappears() {
        // Two heads with 54% IoU, one row higher. Previously the weaker hit
        // disappeared in SCRFD before it could even get an identity embedding.
        val index = (10 * 20 + 10) * 2
        val scores = FloatArray(index + 2)
        val boxes = FloatArray(scores.size * 4)
        val points = FloatArray(scores.size * 10)
        for (i in index..index + 1) {
            val dy = if (i == index) 0f else -1.5f
            scores[i] = if (i == index) 0.94f else 0.84f
            floatArrayOf(2f, 2.5f - dy, 2f, 2.5f + dy).copyInto(boxes, i * 4)
            floatArrayOf(-0.8f, dy - 0.7f, 0.8f, dy - 0.7f, 0f, dy,
                -0.6f, dy + 0.9f, 0.6f, dy + 0.9f).copyInto(points, i * 10)
        }
        val hits = ScrfdFaceDecoder.decode(
            listOf(ScrfdFaceDecoder.StrideOutputs(32, scores, boxes, points)),
            0, 0, 640, 640, 640, 640
        )
        assertEquals(2, hits.size)
        val weak = hits.first().copy(scrfdConfidence = 0.53f)
        val detail = hits.map { it.scaledTo(0.5f, 0.5f) }
        val upgraded = RecognitionRecovery.mergeGroupDetail(
            listOf(weak.scaledTo(0.5f, 0.5f)), detail, 640f, 640f
        )
        assertEquals(detail, upgraded)
        assertEquals(detail, RecognitionRecovery.mergeGroupDetail(detail, detail, 640f, 640f))
        assertTrue(RecognitionRecovery.mergeGroupDetail(
            listOf(detail.first()), listOf(detail.last().copy(scrfdConfidence = 0.54f)), 640f, 640f
        ).size == 1)
        val repeat = hits.first().scaledTo(1f, 1f, offsetX = 3f, offsetY = 2f)
        for (input in listOf(hits + repeat, (hits + repeat).reversed())) {
            val fused = FaceClusteringEngine.deduplicateDetectedFaces(
                input, { it.toNormalizedBox(640f, 640f) }, { it.faceConfidence },
                canMerge = { a, b -> a.canShareFaceLocation(b) }
            )
            assertEquals(2, fused.size)
            val a = fused[0].toNormalizedBox(640f, 640f)
            val b = fused[1].toNormalizedBox(640f, 640f)
            assertTrue(!SubjectVerificationJury.isSameFaceInPhoto(a, b, 0.47f))
        }
    }

    @Test
    fun smallerHeadBehindForegroundSubjectIsNotADuplicateByContainment() {
        val front = FaceBox(0.20f, 0.20f, 0.60f, 0.70f)
        val back = FaceBox(0.22f, 0.18f, 0.49f, 0.52f)
        assertTrue(SubjectVerificationJury.containmentOfSmaller(front, back) > 0.90f)
        for (sim in listOf(null, 0.25f, 0.47f)) {
            assertTrue(!SubjectVerificationJury.isSameFaceInPhoto(front, back, sim))
            assertTrue(!SubjectVerificationJury.isSameFaceInPhoto(back, front, sim))
        }
    }

    @Test
    fun duplicateBoxesCollapseEvenWithABadCropButNeighboursStaySeparate() {
        val box = FaceBox(0.1f, 0.1f, 0.4f, 0.5f)
        val shifted = FaceBox(0.12f, 0.13f, 0.41f, 0.51f)
        val neighbour = FaceBox(0.33f, 0.1f, 0.63f, 0.5f)
        val detections = listOf(shifted, box, box, neighbour)
        val kept = SubjectVerificationJury.collapseSamePhotoDuplicates(
            detections, { it }, { if (it == shifted) face(0f) else face() },
            { if (it == box) 2f else 1f }
        )
        assertEquals(listOf(box, neighbour), kept)
    }

    @Test
    fun mirrorNeedsReversedDetailAndStrongIdentityAndHonoursSeparation() {
        val n = SubjectVerificationJury.MIRROR_CROP_SIZE
        val left = FaceBox(0.06f, 0.2f, 0.28f, 0.55f)
        val right = FaceBox(0.72f, 0.3f, 0.86f, 0.52f)
        val random = java.util.Random(27)
        val portrait = IntArray(n * n) { random.nextInt(220) * 0x010101 }
        val reversed = IntArray(n * n) { i ->
            val x = i % n
            portrait[i - x + n - 1 - x] + 0x181818
        }
        var cropsRead = 0
        fun collapse(other: IntArray, sim: Float = 0.86f, allowed: Boolean = true) =
            SubjectVerificationJury.collapseSamePhotoDuplicates(
                listOf(right, left), { it }, { if (it == left) face() else face(sim) },
                { if (it == left) 10f else 1f },
                portraitOf = { cropsRead++; if (it == left) portrait else other },
                canCollapse = { _, _ -> allowed }
            )
        assertEquals(2, collapse(reversed, sim = 0.45f).size)
        assertEquals(0, cropsRead)
        assertEquals(listOf(left), collapse(reversed))
        assertEquals(2, collapse(portrait).size)
        assertEquals(2, collapse(reversed, allowed = false).size)
        assertEquals(2, collapse(IntArray(n * n)).size)
    }

    @Test
    fun dogRankingIncludesCloseRivalsAndDoesNotUseSparseEvidence() {
        fun ranking(size: Int, rival: Float): DogProfileMetric.Neighbours {
            val profiles = List(size) { ClusterCandidate("dog-$it", FloatArray(608), 1, entityKind = PetSpecies.DOG.entityKind) }
            val result = DogProfileMetric.Neighbours(profiles, DogProfileMetric.GraphCache())
            for (i in 0 until size) for (j in i + 1 until size) {
                result.record(i, j, when {
                    i == 0 && j == 1 -> 0.75f
                    i == 0 && j == 2 -> rival
                    else -> 0.49f
                })
            }
            result.rank()
            return result
        }
        assertTrue(ranking(16, 0.68f).supports(0, 1))
        assertTrue(!ranking(16, 0.68f).supports(0, 1, established = true))
        assertTrue(!ranking(16, 0.749f).supports(0, 1))
        assertTrue(!ranking(16, 0.79f).supports(0, 1))
        assertTrue(!ranking(8, 0.68f).supports(0, 1))
    }

    @Test
    fun broadDogProfileCannotWinOnlyBecauseItsViewsWereAveraged() {
        val profiles = List(16) { i ->
            val center = FloatArray(608).apply { this[224] = 1f }
            val views = listOf(-0.6f, 0.6f).map { offset ->
                center.copyOf().apply { this[224] = 0.8f; this[225] = offset }
            }
            ClusterCandidate("dog-$i", center, if (i == 1) 2 else 1,
                entityKind = PetSpecies.DOG.entityKind,
                exemplarEmbeddings = if (i == 1) views else listOf(center))
        }
        val ranks = DogProfileMetric.Neighbours(profiles, DogProfileMetric.GraphCache())
        for (i in profiles.indices) for (j in i + 1 until profiles.size) {
            ranks.record(i, j, when {
                i == 0 && j == 1 -> .80f
                i == 0 && j == 2 -> .78f
                else -> .50f
            })
        }
        ranks.rank()
        assertTrue(!ranks.supports(0, 1))
        assertTrue(ranks.supports(0, 2))
    }

    @Test
    fun closeDogRivalsNeedAgreementAcrossTheOriginalViews() {
        val rng = java.util.Random(524L)
        fun view() = FaceClusteringEngine.l2Normalize(FloatArray(608) { i ->
            if (i < 224) 0f else rng.nextGaussian().toFloat()
        })
        val reference = view()
        val unrelated = view()
        fun supported(extra: FloatArray): Boolean {
            val profiles = List(16) { i ->
                val views = if (i == 1) listOf(reference, extra, extra) else listOf(reference)
                ClusterCandidate("dog-$i", reference, views.size, entityKind = PetSpecies.DOG.entityKind,
                    exemplarEmbeddings = views)
            }
            val ranks = DogProfileMetric.Neighbours(profiles, DogProfileMetric.GraphCache())
            for (i in profiles.indices) for (j in i + 1 until profiles.size) {
                ranks.record(i, j, when {
                    i == 0 && j == 1 -> .80f
                    i < 2 && j == 2 -> .78f
                    else -> .50f
                })
            }
            ranks.rank()
            return ranks.supports(0, 1)
        }
        assertTrue(supported(reference))
        assertTrue(!supported(unrelated))
    }

    @Test
    fun densityRankingCannotOverrideTwoDogsInOnePhotoOrAUserSeparation() {
        val rng = java.util.Random(721L)
        fun view() = FaceClusteringEngine.l2Normalize(FloatArray(608) { i ->
            if (i < 224) 0f else rng.nextGaussian().toFloat()
        })
        fun profile(id: String, vector: FloatArray) = ClusterCandidate(
            id, vector, 1, entityKind = PetSpecies.DOG.entityKind,
            exemplarEmbeddings = listOf(vector), photoIds = setOf(id)
        )
        val others = List(16) { profile("different-$it", view()) }
        val dog = profile("dog", view())
        val otherView = view()
        val similar = profile("similar", FloatArray(608) { 0.68f * dog.centroid[it] + 0.73f * otherView[it] })
        fun merge(other: ClusterCandidate) =
            FaceClusteringEngine.findGlobalGraphConsolidationGroups(others + dog + other)
        assertEquals(1, merge(similar).size)
        assertTrue(merge(similar.copy(photoIds = dog.photoIds)).isEmpty())
        assertTrue(merge(similar.copy(cannotLinkPersonIds = setOf(dog.personId))).isEmpty())
        assertTrue(merge(similar.copy(negativePrototypes = listOf(dog.centroid))).isEmpty())
    }

    @Test
    fun weakBodyOnlyPetWaitsForGraphButConfirmedOrStrongHeadCanMatch() {
        fun vector(sim: Float, size: Int) = FloatArray(size).apply {
            this[lastIndex] = sim
            this[lastIndex - 1] = sqrt(1f - sim * sim)
        }
        val query = vector(1f, 608)
        val head = vector(1f, 384)
        for (species in listOf(PetSpecies.DOG, PetSpecies.CAT)) {
            val pet = ClusterCandidate("pet", vector(0.81f, 608), 2, entityKind = species.entityKind,
                petHeadCentroid = if (species == PetSpecies.CAT) vector(0.87f, 384) else null)
            fun match(c: ClusterCandidate) = PetRecognitionEngine.findBestMatchingPetCluster(
                species, query, listOf(c), context = FaceClusteringEngine.PhotoMatchContext(petHeadEmbedding = head)
            )
            assertNull(match(pet))
            assertEquals("pet", match(pet.copy(isNamed = true))?.personId)
            assertEquals("pet", match(pet.copy(petHeadCentroid = head))?.personId)
            assertNull(match(pet.copy(petHeadCentroid = head, negativePrototypes = listOf(query))))
        }
    }

    @Test
    fun petBetweenTwoViewsNeedsBothAndAStrongCore() {
        val dim = PetRecognitionEngine.PET_HYBRID_EMBEDDING_DIM
        fun view(sim: Float, axis: Int) = FloatArray(dim).apply {
            val offset = PetRecognitionEngine.PET_EMBEDDING_DIM
            this[offset] = sim
            this[offset + axis] = sqrt(1f - sim * sim)
        }
        for (species in listOf(PetSpecies.CAT, PetSpecies.DOG)) {
            val score = PetRecognitionEngine.clusterThresholdFor(dim, species) - 0.012f
            val views = listOf(view(score, 1), view(score, 2))
            val pet = ClusterCandidate("pet", FaceClusteringEngine.averageNormalizedEmbeddings(views), 4,
                entityKind = species.entityKind, prototypes = views.map { FacePrototype(it, sampleCount = 2) })
            fun match(c: ClusterCandidate) =
                PetRecognitionEngine.findBestMatchingPetCluster(species, view(1f, 1), listOf(c))
            assertEquals("pet", match(pet)?.personId)
            assertNull(match(pet.copy(prototypes = pet.prototypes.take(1))))
            assertNull(match(pet.copy(prototypes = List(2) { pet.prototypes.first() })))
            assertNull(match(pet.copy(centroid = view(score, 3))))
            assertNull(match(pet.copy(negativePrototypes = listOf(view(1f, 1)))))
        }
    }

    @Test
    fun backgroundPullsRespectStrictFloorExclusionsAndRareProfiles() {
        val rivals = List(40) { index ->
            ClusterCandidate("other$index", FloatArray(512).apply { this[index + 2] = 1f }, 20)
        }
        val person = ClusterCandidate("rare", face(), 4)
        val unlinked = RetroactiveFaceCandidate("b", "photo", "", face(0.85f), 0.8f)
        fun pulls(target: ClusterCandidate, f: RetroactiveFaceCandidate) =
            FaceClusteringEngine.findRetroactiveFacesForAnchorsBatch(rivals + target, rivals + target, listOf(f))
        assertEquals("rare", pulls(person, unlinked).keys.single())
        assertTrue(pulls(person.copy(excludedPhotoIds = setOf("photo")), unlinked).isEmpty())
        assertTrue(pulls(person, unlinked.copy(embedding = face(0.49f))).isEmpty())
    }

    @Test
    fun refinementRespectsWholeSourceHistoryAndSamePhotoCompetition() {
        val anchor = ClusterCandidate("main", face(), 9, photoIds = setOf("together"), memoryId = "m1")
        val fragment = ClusterCandidate("split", face(), 2, memoryId = "m2")
        val one = RetroactiveFaceCandidate("f1", "solo", "split", face(0.91f), 0.8f)
        fun refine(source: ClusterCandidate, faces: List<RetroactiveFaceCandidate> = listOf(one),
                   rejected: Set<String> = emptySet()) =
            FaceClusteringEngine.refineUnconfirmedFaceAssignments(listOf(anchor), faces,
                rejectedPairs = rejected, allClusters = listOf(anchor, source))
        assertEquals(1, refine(fragment).size)
        assertTrue(refine(fragment.copy(photoIds = setOf("solo", "together"))).isEmpty())
        assertTrue(refine(fragment.copy(isFavorite = true)).isEmpty())
        assertTrue(refine(fragment.copy(isUserMerged = true)).isEmpty())
        assertTrue(refine(fragment, rejected = setOf(FaceClusteringEngine.canonicalPairKey("m1", "m2"))).isEmpty())
        assertTrue(refine(fragment, listOf(one, one.copy(faceId = "f2", sourcePersonId = "other"))).isEmpty())
    }

    @Test
    fun fragmentedHouseholdDogDoesNotPolluteItsOwnBackgroundDensity() {
        // 1 household dog fragmented into 8 clusters (s ~ 0.78) + 8 unrelated park dogs (s ~ 0.30) = 16 clusters.
        // Without the >=25% gallery-share split exclusion, the household dog's own splits inflate density to ~0.58.
        val profiles = List(16) { i ->
            ClusterCandidate("dog-$i", FloatArray(608), 1, entityKind = PetSpecies.DOG.entityKind)
        }
        val ranks = DogProfileMetric.Neighbours(profiles, DogProfileMetric.GraphCache())
        for (i in 0 until 16) for (j in i + 1 until 16) {
            val score = when {
                i < 8 && j < 8 -> if (i == 0 && j == 1) 0.84f else 0.77f
                else -> 0.30f
            }
            ranks.record(i, j, score, isEligible = true)
        }
        ranks.rank()
        // Only 8 non-split background neighbours exist (< 9), so Neighbours cleanly abstains
        // instead of manufacturing a polluted density veto against household dog merges.
        assertTrue(!ranks.hasEvidence(0, 1))

        // With 12 park dogs + 8 household fragments (= 20 clusters), 12 true background neighbours exist;
        // excluding the household dog's own fragments keeps density at ~0.30 and supports the best merge.
        val bigProfiles = List(20) { i ->
            ClusterCandidate("dog-$i", FloatArray(608), 1, entityKind = PetSpecies.DOG.entityKind)
        }
        val bigRanks = DogProfileMetric.Neighbours(bigProfiles, DogProfileMetric.GraphCache())
        for (i in 0 until 20) for (j in i + 1 until 20) {
            val score = when {
                i < 8 && j < 8 -> if (i == 0 && j == 1) 0.86f else 0.76f
                else -> 0.30f
            }
            bigRanks.record(i, j, score, isEligible = true)
        }
        bigRanks.rank()
        assertTrue(bigRanks.hasEvidence(0, 1))
        assertTrue(bigRanks.supports(0, 1))
    }

    @Test
    fun realMultiPoseCatWithCoatAndStrongHeadMergesWithoutSyntheticHeadThreshold() {
        val dim = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
        val breed = PetRecognitionEngine.PET_BREED_SLOTS
        val coat = PetRecognitionEngine.PET_COAT_SLOTS
        val spatial = PetRecognitionEngine.PET_SPATIAL_SLOTS
        val vis = PetRecognitionEngine.PET_EMBEDDING_DIM
        fun catVec(visSim: Float, spatialSim: Float, axis: Int): FloatArray {
            val v = FloatArray(dim)
            // Identical coat slice (coatSim = 1.0), pose-shifted spatial slice (~0.68 < 0.78),
            // and realistic cross-photo visual body sim (~0.81 < autoTh + 0.09 = 0.875).
            v[breed] = 0.25f
            v[breed + coat] = 0.25f * spatialSim
            v[breed + coat + axis] = 0.25f * sqrt(1f - spatialSim * spatialSim)
            v[vis] = 0.90f * visSim
            v[vis + axis] = 0.90f * sqrt(1f - visSim * visSim)
            return FaceClusteringEngine.l2Normalize(v)
        }
        fun headVec(sim: Float, axis: Int): FloatArray = FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS).apply {
            this[0] = sim
            this[axis] = sqrt(1f - sim * sim)
        }
        val vecA = catVec(1f, 1f, 1)
        val vecB = catVec(0.82f, 0.68f, 2)
        val headA = headVec(1f, 1)
        val headB = headVec(0.88f, 2) // Realistic real-photo strong head (< 0.94, >= 0.86)
        val catA = ClusterCandidate(
            "catA", vecA, 4, entityKind = PetSpecies.CAT.entityKind,
            photoIds = setOf("a1", "a2", "a3", "a4"),
            exemplarEmbeddings = List(4) { vecA },
            petHeadCentroid = headA, petHeadPrototypes = listOf(headA)
        )
        val catB = ClusterCandidate(
            "catB", vecB, 3, entityKind = PetSpecies.CAT.entityKind,
            photoIds = setOf("b1", "b2", "b3"),
            exemplarEmbeddings = List(3) { vecB },
            petHeadCentroid = headB, petHeadPrototypes = listOf(headB)
        )
        assertEquals(1, FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(catA, catB)).size)
        // Without coat agreement, the strict guard still blocks merging two established lookalike cats.
        val diffCoatB = vecB.copyOf().apply { this[breed] = 0f; this[breed + 1] = 0.25f }
        assertTrue(
            FaceClusteringEngine.findGlobalGraphConsolidationGroups(
                listOf(catA, catB.copy(centroid = diffCoatB, exemplarEmbeddings = List(3) { diffCoatB }))
            ).isEmpty()
        )
    }

    @Test
    fun fullBodyLandscapeSubjectsSurviveCrowdCheckAndRouteContradictionsToQwen() {
        // 5 full-body standing athletes in a landscape shot (small face width ~0.03-0.048, tall body 0.52-0.91)
        // plus 2 distant spectators (tiny face, low saliency & depth): athletes stay PRIMARY, spectators stay BYSTANDER.
        val athletes = (0 until 5).map { i ->
            val x = 0.14f + i * 0.16f
            FaceClusteringEngine.FaceSalienceInput(
                index = i,
                box = FaceBox(x, 0.16f, x + 0.036f, 0.22f),
                sharpnessScore = 12f,
                edgeAcuityScore = 26f,
                rawFeatureNorm = 23f,
                matchedPersonHeight = 0.65f,
                absEulerY = if (i % 2 == 0) 20f else 55f,
                aiSubjectSaliency = 0.84f,
                aiDepthScore = 0.62f,
                scenePersonCount = 7,
                yoloPersonScore = 0.93f
            )
        }
        val bystanders = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 5, box = FaceBox(0.30f, 0.17f, 0.312f, 0.19f),
                sharpnessScore = 8f, matchedPersonHeight = 0.25f, aiSubjectSaliency = 0.01f,
                aiDepthScore = 0.07f, scenePersonCount = 7, yoloPersonScore = 0.90f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 6, box = FaceBox(0.39f, 0.18f, 0.402f, 0.20f),
                sharpnessScore = 9f, matchedPersonHeight = 0.26f, aiSubjectSaliency = 0.01f,
                aiDepthScore = 0.06f, scenePersonCount = 7, yoloPersonScore = 0.90f
            )
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(athletes + bystanders)
        athletes.forEach { a ->
            assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, decisions.getValue(a.index).tier)
        }
        bystanders.forEach { b ->
            assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, decisions.getValue(b.index).tier)
        }

        // Single dead-center full-body hero in front of a dense crowd stays PRIMARY while crowd stays BYSTANDER.
        val hero = FaceClusteringEngine.FaceSalienceInput(
            index = 0, box = FaceBox(0.50f, 0.30f, 0.547f, 0.37f),
            sharpnessScore = 11f, rawFeatureNorm = 26f, matchedPersonHeight = 0.73f,
            absEulerY = 27f, aiSubjectSaliency = 0.99f, aiDepthScore = 0.87f,
            scenePersonCount = 14, yoloPersonScore = 0.95f
        )
        val crowd = (1..8).map { i ->
            val x = 0.06f + (i - 1) * 0.10f
            FaceClusteringEngine.FaceSalienceInput(
                index = i, box = FaceBox(x, 0.32f, x + 0.018f, 0.36f),
                sharpnessScore = 14f, matchedPersonHeight = 0.24f, aiSubjectSaliency = 0.0f,
                aiDepthScore = 0.24f, scenePersonCount = 14, yoloPersonScore = 0.77f
            )
        }
        val crowdDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(hero) + crowd)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, crowdDecisions.getValue(0).tier)
        crowd.forEach { c ->
            assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, crowdDecisions.getValue(c.index).tier)
        }

        // Symmetric Qwen gate contradiction: Pass-1 distantBystander with high saliency + tall body + depth routes UNCERTAIN.
        assertEquals(
            QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN,
            QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = false, isPosedGroup = false, isDistantBystander = true,
                relW = 0.035f, aiSaliency = 0.71f, aiDepth = 0.44f,
                sharpness = 12f, matchedPersonHeight = 0.69f, hasNoFg = false, posterCue = false
            )
        )
    }

    @Test
    fun adaFace101BorderlineConsolidationBandRespectsModelDelta() {
        val anchor = ClusterCandidate(
            "a", face(1f), 4, photoIds = setOf("p1", "p2", "p3", "p4"),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val frag = ClusterCandidate(
            "b", face(0.36f), 1, photoIds = setOf("p5"),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        // AdaFace IR101 adult delta is -0.02, so 0.36 enters the [0.35, 0.475) verifier candidate band,
        // whereas legacy GlintR100 (version 0, floor 0.37) excludes 0.36.
        assertEquals(1, FaceClusteringEngine.findAdaFaceConsolidationCandidates(listOf(anchor, frag)).size)
        assertTrue(
            FaceClusteringEngine.findAdaFaceConsolidationCandidates(
                listOf(anchor.copy(embeddingModelVersion = 0), frag.copy(embeddingModelVersion = 0))
            ).isEmpty()
        )
    }

    private fun unitAxis(dim: Int, axis: Int, sim: Float = 1f, altAxis: Int = (axis + 1) % dim): FloatArray =
        FloatArray(dim).apply {
            this[axis] = sim
            if (sim < 1f) this[altAxis] = sqrt((1f - sim * sim).coerceAtLeast(0f))
        }

    @Test
    fun fullBodyAndHeadShouldersCropHelpersRespectPersonBoxAndAspectCap() {
        // Tall YOLO person box (200x800 in 1000x1000) caps H:W at 2.65:1 anchored at top.
        val tallPerson = FaceBox(0.40f, 0.10f, 0.60f, 0.90f)
        val fullCrop = PersonBodyReIdEngine.computeFullBodyCropRect(
            imgW = 1000, imgH = 1000, personBox = tallPerson,
            faceLeftPx = 460f, faceTopPx = 120f, faceRightPx = 540f, faceBottomPx = 200f
        )
        assertTrue(fullCrop != null)
        assertTrue("Full-body crop must cover person width (~216px)", fullCrop!!.width in 205..225)
        assertTrue("Full-body crop must respect 2.65:1 H:W cap", fullCrop.height <= (fullCrop.width * 2.7f).toInt())
        assertTrue("Full-body crop must anchor at top of person", fullCrop.top <= 100)

        // Fallback without personBox uses face-relative torso patch below chin.
        val fallbackCrop = PersonBodyReIdEngine.computeFullBodyCropRect(
            imgW = 1000, imgH = 1000, personBox = null,
            faceLeftPx = 450f, faceTopPx = 150f, faceRightPx = 550f, faceBottomPx = 250f
        )
        assertTrue(fallbackCrop != null && fallbackCrop.top >= 250 && fallbackCrop.height >= 180)

        // Head-and-shoulders framing (~1.8x face box) captures hair above and shoulders below.
        val hsCrop = PersonBodyReIdEngine.computeHeadAndShouldersCropRect(
            imgW = 1000, imgH = 1000,
            faceLeftPx = 450f, faceTopPx = 200f, faceRightPx = 550f, faceBottomPx = 300f
        )
        assertTrue(hsCrop != null)
        assertTrue(hsCrop!!.top < 200 && hsCrop.bottom > 340 && hsCrop.left < 420 && hsCrop.right > 580)
    }

    @Test
    fun osn2HeadShouldersCodecRoundTripsAndBoostsCrossDayMatchWithoutTwins() {
        val osnetA = unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 3)
        val hsvA = unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 2)
        val headA = unitAxis(FaceClusteringEngine.HEAD_SHOULDERS_DIM, 5)
        val headNear = unitAxis(FaceClusteringEngine.HEAD_SHOULDERS_DIM, 5, sim = 0.88f, altAxis = 6)
        val osnetDifferentDay = unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 20)
        val hsvDifferentDay = unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 10)

        val osn2 = FaceClusteringEngine.combineOsnetHsvAndHeadDescriptor(osnetA, hsvA, headA)
        assertEquals(FaceClusteringEngine.OSNET_HEAD_COMBINED_DIM, osn2.size)
        val blob = FaceClusteringEngine.encodeTorsoDescriptor(osn2)
        assertEquals(4 + FaceClusteringEngine.OSNET_HEAD_COMBINED_DIM, blob.size)
        val decoded = FaceClusteringEngine.decodeTorsoDescriptor(blob)!!
        assertEquals(FaceClusteringEngine.OSNET_HEAD_COMBINED_DIM, decoded.size)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(osn2, decoded) > 0.99f)
        assertTrue(FaceClusteringEngine.computeHsvTorsoSimilarity(osn2, decoded) > 0.99f)
        assertTrue(FaceClusteringEngine.computeHeadAndShouldersSimilarity(osn2, decoded) > 0.99f)

        // Cross-format compatibility: OSN2 compares against OSN1 via 512-d OSNet slice!
        val osn1 = FaceClusteringEngine.combineOsnetAndHsvTorso(osnetA, hsvDifferentDay)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decoded, osn1) > 0.99f)

        // 5 days later: outfit changed completely, face under sunglasses is 0.435 (below 0.46),
        // but head-and-shoulders (hair/glasses) matches at 0.88 -> rescues match!
        val dayMs = 86_400_000L
        val t0 = 1_700_000_000_000L
        val queryOsn2 = FaceClusteringEngine.combineOsnetHsvAndHeadDescriptor(osnetDifferentDay, hsvDifferentDay, headNear)
        val alice = ClusterCandidate(
            personId = "alice", centroid = face(1f), sampleCount = 4, isNamed = true,
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, torsoDescriptor = decoded))
        )
        val matched = FaceClusteringEngine.findBestMatchingCluster(
            embedding = face(0.435f),
            candidates = listOf(alice),
            photoEpochMs = t0 + 5L * dayMs,
            context = PhotoMatchContext(photoEpochMs = t0 + 5L * dayMs, torsoDescriptor = queryOsn2)
        )
        assertEquals("alice", matched?.personId)

        // Twin/lookalike head guard: if a 2nd distinct person shares the same head-and-shoulders
        // within 14 days, ambiguity guard suppresses the multi-day head bonus!
        val twin = ClusterCandidate(
            personId = "twin", centroid = unitAxis(512, 10), sampleCount = 4, isNamed = true,
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0 + dayMs, torsoDescriptor = decoded))
        )
        assertTrue(
            FaceClusteringEngine.isMultiDayHeadAmbiguousAcrossPeople(
                queryOsn2, PhotoMatchContext(photoEpochMs = t0 + 5L * dayMs, torsoDescriptor = queryOsn2), listOf(alice, twin)
            )
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = face(0.435f),
                candidates = listOf(alice, twin),
                photoEpochMs = t0 + 5L * dayMs,
                context = PhotoMatchContext(photoEpochMs = t0 + 5L * dayMs, torsoDescriptor = queryOsn2)
            )
        )
    }

    @Test
    fun globalGraphUniformGuardBlocksMatchingJerseyFalseMerges() {
        val t0 = 1_700_000_000_000L
        val jersey = FaceClusteringEngine.combineOsnetAndHsvTorso(
            unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 4),
            unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 1)
        )
        val faceA = unitAxis(512, 0)
        val faceB = unitAxis(512, 0, sim = 0.425f, altAxis = 1) // below pure-face graph borderline (0.435), needs OSNet boost!
        val faceC = unitAxis(512, 12) // distinct 3rd teammate in the exact same jersey!
        val playerA = ClusterCandidate(
            personId = "pA", centroid = faceA, sampleCount = 3,
            photoIds = setOf("img1", "img2", "img3"),
            exemplarEmbeddings = List(3) { faceA },
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "game", torsoDescriptor = jersey))
        )
        val playerB = ClusterCandidate(
            personId = "pB", centroid = faceB, sampleCount = 2,
            photoIds = setOf("img4", "img5"),
            exemplarEmbeddings = List(2) { faceB },
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0 + 600_000L, albumId = "game", torsoDescriptor = jersey))
        )
        val playerC = ClusterCandidate(
            personId = "pC", centroid = faceC, sampleCount = 3,
            photoIds = setOf("img1", "img6", "img7"), // co-occurs with pA AND has orthogonal face
            cannotLinkPersonIds = setOf("pA"),
            exemplarEmbeddings = List(3) { faceC },
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0 + 300_000L, albumId = "game", torsoDescriptor = jersey))
        )
        // Unique outfit (2 clusters only): same-outing OSNet rescues borderline 0.44 split.
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(playerA, playerB)).size)
        // Team jersey worn by distinct 3rd teammate C: uniform guard blocks outfit-boosted merge!
        assertTrue(FaceClusteringEngine.isClusterPairOutfitAmbiguousInOuting(playerA, playerB, listOf(playerA, playerB, playerC)))
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(playerA, playerB, playerC)).isEmpty())
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(playerA, playerB, playerC)).isEmpty())

        // A 3rd split fragment of the SAME person (sim 0.46, non-co-occurring) must NOT trigger false uniform block!
        val fragA3 = ClusterCandidate(
            personId = "pA3", centroid = unitAxis(512, 0, sim = 0.46f, altAxis = 2), sampleCount = 1,
            photoIds = setOf("img9"),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0 + 900_000L, albumId = "game", torsoDescriptor = jersey))
        )
        assertTrue(!FaceClusteringEngine.isClusterPairOutfitAmbiguousInOuting(playerA, playerB, listOf(playerA, playerB, fragA3)))
    }

    @Test
    fun rapidBurstSpatialAndDHashTrackingRescuesBlinkWithoutStealingNeighbor() {
        val t0 = 1_700_000_000_000L
        val baseHash = 0x55AA_33CC_0F0F_1234L
        val nearHash = baseHash xor 0x0000_0000_0000_000FL // Hamming distance 4
        val diffSceneHash = baseHash xor 0xFFFF_FFFFL // Hamming distance 32
        val boxA = FaceBox(0.30f, 0.25f, 0.42f, 0.41f)
        val boxSlightShift = FaceBox(0.31f, 0.26f, 0.43f, 0.42f)
        val boxFar = FaceBox(0.72f, 0.25f, 0.84f, 0.41f)

        val person = ClusterCandidate(
            personId = "alice", centroid = face(1f), sampleCount = 3, isNamed = true,
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, faceBox = boxA, dHash64 = baseHash))
        )
        // 6 seconds later, same framing (dHash=4), overlapping face box -> rescues 0.405 blink!
        val matched = FaceClusteringEngine.findBestMatchingCluster(
            embedding = face(0.405f),
            candidates = listOf(person),
            photoEpochMs = t0 + 6_000L,
            context = PhotoMatchContext(photoEpochMs = t0 + 6_000L, faceBox = boxSlightShift, dHash64 = nearHash)
        )
        assertEquals("alice", matched?.personId)

        // Different scene (dHash=32), far face box, or >45s later must NOT get burst spatial bonus!
        assertEquals(
            0f,
            FaceClusteringEngine.computeBurstSpatialBonus(
                FaceClusteringEngine.FaceAgeBand.STANDARD, FaceClusteringEngine.FaceAgeBand.STANDARD,
                PhotoMatchContext(photoEpochMs = t0 + 6_000L, faceBox = boxSlightShift, dHash64 = diffSceneHash),
                person, rawVisualSimilarity = 0.405f, arcFace512 = true
            ),
            1e-5f
        )
        assertEquals(
            0f,
            FaceClusteringEngine.computeBurstSpatialBonus(
                FaceClusteringEngine.FaceAgeBand.STANDARD, FaceClusteringEngine.FaceAgeBand.STANDARD,
                PhotoMatchContext(photoEpochMs = t0 + 6_000L, faceBox = boxFar, dHash64 = nearHash),
                person, rawVisualSimilarity = 0.405f, arcFace512 = true
            ),
            1e-5f
        )
        assertEquals(
            0f,
            FaceClusteringEngine.computeBurstSpatialBonus(
                FaceClusteringEngine.FaceAgeBand.STANDARD, FaceClusteringEngine.FaceAgeBand.STANDARD,
                PhotoMatchContext(photoEpochMs = t0 + 90_000L, faceBox = boxSlightShift, dHash64 = nearHash),
                person, rawVisualSimilarity = 0.405f, arcFace512 = true
            ),
            1e-5f
        )
    }

    @Test
    fun outingCliqueProcessOfEliminationResolvesSoleMissingCompanion() {
        val t0 = 1_700_000_000_000L
        val momVec = unitAxis(512, 0)
        val dadVec = unitAxis(512, 5)
        val bobVec = unitAxis(512, 10)
        val bobTurned = unitAxis(512, 10, sim = 0.425f, altAxis = 11) // below 0.46 threshold alone
        val strangerVec = unitAxis(512, 10, sim = 0.25f, altAxis = 12) // below 0.35 clique visual floor

        val mom = ClusterCandidate(
            personId = "mom", centroid = momVec, sampleCount = 5, isNamed = true,
            companionAdultCounts = mapOf("dad" to 4, "bob" to 2),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "dinner"))
        )
        val dad = ClusterCandidate(
            personId = "dad", centroid = dadVec, sampleCount = 5, isNamed = true,
            companionAdultCounts = mapOf("mom" to 4, "bob" to 2),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "dinner"))
        )
        val bob = ClusterCandidate(
            personId = "bob", centroid = bobVec, sampleCount = 3, isNamed = true,
            companionAdultCounts = mapOf("mom" to 2, "dad" to 2),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "dinner"))
        )
        val dinnerTime = t0 + 10L * 60_000L
        val ctx = PhotoMatchContext(photoEpochMs = dinnerTime, albumId = "dinner")

        // Wave 1 locks Mom & Dad; Wave 2 resolves sole missing outing companion Bob at 0.425!
        val result = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                PhotoFaceForAssignment(0, momVec, 0.9f, photoEpochMs = dinnerTime, context = ctx),
                PhotoFaceForAssignment(1, dadVec, 0.9f, photoEpochMs = dinnerTime, context = ctx),
                PhotoFaceForAssignment(2, bobTurned, 0.7f, photoEpochMs = dinnerTime, context = ctx)
            ),
            candidates = listOf(mom, dad, bob)
        )
        assertEquals("mom", result[0]?.personId)
        assertEquals("dad", result[1]?.personId)
        assertEquals("bob", result[2]?.personId)

        // Stranger at 0.25 must NEVER be falsely assigned to Bob by elimination!
        val strangerResult = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                PhotoFaceForAssignment(0, momVec, 0.9f, photoEpochMs = dinnerTime, context = ctx),
                PhotoFaceForAssignment(1, dadVec, 0.9f, photoEpochMs = dinnerTime, context = ctx),
                PhotoFaceForAssignment(2, strangerVec, 0.7f, photoEpochMs = dinnerTime, context = ctx)
            ),
            candidates = listOf(mom, dad, bob)
        )
        assertNull(strangerResult[2])

        // If a 2nd missing outing clique member is ALSO visually plausible (>= 0.24 to bobTurned,
        // without being an exact match), elimination refuses!
        val daveVec = FloatArray(512).apply {
            for (k in indices) this[k] = 0.34f * bobTurned[k]
            this[13] = sqrt(1f - 0.34f * 0.34f)
        }
        val dave = ClusterCandidate(
            personId = "dave", centroid = daveVec, sampleCount = 3, isNamed = true,
            companionAdultCounts = mapOf("mom" to 2, "dad" to 2),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "dinner"))
        )
        val ambiguousClique = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                PhotoFaceForAssignment(0, momVec, 0.9f, photoEpochMs = dinnerTime, context = ctx),
                PhotoFaceForAssignment(1, dadVec, 0.9f, photoEpochMs = dinnerTime, context = ctx),
                PhotoFaceForAssignment(2, bobTurned, 0.7f, photoEpochMs = dinnerTime, context = ctx)
            ),
            candidates = listOf(mom, dad, bob, dave)
        )
        assertNull(ambiguousClique[2])
    }

    @Test
    fun petOwnerCoOccurrenceHelpsAdultWithoutEverBridgingYouthSiblings() {
        val adult = PersonClusterEntity("adult_1", name = "Alex", centroidBlob = ByteArray(4), sampleCount = 5, updatedAtEpochMs = 1L)
        val childA = PersonClusterEntity("kid_a", name = "Leo", centroidBlob = ByteArray(4), sampleCount = 5, updatedAtEpochMs = 1L, ageBand = PersonClusterEntity.AGE_YOUNG_CHILD)
        val dogMax = PersonClusterEntity("dog_max", name = "Max", centroidBlob = ByteArray(4), sampleCount = 4, updatedAtEpochMs = 1L, entityKind = PersonClusterEntity.KIND_PET_DOG)
        val strayDog = PersonClusterEntity("dog_stray", name = "", centroidBlob = ByteArray(4), sampleCount = 1, updatedAtEpochMs = 1L, entityKind = PersonClusterEntity.KIND_PET_DOG)

        val lightFaces = listOf(
            LightFaceRow("f1", "p1", "adult_1", 0.9f, null),
            LightFaceRow("f2", "p1", "dog_max", 0.9f, null),
            LightFaceRow("f3", "p2", "adult_1", 0.9f, null),
            LightFaceRow("f4", "p2", "dog_max", 0.9f, null),
            LightFaceRow("f5", "p3", "kid_a", 0.9f, null),
            LightFaceRow("f6", "p3", "dog_max", 0.9f, null),
            LightFaceRow("f7", "p4", "adult_1", 0.9f, null),
            LightFaceRow("f8", "p4", "dog_stray", 0.9f, null)
        )
        val petCounts = SmartRecognitionManager.computeCompanionPetCountsByPersonId(
            listOf(adult, childA, dogMax, strayDog), lightFaces
        )
        assertEquals(2, petCounts["adult_1"]?.get("dog_max"))
        assertNull("Unestablished 1-photo stray pet must not enter companionPetCounts", petCounts["adult_1"]?.get("dog_stray"))
        assertNull("Youth clusters must NEVER receive companionPetCounts (protects siblings!)", petCounts["kid_a"])

        // Online bonus: adult walking own dog gets +0.025f; youth NEVER gets pet-owner bonus!
        val adultCand = ClusterCandidate(
            "adult_1", face(1f), 5, isNamed = true, companionPetCounts = mapOf("dog_max" to 3)
        )
        val adultBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            FaceClusteringEngine.FaceAgeBand.STANDARD, FaceClusteringEngine.FaceAgeBand.STANDARD,
            PhotoMatchContext(coOccurringPetIds = setOf("dog_max")), adultCand, rawVisualSimilarity = 0.42f, embeddingDim = 512
        )
        assertEquals(FaceClusteringEngine.MAX_PET_OWNER_BONUS, adultBonus, 1e-4f)

        val childCand = ClusterCandidate(
            "kid_a", face(1f), 5, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            companionPetCounts = mapOf("dog_max" to 5)
        )
        val childBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            PhotoMatchContext(coOccurringPetIds = setOf("dog_max")), childCand, rawVisualSimilarity = 0.54f, embeddingDim = 512
        )
        assertEquals(0f, childBonus, 1e-5f)
    }

    @Test
    fun chronologicalBoundaryBridgingConnectsGrowthSplitsWhileProtectingSameEraSiblings() {
        val day = 86_400_000L
        val t2021 = 1_609_459_200_000L
        val vEarly = unitAxis(512, 0)
        val vBoundaryA = unitAxis(512, 1)
        val vBoundaryB = unitAxis(512, 1, sim = 0.50f, altAxis = 2)
        val vLate = unitAxis(512, 3)

        // Leo 2021-2022 (overall centroid skewed to early baby era, late boundary proto at Dec 2022)
        val leoEarly = ClusterCandidate(
            personId = "leo_2021", centroid = vEarly, sampleCount = 4, isNamed = true,
            photoIds = setOf("e1", "e2", "e3", "e4"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t2021, maxPhotoEpochMs = t2021 + 365L * day,
            prototypes = listOf(
                FacePrototype(vEarly, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t2021, t2021 + 60L * day, 3),
                FacePrototype(vBoundaryA, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t2021 + 330L * day, t2021 + 365L * day, 2)
            ),
            companionAdultCounts = mapOf("mom" to 4, "dad" to 4)
        )
        // Leo 2023-2024 (starts 7 months after Dec 2022 -> early boundary proto matches Dec 2022!)
        val leoLater = ClusterCandidate(
            personId = "leo_2023", centroid = vLate, sampleCount = 4, isNamed = false,
            photoIds = setOf("l1", "l2", "l3", "l4"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t2021 + 575L * day, maxPhotoEpochMs = t2021 + 900L * day,
            prototypes = listOf(
                FacePrototype(vBoundaryB, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t2021 + 575L * day, t2021 + 610L * day, 2),
                FacePrototype(vLate, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t2021 + 850L * day, t2021 + 900L * day, 3)
            ),
            companionAdultCounts = mapOf("mom" to 4, "dad" to 4)
        )
        val bridge = FaceClusteringEngine.bestChronologicalBoundarySimilarity(leoEarly, leoLater)
        assertTrue(bridge != null)
        assertEquals(0.50f, bridge!!.boundarySimilarity, 0.01f)
        assertEquals("leo_2021", bridge.olderPersonId)

        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(leoEarly, leoLater))
        assertEquals(1, suggestions.size)
        assertEquals(FaceClusteringEngine.MergeSuggestionReason.AGE_PROGRESSION_BRIDGE, suggestions.single().reason)

        // Same-era overlapping siblings OR co-occurring clusters OR reversed age progression return null!
        val sameEraSib = leoLater.copy(
            personId = "sib", minPhotoEpochMs = t2021 + 10L * day, maxPhotoEpochMs = t2021 + 350L * day
        )
        assertNull(FaceClusteringEngine.bestChronologicalBoundarySimilarity(leoEarly, sameEraSib))
        assertNull(FaceClusteringEngine.bestChronologicalBoundarySimilarity(leoEarly, leoLater.copy(photoIds = setOf("e1"))))
        assertNull(
            FaceClusteringEngine.bestChronologicalBoundarySimilarity(
                leoEarly.copy(ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD),
                leoLater
            )
        )
    }

    @Test
    fun noFaceBodyLinkingMatchesUniqueOutingPersonAndRejectsUniformsAndCrossDay() {
        val t0 = 1_700_000_000_000L
        val outfitAlice = FaceClusteringEngine.combineOsnetAndHsvTorso(
            unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 2),
            unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 3)
        )
        val outfitAliceBack = FaceClusteringEngine.combineOsnetAndHsvTorso(
            unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 2, sim = 0.88f, altAxis = 3),
            unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 3, sim = 0.86f, altAxis = 4)
        )
        val outfitBob = FaceClusteringEngine.combineOsnetAndHsvTorso(
            unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 15),
            unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 12)
        )
        val outfitBobBack = FaceClusteringEngine.combineOsnetAndHsvTorso(
            unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 15, sim = 0.87f, altAxis = 16),
            unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 12, sim = 0.85f, altAxis = 13)
        )
        val alice = ClusterCandidate(
            personId = "alice", centroid = unitAxis(512, 0), sampleCount = 4, isNamed = true,
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "beach", torsoDescriptor = outfitAlice))
        )
        val bob = ClusterCandidate(
            personId = "bob", centroid = unitAxis(512, 1), sampleCount = 4, isNamed = true,
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "beach", torsoDescriptor = outfitBob))
        )
        val obsAlice = FaceClusteringEngine.UnmatchedBodyObservation(0, FaceBox(0.2f, 0.2f, 0.45f, 0.9f), outfitAliceBack)
        val obsBob = FaceClusteringEngine.UnmatchedBodyObservation(1, FaceBox(0.6f, 0.2f, 0.85f, 0.9f), outfitBobBack)

        // 1. Two turned-away people at sunset 10 minutes later link 1-to-1 cleanly!
        val matched = FaceClusteringEngine.matchUnmatchedBodiesToOutingPeople(
            bodies = listOf(obsAlice, obsBob),
            photoEpochMs = t0 + 10L * 60_000L,
            candidates = listOf(alice, bob),
            albumId = "beach"
        )
        assertEquals(2, matched.size)
        assertEquals("alice", matched.first { it.bodyIndex == 0 }.personId)
        assertEquals("bob", matched.first { it.bodyIndex == 1 }.personId)

        // 2. Different day (24h later): MUST refuse!
        assertTrue(
            FaceClusteringEngine.matchUnmatchedBodiesToOutingPeople(
                bodies = listOf(obsAlice),
                photoEpochMs = t0 + 24L * 3_600_000L,
                candidates = listOf(alice, bob),
                albumId = "beach"
            ).isEmpty()
        )

        // 3. Matching outfits in the outing (Bob wearing Alice's jacket): MUST refuse!
        val bobSameJacket = bob.copy(
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, albumId = "beach", torsoDescriptor = outfitAlice))
        )
        assertTrue(
            FaceClusteringEngine.matchUnmatchedBodiesToOutingPeople(
                bodies = listOf(obsAlice),
                photoEpochMs = t0 + 10L * 60_000L,
                candidates = listOf(alice, bobSameJacket),
                albumId = "beach"
            ).isEmpty()
        )

        // 4. Person already facing camera in THIS photo: never double-linked!
        assertTrue(
            FaceClusteringEngine.matchUnmatchedBodiesToOutingPeople(
                bodies = listOf(obsAlice),
                photoEpochMs = t0 + 10L * 60_000L,
                candidates = listOf(alice, bob),
                albumId = "beach",
                alreadyUsedPersonIds = setOf("alice")
            ).isEmpty()
        )

        // 5. Wrong HSV color despite high OSNet: MUST refuse!
        val wrongHsv = FaceClusteringEngine.combineOsnetAndHsvTorso(
            unitAxis(FaceClusteringEngine.OSNET_TORSO_DIM, 2, sim = 0.88f, altAxis = 3),
            unitAxis(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 20) // orthogonal HSV!
        )
        assertTrue(
            FaceClusteringEngine.matchUnmatchedBodiesToOutingPeople(
                bodies = listOf(obsAlice.copy(torsoDescriptor = wrongHsv)),
                photoEpochMs = t0 + 10L * 60_000L,
                candidates = listOf(alice, bob),
                albumId = "beach"
            ).isEmpty()
        )
    }

    @Test
    fun frontCameraSelfieOwnerPriorHelpsOwnerWithoutBiasingSharedDevicesOrFriends() {
        val owner = ClusterCandidate("owner", unitAxis(512, 0), sampleCount = 10, isNamed = true)
        val partner = ClusterCandidate("partner", unitAxis(512, 10), sampleCount = 10, isNamed = true)
        val child = ClusterCandidate(
            "child", unitAxis(512, 20), sampleCount = 10,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
        )

        // Personal phone (30 owner selfies vs 5 partner selfies -> 85.7%, 6x lead) identifies owner.
        val detectedOwner = FaceClusteringEngine.detectPrimarySelfieOwnerId(
            mapOf("owner" to 30, "partner" to 5), listOf(owner, partner, child)
        )
        assertEquals("owner", detectedOwner)

        // Shared family tablet (20 vs 18 -> 52.6%, < 2.5x lead) must return null!
        assertNull(
            FaceClusteringEngine.detectPrimarySelfieOwnerId(
                mapOf("owner" to 20, "partner" to 18), listOf(owner, partner)
            )
        )

        // Owner wearing sunglasses in front-camera selfie at 0.435 (below 0.46) matches owner!
        val ownerSunglasses = unitAxis(512, 0, sim = 0.435f, altAxis = 1)
        val selfieCtx = PhotoMatchContext(isFrontCameraSelfie = true, primarySelfieOwnerId = "owner")
        assertEquals(
            "owner",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = ownerSunglasses, candidates = listOf(owner, partner), context = selfieCtx
            )?.personId
        )
        // Partner borrowing phone matches partner, and stranger at 0.15 stays null!
        assertEquals(
            "partner",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = unitAxis(512, 10, sim = 0.72f, altAxis = 11),
                candidates = listOf(owner, partner), context = selfieCtx
            )?.personId
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = unitAxis(512, 0, sim = 0.15f, altAxis = 30),
                candidates = listOf(owner, partner), context = selfieCtx
            )
        )
        // Youth never receives selfie owner prior!
        assertEquals(
            0f,
            FaceClusteringEngine.computeContextSimilarityBonus(
                FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                PhotoMatchContext(isFrontCameraSelfie = true, primarySelfieOwnerId = "child"),
                child, rawVisualSimilarity = 0.54f, embeddingDim = 512
            ),
            1e-5f
        )
    }

    @Test
    fun recurringHomeLocationsRequireMultipleDaysAndProtectLookalikeHousemates() {
        val day = 86_400_000L
        val t0 = 1_700_000_000_000L
        val homeLat = 52.3702
        val homeLon = 4.8952
        val parisLat = 48.8584
        val parisLon = 2.2945

        val detected = FaceClusteringEngine.detectRecurringHomeLocations(
            mapOf(
                // 6 photos across 3 distinct days at home -> qualifies!
                "alice" to listOf(
                    Triple(homeLat, homeLon, t0),
                    Triple(homeLat + 0.0001, homeLon, t0),
                    Triple(homeLat, homeLon + 0.0001, t0 + day),
                    Triple(homeLat - 0.0001, homeLon, t0 + day),
                    Triple(homeLat, homeLon, t0 + 5L * day),
                    Triple(homeLat, homeLon, t0 + 10L * day),
                    // 8 photos on ONE single vacation day at Eiffel Tower -> MUST NOT qualify as home!
                    Triple(parisLat, parisLon, t0 + 20L * day),
                    Triple(parisLat, parisLon, t0 + 20L * day + 60_000L),
                    Triple(parisLat, parisLon, t0 + 20L * day + 120_000L),
                    Triple(parisLat, parisLon, t0 + 20L * day + 180_000L),
                    Triple(parisLat, parisLon, t0 + 20L * day + 240_000L),
                    Triple(parisLat, parisLon, t0 + 20L * day + 300_000L),
                    Triple(parisLat, parisLon, t0 + 20L * day + 360_000L),
                    Triple(parisLat, parisLon, t0 + 20L * day + 420_000L)
                )
            )
        )
        val anchors = detected["alice"].orEmpty()
        assertEquals(1, anchors.size)
        assertTrue(FaceClusteringEngine.gpsDistanceMeters(anchors[0].latitude, anchors[0].longitude, homeLat, homeLon) < 50.0)

        // Adult at home (rawSim 0.44, below 0.46) gets +0.024f home prior -> matches!
        val alice = ClusterCandidate("alice", unitAxis(512, 0), sampleCount = 6, isNamed = true, recurringLocations = anchors)
        val homeCtx = PhotoMatchContext(latitude = homeLat, longitude = homeLon)
        assertEquals(
            "alice",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = unitAxis(512, 0, sim = 0.44f, altAxis = 1), candidates = listOf(alice), context = homeCtx
            )?.personId
        )

        // Lookalike adult roommate/sibling living at the EXACT same home (>= 0.34 for both) suppresses home prior!
        val queryFace = unitAxis(512, 0, sim = 0.44f, altAxis = 1)
        val lookalikeVec = FloatArray(512).apply {
            for (k in indices) this[k] = 0.36f * queryFace[k]
            this[25] = sqrt(1f - 0.36f * 0.36f)
        }
        val roommate = ClusterCandidate("roommate", lookalikeVec, sampleCount = 6, isNamed = true, recurringLocations = anchors)
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = queryFace, candidates = listOf(alice, roommate), context = homeCtx
            )
        )

        // Youth child living at the same home NEVER gets home prior (protects siblings)!
        val kid = ClusterCandidate(
            "kid", unitAxis(512, 5), sampleCount = 6,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, recurringLocations = anchors
        )
        assertEquals(
            0f,
            FaceClusteringEngine.computeContextSimilarityBonus(
                FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                homeCtx, kid, rawVisualSimilarity = 0.54f, embeddingDim = 512
            ),
            1e-5f
        )
    }

    @Test
    fun petHomeVenueAndPetToPetCoOccurrenceRescueHomeShotsWhileGuardingLookalikePets() {
        val homeLat = 52.3702
        val homeLon = 4.8952
        val homeAnchor = FaceClusteringEngine.GeoAnchor(homeLat, homeLon, photoCount = 12, distinctDays = 6)

        val dim = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
        val breed = PetRecognitionEngine.PET_BREED_SLOTS
        val coat = PetRecognitionEngine.PET_COAT_SLOTS
        val visStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        fun dogVec(visCos: Float, altAxis: Int = 1, coatAxis: Int = 0): FloatArray = FloatArray(dim).apply {
            this[breed + coatAxis] = 0.25f
            this[breed + coat] = 0.20f
            val visMag = sqrt((1f - 0.25f * 0.25f - 0.20f * 0.20f).coerceAtLeast(0.1f))
            this[visStart] = visCos * visMag
            if (visCos < 1f) this[visStart + altAxis] = sqrt((1f - visCos * visCos).coerceAtLeast(0f)) * visMag
        }
        val maxVec = dogVec(1f)
        val maxHomeShot = dogVec(0.595f, altAxis = 2) // coat matches (~1.0), overall cosine ~0.636 (below 0.660 dog cluster thr!)
        val dogMax = ClusterCandidate(
            "dog_max", maxVec, sampleCount = 6, isNamed = true,
            entityKind = PetSpecies.DOG.entityKind,
            recurringLocations = listOf(homeAnchor),
            companionPetCounts = mapOf("cat_luna" to 5)
        )
        // Confirm it fails without home GPS, then matches cleanly WITH home GPS prior (+0.030)!
        assertNull(PetRecognitionEngine.findBestMatchingPetCluster(PetSpecies.DOG, maxHomeShot, listOf(dogMax)))
        val homeMatched = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetSpecies.DOG,
            embedding = maxHomeShot,
            candidates = listOf(dogMax),
            context = PhotoMatchContext(latitude = homeLat, longitude = homeLon)
        )
        assertEquals("dog_max", homeMatched?.personId)

        // Two same-species, same-coat dogs living at the EXACT same home -> home prior suppressed!
        val dogTwin = ClusterCandidate(
            "dog_twin", dogVec(0.55f, altAxis = 4, coatAxis = 0), sampleCount = 6, isNamed = true,
            entityKind = PetSpecies.DOG.entityKind,
            recurringLocations = listOf(homeAnchor)
        )
        val twinHomeBonusSuppressed = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetSpecies.DOG,
            embedding = maxHomeShot,
            candidates = listOf(dogMax, dogTwin),
            context = PhotoMatchContext(latitude = homeLat, longitude = homeLon)
        )
        assertNull(twinHomeBonusSuppressed)

        // Household pet-to-pet co-occurrence: Max pictured with established housemate Luna gets +0.020!
        val petToPetBonus = PetRecognitionEngine.computePetContextBonus(
            context = PhotoMatchContext(coOccurringPetIds = setOf("cat_luna")),
            candidate = dogMax,
            rawVisualSimilarity = 0.77f,
            embeddingDim = dim,
            species = PetSpecies.DOG,
            coatSimilarity = 0.90f
        )
        assertEquals(0.020f, petToPetBonus, 1e-4f)
    }

    @Test
    fun videoTrackPoolingLiftsNoisyPerFrameEmbeddingsAndBlocksMixedTracks() {
        val aliceVec = unitAxis(512, 0)
        val alice = ClusterCandidate("alice", aliceVec, sampleCount = 5, isNamed = true)
        val bob = ClusterCandidate("bob", unitAxis(512, 40), sampleCount = 5, isNamed = true)

        // 3 noisy video keyframes of Alice: each individually scores ONLY 0.42 against Alice
        // (below 0.46 single-frame threshold!), with partially shared clip pose (axis 1) +
        // independent per-frame motion noise (axes 2, 3, 4) so intra-video pairwise sim >= 0.62!
        fun noisyAliceFrame(frameIdx: Int, noiseAxis: Int): FaceClusteringEngine.VideoTrackObservation {
            val v = FloatArray(512).apply {
                this[0] = 0.42f // true identity component -> individually < 0.46!
                this[1] = 0.66f // shared lighting/angle within the video clip (0.42^2 + 0.66^2 = 0.612)
                this[noiseAxis] = sqrt((1f - 0.42f * 0.42f - 0.66f * 0.66f).coerceAtLeast(0f))
            }
            return FaceClusteringEngine.VideoTrackObservation(frameIdx, 0, v, qualityScore = 0.65f, rawFeatureNorm = 20f)
        }
        val f0 = noisyAliceFrame(0, 2)
        val f1 = noisyAliceFrame(1, 3)
        val f2 = noisyAliceFrame(2, 4)
        // Confirm each individual frame fails single-frame matching alone!
        assertNull(FaceClusteringEngine.findBestMatchingCluster(f0.embedding, listOf(alice, bob)))
        assertNull(FaceClusteringEngine.findBestMatchingCluster(f1.embedding, listOf(alice, bob)))

        // Track pooling averages out the independent motion noise -> cosine jumps > 0.50 -> clean match!
        val pooled = FaceClusteringEngine.matchPooledVideoTracks(
            observations = listOf(f0, f1, f2),
            candidates = listOf(alice, bob)
        )
        assertEquals(1, pooled.size)
        assertEquals("alice", pooled.single().personId)
        assertEquals(3, pooled.single().memberFrameCount)

        // Single-frame observation alone never pools; alreadyUsedPersonIds never double-matches!
        assertTrue(FaceClusteringEngine.matchPooledVideoTracks(listOf(f0), listOf(alice, bob)).isEmpty())
        assertTrue(
            FaceClusteringEngine.matchPooledVideoTracks(
                listOf(f0, f1, f2), listOf(alice, bob), alreadyUsedPersonIds = setOf("alice")
            ).isEmpty()
        )
    }

    @Test
    fun videoPetTrackPoolingFusesMultiFramePetViewsWithCoatProtection() {
        val dim = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
        val breed = PetRecognitionEngine.PET_BREED_SLOTS
        val coat = PetRecognitionEngine.PET_COAT_SLOTS
        val visStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        val catTrue = FloatArray(dim).apply {
            this[breed] = 0.25f
            this[breed + coat] = 0.20f
            this[visStart] = sqrt(1f - 0.25f * 0.25f - 0.20f * 0.20f)
        }
        val luna = ClusterCandidate("luna", catTrue, sampleCount = 5, isNamed = true, entityKind = PetSpecies.CAT.entityKind)

        fun noisyCatFrame(frameIdx: Int, noiseAxis: Int): FaceClusteringEngine.VideoTrackObservation {
            val v = FloatArray(dim).apply {
                this[breed] = 0.25f
                this[breed + coat] = 0.20f
                val visMag = sqrt(1f - 0.25f * 0.25f - 0.20f * 0.20f)
                this[visStart] = 0.67f * visMag // individually ~0.704 total (< 0.745 cat cluster thr!)
                this[visStart + 1] = 0.52f * visMag // pairwise intra-video cosine ~0.748 (>= 0.72)
                this[visStart + noiseAxis] = sqrt(1f - 0.67f * 0.67f - 0.52f * 0.52f) * visMag
            }
            return FaceClusteringEngine.VideoTrackObservation(frameIdx, 0, v, qualityScore = 0.65f)
        }
        val d0 = noisyCatFrame(0, 2)
        val d1 = noisyCatFrame(1, 3)
        val d2 = noisyCatFrame(2, 4)
        assertNull(PetRecognitionEngine.findBestMatchingPetCluster(PetSpecies.CAT, d0.embedding, listOf(luna)))

        val pooledPets = PetRecognitionEngine.matchPooledVideoPetTracks(
            species = PetSpecies.CAT,
            observations = listOf(d0, d1, d2),
            candidates = listOf(luna)
        )
        assertEquals(1, pooledPets.size)
        assertEquals("luna", pooledPets.single().personId)
        assertEquals(3, pooledPets.single().memberFrameCount)
    }

    @Test
    fun videoTrackPoolingNeverAttachesBlurredVideoTrackToYouthCluster() {
        val kidVec = unitAxis(512, 0)
        val kid = ClusterCandidate(
            "kid_1", kidVec, sampleCount = 6, isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
        )
        fun frameObs(frameIdx: Int, noiseAxis: Int): FaceClusteringEngine.VideoTrackObservation {
            val v = FloatArray(512).apply {
                this[0] = 0.62f
                this[1] = 0.50f
                this[noiseAxis] = sqrt((1f - 0.62f * 0.62f - 0.50f * 0.50f).coerceAtLeast(0f))
            }
            return FaceClusteringEngine.VideoTrackObservation(frameIdx, 0, v, qualityScore = 0.65f, rawFeatureNorm = 20f)
        }
        val pooled = FaceClusteringEngine.matchPooledVideoTracks(
            observations = listOf(frameObs(0, 2), frameObs(1, 3), frameObs(2, 4)),
            candidates = listOf(kid)
        )
        assertTrue("Pooled video tracks must never attach to youth clusters", pooled.isEmpty())
    }

    @Test
    fun onlineLvFaceSecondOpinionRescuesAdaFace101NearMissesAndBlocksImpostors() {
        val alice = ClusterCandidate(
            personId = "alice_ada101",
            centroid = unitAxis(512, 0),
            sampleCount = 6,
            isNamed = true,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        // Adult threshold for AdaFace-IR101 is 0.44f (0.46 - 0.02); 0.425f is a narrow miss.
        val nearMiss = PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = unitAxis(512, 0, sim = 0.425f, altAxis = 1),
            qualityScore = 0.78f
        )
        assertNull(FaceClusteringEngine.findBestMatchingCluster(nearMiss.embedding, listOf(alice)))

        // Confirmed by LVFace ViT at 0.50f -> rescued!
        val rescued = FaceSecondOpinion.retry(
            face = nearMiss,
            others = listOf(nearMiss),
            candidates = listOf(alice),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            minSecondOpinionSim = FaceSecondOpinion.LVFACE_MIN_SECOND_OPINION_SIM,
            minDualConsensusScore = FaceSecondOpinion.LVFACE_MIN_DUAL_CONSENSUS_SCORE
        ) { 0.50f }
        assertEquals("alice_ada101", rescued?.personId)

        // Rejected when LVFace ViT disagrees (impostor at 0.41f)
        val rejected = FaceSecondOpinion.retry(
            face = nearMiss,
            others = listOf(nearMiss),
            candidates = listOf(alice),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            minSecondOpinionSim = FaceSecondOpinion.LVFACE_MIN_SECOND_OPINION_SIM,
            minDualConsensusScore = FaceSecondOpinion.LVFACE_MIN_DUAL_CONSENSUS_SCORE
        ) { 0.41f }
        assertNull(rejected)
    }

    @Test
    fun qwenPairJudgeNeverAutoMergesYouthPairsWhileStillSuppressingClearMismatches() {
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(
                pSame = 0.96f,
                isPet = false,
                isCrossAgeOrMultiYearBridge = false,
                rawSim = 0.58f,
                hasSamePhotoConflict = false,
                isYouthPair = true
            )
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.SUPPRESS_PROMPT,
            QwenRoleReasonerCore.decidePairJudgeVerdict(
                pSame = 0.14f,
                isPet = false,
                isCrossAgeOrMultiYearBridge = false,
                rawSim = 0.48f,
                hasSamePhotoConflict = false,
                isYouthPair = true
            )
        )
    }

    @Test
    fun personalLibraryCalibratorDisambiguatesThreeSiblingsAndProtectsYouth() {
        PersonalLibraryCalibrator.clearCache()
        // Construct 3 correlated siblings sharing a strong family axis (axis 0) with individual axes (1, 2, 3)
        fun siblingVec(uniqueAxis: Int): FloatArray = FloatArray(512).apply {
            this[0] = 0.72f
            this[uniqueAxis] = sqrt(1f - 0.72f * 0.72f)
        }
        val sibA = ClusterCandidate("sib_a", siblingVec(1), sampleCount = 8, isNamed = true, photoIds = setOf("fam1"))
        val sibB = ClusterCandidate("sib_b", siblingVec(2), sampleCount = 8, isNamed = true, photoIds = setOf("fam1"))
        val sibC = ClusterCandidate("sib_c", siblingVec(3), sampleCount = 8, isNamed = true, photoIds = setOf("fam1"))
        val family = listOf(sibA, sibB, sibC)

        val model = PersonalLibraryCalibrator.getOrFit(
            candidates = family,
            rejectedPairs = emptySet(),
            targetEntityKind = PersonClusterEntity.KIND_HUMAN,
            targetDim = 512
        )
        assertTrue("Personal model must fit cleanly for >= 3 established siblings", model != null)

        // Query clearly on sibA's unique axis (cos to sibA ~0.78, to sibB/C ~0.52) -> strong ridge lead!
        val qA = FaceClusteringEngine.l2Normalize(FloatArray(512).apply {
            this[0] = 0.65f
            this[1] = 0.62f
            this[10] = 0.44f
        })
        val scoreA = model!!.score(qA, "sib_a")!!
        val bestOther = model.bestOtherScore(qA, "sib_a")
        assertTrue("Ridge model must strongly separate sibling A ($scoreA vs $bestOther)", scoreA - bestOther >= 0.40f)

        // Bounded personal near-miss rescue: established adult cluster at 0.448f (0.012 below 0.46)
        // with clear separation from orthogonal family members -> rescued!
        val orthoA = ClusterCandidate("oa", unitAxis(512, 10), sampleCount = 8, isNamed = true)
        val orthoB = ClusterCandidate("ob", unitAxis(512, 11), sampleCount = 8, isNamed = true)
        val orthoC = ClusterCandidate("oc", unitAxis(512, 12), sampleCount = 8, isNamed = true)
        // Near-miss with rawSim 0.448 (below 0.46) and strong ridge score (scaled so centroid=1.0 -> ~0.448;
        // verify youth never gets rescued even with identical geometry!)
        val youthA = orthoA.copy(personId = "ya", ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD)
        // ARCFACE_CHILD_CLUSTER_MATCH_THRESHOLD is 0.56f; 0.545f sits inside the 0.018 personal rescue band!
        val youthQuery = unitAxis(512, 10, sim = 0.545f, altAxis = 30)
        assertNull(
            "Youth cluster must NEVER receive personal near-miss threshold relaxation",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = youthQuery,
                candidates = listOf(youthA, orthoB, orthoC),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
            )
        )

        // Fingerprint must invalidate when cannotLinkPersonIds changes!
        val fp1 = model.fingerprint
        val famWithCannotLink = listOf(
            sibA.copy(cannotLinkPersonIds = setOf("sib_b")),
            sibB,
            sibC
        )
        val model2 = PersonalLibraryCalibrator.getOrFit(
            candidates = famWithCannotLink,
            rejectedPairs = emptySet(),
            targetEntityKind = PersonClusterEntity.KIND_HUMAN,
            targetDim = 512
        )
        assertTrue("Cannot-link update must invalidate cached personal model", model2 != null && model2.fingerprint != fp1)
    }

    @Test
    fun pendingBodyMemoryStoreRoundTripsHandlesClockSkewExpiryAndCorruption() {
        val now = 1_760_000_000_000L
        val desc = FloatArray(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM) { idx -> if (idx == 0) 1f else 0f }
        val freshShot = PendingBodyMemoryStore.PersistedBodyShot(
            savedAtEpochMs = now - 60_000L,
            itemId = "photo_fresh",
            photoEpochMs = now - 120_000L,
            albumId = "trip_album",
            city = "Amsterdam",
            latitude = 52.3702,
            longitude = 4.8952,
            alreadyUsedPersonIds = setOf("p1"),
            bodies = listOf(
                FaceClusteringEngine.UnmatchedBodyObservation(
                    bodyIndex = 0,
                    personBox = FaceBox(0.15f, 0.10f, 0.55f, 0.90f),
                    torsoDescriptor = desc,
                    detectionScore = 0.91f
                )
            )
        )
        // Slightly future timestamp (backward device clock skew of 5 minutes) -> MUST be kept!
        val skewedShot = freshShot.copy(itemId = "photo_skewed", savedAtEpochMs = now + 300_000L)
        // Expired > 30 days ago -> MUST be dropped!
        val expiredShot = freshShot.copy(itemId = "photo_old", savedAtEpochMs = now - PendingBodyMemoryStore.TTL_MS - 10_000L)

        val encoded = PendingBodyMemoryStore.encode(listOf(freshShot, skewedShot, expiredShot))
        val decoded = PendingBodyMemoryStore.decode(encoded, nowMs = now)
        assertEquals(listOf("photo_fresh", "photo_skewed"), decoded.map { it.itemId })
        assertEquals("Amsterdam", decoded[0].city)
        assertEquals(52.3702, decoded[0].latitude ?: 0.0, 1e-6)
        assertEquals(setOf("p1"), decoded[0].alreadyUsedPersonIds)
        assertEquals(1, decoded[0].bodies.size)
        assertEquals(1f, decoded[0].bodies[0].torsoDescriptor[0], 1e-5f)

        // Truncated or corrupted bytes fail safely to emptyList()
        assertTrue(PendingBodyMemoryStore.decode(encoded.copyOf(10), nowMs = now).isEmpty())
        assertTrue(PendingBodyMemoryStore.decode("BAD!".toByteArray(), nowMs = now).isEmpty())
    }

    @Test
    fun hybridCatOnlineAndConsolidationGroupsTwoHouseholdCatsWithoutMixing() {
        val dim = PetRecognitionEngine.PET_HYBRID_EMBEDDING_DIM // 1,376-dim DINOv2 + MegaDescriptor
        val breed = PetRecognitionEngine.PET_BREED_SLOTS
        val coat = PetRecognitionEngine.PET_COAT_SLOTS
        val visStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        val headDim = PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS

        fun hybridCat(visCos: Float, coatCos: Float, spatCos: Float, altAxis: Int = 1): FloatArray {
            val out = FloatArray(dim)
            val cW = 0.22f
            val sW = 0.22f
            val vW = sqrt(1f - cW * cW - sW * sW)
            out[breed] = coatCos * cW
            if (coatCos < 1f) out[breed + 1 + (altAxis % 20)] = sqrt((1f - coatCos * coatCos).coerceAtLeast(0f)) * cW
            out[breed + coat] = spatCos * sW
            if (spatCos < 1f) out[breed + coat + 1 + (altAxis % 20)] = sqrt((1f - spatCos * spatCos).coerceAtLeast(0f)) * sW
            out[visStart] = visCos * vW
            if (visCos < 1f) out[visStart + altAxis] = sqrt((1f - visCos * visCos).coerceAtLeast(0f)) * vW
            return FaceClusteringEngine.l2Normalize(out)
        }
        fun headVec(cos: Float, alt: Int = 1): FloatArray = unitAxis(headDim, 0, sim = cos, altAxis = alt)

        val tabbyAnchor = hybridCat(1f, 1f, 1f)
        val tabbyCluster = ClusterCandidate(
            personId = "tabby_main",
            centroid = tabbyAnchor,
            sampleCount = 3,
            isNamed = false,
            entityKind = PetSpecies.CAT.entityKind,
            exemplarEmbeddings = listOf(tabbyAnchor),
            petHeadCentroid = headVec(1f)
        )

        // 1. Online Pass-1 match for same tabby sitting shot (raw ~0.73, head 0.85, coat 0.65)
        //    must NOT be blocked by defer or old 0.755 threshold!
        val tabbySitting = hybridCat(visCos = 0.72f, coatCos = 0.65f, spatCos = 0.70f, altAxis = 2)
        val matched = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetSpecies.CAT,
            embedding = tabbySitting,
            candidates = listOf(tabbyCluster),
            context = PhotoMatchContext(petHeadEmbedding = headVec(0.85f, alt = 2))
        )
        assertEquals("tabby_main", matched?.personId)

        // 2. Consolidation merges curled-up/overhead tabby (raw ~0.625, head 0.40, coat 0.88, spat 0.84)
        //    without -0.08 curled-up head penalty!
        val tabbyCurled = hybridCat(visCos = 0.59f, coatCos = 0.89f, spatCos = 0.85f, altAxis = 5)
        val curledCluster = ClusterCandidate(
            personId = "tabby_curled",
            centroid = tabbyCurled,
            sampleCount = 1,
            entityKind = PetSpecies.CAT.entityKind,
            exemplarEmbeddings = listOf(tabbyCurled),
            petHeadCentroid = headVec(0.40f, alt = 5)
        )
        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCluster, curledCluster))
        assertEquals("Curled-up high-coat hybrid tabby must consolidate cleanly", 1, merges.size)

        // 3. Different tuxedo cat (raw ~0.58, head 0.61, coat 0.45, spat 0.50) must NEVER match or merge!
        val tuxedo = hybridCat(visCos = 0.60f, coatCos = 0.45f, spatCos = 0.50f, altAxis = 9)
        val tuxedoCluster = ClusterCandidate(
            personId = "tuxedo_cat",
            centroid = tuxedo,
            sampleCount = 2,
            entityKind = PetSpecies.CAT.entityKind,
            exemplarEmbeddings = listOf(tuxedo),
            petHeadCentroid = headVec(0.61f, alt = 9)
        )
        assertNull(
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetSpecies.CAT,
                embedding = tuxedo,
                candidates = listOf(tabbyCluster),
                context = PhotoMatchContext(petHeadEmbedding = headVec(0.61f, alt = 9))
            )
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCluster, tuxedoCluster)).isEmpty())
    }

    @Test
    fun overlappingSunglassesDuplicateFaceBoxDeduplicatesWhileSeparateHeadsStayDistinct() {
        // Exact real-phone sunglasses duplicate coordinates from 20260825_161346.jpg (IoU=0.424, containment=0.613)
        val boxA = FaceBox(0.543f, 0.420f, 0.595f, 0.477f)
        val boxB = FaceBox(0.526f, 0.414f, 0.582f, 0.464f)
        // Same identity embedding (0.68) -> collapses duplicate!
        assertTrue(
            "Overlapping same-identity sunglasses duplicate must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(boxA, boxB, embeddingSimilarity = 0.68f)
        )
        // Different identity behind/overlapping (0.38) -> stays separate!
        assertTrue(
            "Different overlapping face behind subject must stay separate",
            !SubjectVerificationJury.isSameFaceInPhoto(boxA, boxB, embeddingSimilarity = 0.38f)
        )
        // Side-by-side separate person next to boxA -> stays separate even with high similarity!
        val adjacentBox = FaceBox(0.602f, 0.420f, 0.654f, 0.477f)
        assertTrue(!SubjectVerificationJury.isSameFaceInPhoto(boxA, adjacentBox, embeddingSimilarity = 0.85f))
    }

    @Test
    fun topEdgeSlicedChinOnlyFaceIsRejectedWhileNormalTopPortraitPasses() {
        // Exact sushi photo chin-only box: [0.199, 0.000, 0.325, 0.124] on 1000x1000 frame (h/w = 0.984)
        val sushiChinValid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 199f, bboxTop = 0f, bboxRight = 325f, bboxBottom = 124f,
            imageWidthPx = 1000f, imageHeightPx = 1000f,
            eulerY = 12f, eulerX = 4f,
            eyeA = FaceClusteringEngine.Point2D(235f, 28f),
            eyeB = FaceClusteringEngine.Point2D(292f, 29f),
            nose = FaceClusteringEngine.Point2D(272f, 65f),
            mouth = FaceClusteringEngine.Point2D(268f, 98f),
            hasClassification = true
        )
        assertTrue("Top-edge sliced chin/mouth box must be rejected", !sushiChinValid)

        // Normal tall portrait whose hair/forehead touches y=0 (h/w = 1.32, eyes well below top border)
        val realTopPortraitValid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 350f, bboxTop = 0f, bboxRight = 510f, bboxBottom = 212f,
            imageWidthPx = 1000f, imageHeightPx = 1000f,
            eulerY = 5f, eulerX = 2f,
            eyeA = FaceClusteringEngine.Point2D(395f, 84f),
            eyeB = FaceClusteringEngine.Point2D(465f, 84f),
            nose = FaceClusteringEngine.Point2D(430f, 128f),
            mouth = FaceClusteringEngine.Point2D(430f, 166f),
            hasClassification = true
        )
        assertTrue("Real full-head portrait touching y=0 must remain valid", realTopPortraitValid)
    }

    @Test
    fun rapidBurstTightCloseupAdultSelfieConsolidatesAndEarlyScheduleFiresAt80() {
        assertTrue(SmartRecognitionManager.shouldRunPeriodicConsolidation(80))
        val t0 = 1_781_956_221_060L
        val vNormal = unitAxis(512, 0)
        val vWideAngle = unitAxis(512, 0, sim = 0.42f, altAxis = 1)
        val vStranger = unitAxis(512, 0, sim = 0.28f, altAxis = 2)

        val normalCluster = ClusterCandidate(
            personId = "girl_normal",
            centroid = vNormal,
            sampleCount = 8,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vNormal),
            recentMoments = listOf(
                RecentPhotoMoment(epochMs = t0 + 9_000L, albumId = "cam", torsoDescriptor = FloatArray(544))
            )
        )
        val closeupCluster = ClusterCandidate(
            personId = "girl_wide_closeup",
            centroid = vWideAngle,
            sampleCount = 3,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vWideAngle),
            recentMoments = listOf(
                RecentPhotoMoment(epochMs = t0, albumId = "cam", torsoDescriptor = null)
            )
        )
        val strangerCluster = closeupCluster.copy(
            personId = "stranger",
            centroid = vStranger,
            exemplarEmbeddings = listOf(vStranger)
        )

        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(normalCluster, closeupCluster))
        assertEquals("9-second wide-angle close-up selfie burst must consolidate", 1, merges.size)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(normalCluster, strangerCluster)).isEmpty())
    }

    @Test
    fun degradedNoDriftAndTinyCrowdChildSingletonsDemoteWhileForegroundYouthAndInnerSubcropWork() {
        val vJunk = unitAxis(512, 50)
        val vTinyKid = unitAxis(512, 51)
        val vForegroundKid = unitAxis(512, 52)
        val vBaby = unitAxis(512, 53)
        val vCorroborated = unitAxis(512, 54)

        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(
                // Uncorroborated degraded no-drift singleton (blur/neon/border-clipped) -> demotes!
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "junk_nodrift", faceId = "f1", itemId = "i1", embedding = vJunk,
                    bboxLeft = 0.20f, bboxTop = 0.20f, bboxRight = 0.30f, bboxBottom = 0.32f,
                    qualityScore = 0.48f, photoActiveFaceCount = 1, isDegradedNoDrift = true
                ),
                // Tiny 3.4% background playground child speck in 3-face photo -> demotes to bg memory!
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "tiny_crowd_kid", faceId = "f2", itemId = "i2", embedding = vTinyKid,
                    bboxLeft = 0.70f, bboxTop = 0.30f, bboxRight = 0.734f, bboxBottom = 0.35f,
                    qualityScore = 0.50f, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    photoActiveFaceCount = 3
                ),
                // Foreground child portrait (12% width) -> MUST stay in People!
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "fg_kid", faceId = "f3", itemId = "i3", embedding = vForegroundKid,
                    bboxLeft = 0.30f, bboxTop = 0.20f, bboxRight = 0.42f, bboxBottom = 0.36f,
                    qualityScore = 0.65f, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    photoActiveFaceCount = 3
                ),
                // Infant/toddler -> NEVER demoted!
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "baby", faceId = "f4", itemId = "i4", embedding = vBaby,
                    bboxLeft = 0.40f, bboxTop = 0.30f, bboxRight = 0.44f, bboxBottom = 0.35f,
                    qualityScore = 0.45f, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                    photoActiveFaceCount = 4
                ),
                // Corroborated degraded face that appears elsewhere in library -> MUST stay!
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "corrob_nodrift", faceId = "f5", itemId = "i5", embedding = vCorroborated,
                    bboxLeft = 0.20f, bboxTop = 0.20f, bboxRight = 0.30f, bboxBottom = 0.32f,
                    qualityScore = 0.48f, photoActiveFaceCount = 1, isDegradedNoDrift = true
                )
            ),
            referenceEmbeddings = listOf(vJunk, vTinyKid, vForegroundKid, vBaby, vCorroborated, vCorroborated),
            totalIndexedPhotos = 100
        )
        assertEquals(setOf("junk_nodrift", "tiny_crowd_kid"), demoted.mapTo(HashSet()) { it.personId })

        // 100%-contained inner sub-crop (IMG-20241228-WA0054.jpg) collapses at sim=0.58 while crowd face at 0.47 survives!
        val outer = FaceBox(0.30f, 0.20f, 0.50f, 0.46f)
        val innerSubcrop = FaceBox(0.35f, 0.25f, 0.47f, 0.39f) // cont=1.0, sizeRatio ~3.09
        assertTrue(SubjectVerificationJury.isSameFaceInPhoto(outer, innerSubcrop, embeddingSimilarity = 0.58f))
        assertTrue(!SubjectVerificationJury.isSameFaceInPhoto(outer, innerSubcrop, embeddingSimilarity = 0.47f))
    }

    private fun buildHybridCatVector(
        coatBase: FloatArray,
        coatAlt: FloatArray,
        coatCos: Float,
        spatialBase: FloatArray,
        spatialAlt: FloatArray,
        spatialCos: Float,
        visBase: FloatArray,
        visAlt: FloatArray,
        visCos: Float
    ): FloatArray {
        fun mix(a: FloatArray, b: FloatArray, cos: Float): FloatArray {
            val s = kotlin.math.sqrt((1f - cos * cos).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(a.size) { i -> a[i] * cos + b[i] * s })
        }
        val coat = mix(coatBase, coatAlt, coatCos)
        val spatial = mix(spatialBase, spatialAlt, spatialCos)
        val vis = mix(visBase, visAlt, visCos)
        val out = FloatArray(PetRecognitionEngine.PET_HYBRID_EMBEDDING_DIM)
        // Match buildDeepPetEmbedding CAT weights: wVisual=0.875, wBreed=0.080, wCoat=0.325, wSpatial=0.350
        out[0] = 0.080f
        for (i in coat.indices) out[PetRecognitionEngine.PET_BREED_SLOTS + i] = coat[i] * 0.325f
        val spatialOff = PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS
        for (i in spatial.indices) out[spatialOff + i] = spatial[i] * 0.350f
        for (i in vis.indices) out[PetRecognitionEngine.PET_EMBEDDING_DIM + i] = vis[i] * 0.875f
        return FaceClusteringEngine.l2Normalize(out)
    }

    @Test
    fun hybridCatsDoNotMergeAcrossSameRoomBurstOrBicolorCoatWhenHeadsDisagree() {
        val coatA = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 0)
        val coatB = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 1)
        val spatA = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 0)
        val spatB = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 1)
        val visA = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 0)
        val visB = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 1)
        val headBase = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0)

        val tabbyAnchor = buildHybridCatVector(coatA, coatB, 1f, spatA, spatB, 1f, visA, visB, 1f)
        // Exact Bridge #1 from phone logs: Tuxedo photographed 38–111s later in same room (raw~0.636, head=0.612, coat=0.77, spat=0.72)
        val tuxedoBurstVec = buildHybridCatVector(coatA, coatB, 0.77f, spatA, spatB, 0.72f, visA, visB, 0.59f)
        val tuxedoBurstHead = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.612f, altAxis = 1)
        // Exact Bridge #2 from phone logs: Bicolor tuxedo with high coat/spatial overlap (raw~0.633, head=0.572, coat=0.85, spat=0.83)
        val tuxedoBicolorVec = buildHybridCatVector(coatA, coatB, 0.85f, spatA, spatB, 0.83f, visA, visB, 0.56f)
        val tuxedoBicolorHead = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.572f, altAxis = 2)

        // Same-cat positive controls:
        val sameCatSittingVec = buildHybridCatVector(coatA, coatB, 0.73f, spatA, spatB, 0.59f, visA, visB, 0.69f)
        val sameCatSittingHead = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.775f, altAxis = 3)
        val sameCatCurledVec = buildHybridCatVector(coatA, coatB, 0.88f, spatA, spatB, 0.80f, visA, visB, 0.54f)
        val sameCatCurledHead = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.396f, altAxis = 4)
        val sameCatOverheadVec = buildHybridCatVector(coatA, coatB, 0.905f, spatA, spatB, 0.845f, visA, visB, 0.55f)
        val sameCatOverheadHead = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.659f, altAxis = 5)

        val t0 = 1_795_112_540_000L
        val sameRoomScene = ByteArray(768) { if (it == 10) 120.toByte() else 0.toByte() }
        val tabbyCand = ClusterCandidate(
            personId = "tabby",
            centroid = tabbyAnchor,
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            exemplarEmbeddings = listOf(tabbyAnchor),
            prototypes = listOf(FacePrototype(tabbyAnchor, FaceClusteringEngine.FaceAgeBand.STANDARD, t0, t0, 3)),
            recentMoments = listOf(
                RecentPhotoMoment(
                    epochMs = t0, albumId = "Camera", city = "Home",
                    latitude = 52.0, longitude = 4.3,
                    fileName = "IMG_20261120_182220.jpg", sceneEmbedding = sameRoomScene
                )
            ),
            petHeadCentroid = headBase,
            petHeadPrototypes = listOf(headBase)
        )

        // Online check: 38s same-room burst Tuxedo MUST NOT match Tabby!
        val onlineBurstMatch = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.CAT,
            embedding = tuxedoBurstVec,
            candidates = listOf(tabbyCand),
            context = PhotoMatchContext(
                photoEpochMs = t0 + 38_000L, albumId = "Camera", city = "Home",
                latitude = 52.0, longitude = 4.3,
                fileName = "IMG_20261120_182411.jpg", sceneEmbedding = sameRoomScene,
                petHeadEmbedding = tuxedoBurstHead
            )
        )
        assertNull("Different household cat 38s later in same room must NEVER match online", onlineBurstMatch)

        // Online check: bicolor Tuxedo (coat=0.85, spat=0.83, head=0.572) MUST NOT match Tabby!
        val onlineBicolorMatch = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.CAT,
            embedding = tuxedoBicolorVec,
            candidates = listOf(tabbyCand),
            context = PhotoMatchContext(petHeadEmbedding = tuxedoBicolorHead)
        )
        assertNull("Different bicolor cat with disagreeing head (0.572) must NEVER match online", onlineBicolorMatch)

        // Online check: same-cat sitting (raw~0.685, head=0.775) MUST match!
        val onlineSameCat = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.CAT,
            embedding = sameCatSittingVec,
            candidates = listOf(tabbyCand),
            context = PhotoMatchContext(petHeadEmbedding = sameCatSittingHead)
        )
        assertEquals("Same cat with strong head agreement (0.775) must match online", "tabby", onlineSameCat?.personId)

        // Consolidation & merge-suggestion checks:
        fun singletonCat(id: String, vec: FloatArray, head: FloatArray, ts: Long, fn: String) = ClusterCandidate(
            personId = id, centroid = vec, sampleCount = 1,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            exemplarEmbeddings = listOf(vec),
            prototypes = listOf(FacePrototype(vec, FaceClusteringEngine.FaceAgeBand.STANDARD, ts, ts, 1)),
            recentMoments = listOf(
                RecentPhotoMoment(
                    epochMs = ts, albumId = "Camera", city = "Home",
                    latitude = 52.0, longitude = 4.3, fileName = fn, sceneEmbedding = sameRoomScene
                )
            ),
            petHeadCentroid = head, petHeadPrototypes = listOf(head)
        )
        val tuxBurstCand = singletonCat("tux_burst", tuxedoBurstVec, tuxedoBurstHead, t0 + 38_000L, "IMG_20261120_182411.jpg")
        val tuxBicolorCand = singletonCat("tux_bicolor", tuxedoBicolorVec, tuxedoBicolorHead, t0 + 86_400_000L, "030c7a97.jpg")
        val sameSittingCand = singletonCat("same_sit", sameCatSittingVec, sameCatSittingHead, t0 + 90_000_000L, "sit.jpg")
        val sameCurledCand = singletonCat("same_curl", sameCatCurledVec, sameCatCurledHead, t0 + 95_000_000L, "curl.jpg")
        val sameOverheadCand = singletonCat("same_over", sameCatOverheadVec, sameCatOverheadHead, t0 + 99_000_000L, "over.jpg")

        assertTrue(
            "Same-room burst different cat must NOT auto-consolidate",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCand, tuxBurstCand)).isEmpty()
        )
        assertTrue(
            "Bicolor different cat must NOT auto-consolidate",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCand, tuxBicolorCand)).isEmpty()
        )
        val crossCatSuggests = FaceClusteringEngine.findInteractiveMergeSuggestions(
            listOf(tabbyCand, tuxBurstCand, tuxBicolorCand)
        ).filter { it.targetPersonId == "tabby" || it.sourcePersonId == "tabby" }
        assertTrue(
            "Different cats with head<=0.612 must NOT produce false tabby<->tuxedo merge prompts: $crossCatSuggests",
            crossCatSuggests.isEmpty()
        )
        assertEquals(
            "Same-cat sitting pair (head=0.775) must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCand, sameSittingCand)).size
        )
        assertEquals(
            "Same-cat curled-up headless pair (coat=0.88, spat=0.80, head=0.396) must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCand, sameCurledCand)).size
        )
        assertEquals(
            "Same-cat overhead pair (coat=0.905, spat=0.845, head=0.659) must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCand, sameOverheadCand)).size
        )
    }

    @Test
    fun findOutlierPetFaceIdsSelfHealsMixedTwoCatClusterWhileKeepingCurledSameCat() {
        val coatA = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 0)
        val coatB = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 1)
        val coatC = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 2)
        val spatA = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 0)
        val spatB = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 1)
        val spatC = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 2)
        val visA = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 0)
        val visB = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 1)
        val visC = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 2)

        val faces = mutableListOf<Pair<String, FloatArray>>()
        val heads = mutableMapOf<String, FloatArray>()
        // 7 sitting tabby photos (core) perturbed along independent orthogonal axes
        for (i in 0 until 7) {
            val v = buildHybridCatVector(
                coatA, unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 5 + i), 0.94f,
                spatA, unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 5 + i), 0.94f,
                visA, unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 10 + i), 0.93f
            )
            val id = "tab_$i"
            faces.add(id to v)
            heads[id] = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.90f, altAxis = 10 + i)
        }
        // 1 curled-up tabby photo (strong coat/spatial, hidden head -> MUST stay!)
        val curledVec = buildHybridCatVector(coatA, coatB, 0.89f, spatA, spatB, 0.85f, visA, visB, 0.54f)
        faces.add("tab_curled" to curledVec)
        heads["tab_curled"] = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.40f, altAxis = 30)

        // 4 tuxedo photos mixed into the tabby cluster (distinct tuxedo direction C: body~0.57, head~0.58 -> MUST be ejected!)
        for (i in 0 until 4) {
            val v = buildHybridCatVector(coatA, coatC, 0.52f, spatA, spatC, 0.58f, visA, visC, 0.58f)
            val id = "tux_$i"
            faces.add(id to v)
            heads[id] = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.58f, altAxis = 40 + i)
        }

        val ejected = PetRecognitionEngine.findOutlierPetFaceIds(faces, PetRecognitionEngine.PetSpecies.CAT, heads).toSet()
        assertEquals(setOf("tux_0", "tux_1", "tux_2", "tux_3"), ejected)
    }

    @Test
    fun maskedLabCoatDescriptorSeparatesBlackWhiteTuxedoFromBrownGreyTabbyWhite() {
        fun makeCatPixels(isTuxedo: Boolean, brightnessDelta: Int): IntArray {
            val w = 64
            val h = 64
            val px = IntArray(w * h)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val isWhiteChest = y >= 34 && x in 14..50
                    val (r, g, b) = if (isWhiteChest) {
                        Triple(232 + brightnessDelta, 230 + brightnessDelta, 226 + brightnessDelta)
                    } else if (isTuxedo) {
                        // Solid jet-black tuxedo fur
                        Triple(18 + brightnessDelta / 2, 19 + brightnessDelta / 2, 22 + brightnessDelta / 2)
                    } else {
                        // Warm brown-grey striped tabby fur
                        val stripe = ((x / 3 + y / 4) % 2 == 0)
                        if (stripe) {
                            Triple(122 + brightnessDelta, 102 + brightnessDelta, 78 + brightnessDelta)
                        } else {
                            Triple(82 + brightnessDelta, 68 + brightnessDelta, 52 + brightnessDelta)
                        }
                    }
                    val cr = r.coerceIn(0, 255)
                    val cg = g.coerceIn(0, 255)
                    val cb = b.coerceIn(0, 255)
                    px[y * w + x] = (0xFF shl 24) or (cr shl 16) or (cg shl 8) or cb
                }
            }
            return px
        }
        val mask = FloatArray(64 * 64) { 1f }
        val tuxDay = PetRecognitionEngine.computeMaskedLabCoatDescriptor(makeCatPixels(true, 0), 64, 64, mask, 64, 64)
        val tuxDim = PetRecognitionEngine.computeMaskedLabCoatDescriptor(makeCatPixels(true, -12), 64, 64, mask, 64, 64)
        val tabDay = PetRecognitionEngine.computeMaskedLabCoatDescriptor(makeCatPixels(false, 0), 64, 64, mask, 64, 64)
        val tabBright = PetRecognitionEngine.computeMaskedLabCoatDescriptor(makeCatPixels(false, 14), 64, 64, mask, 64, 64)

        val simSameTux = FaceClusteringEngine.cosineSimilarity(tuxDay, tuxDim)
        val simSameTab = FaceClusteringEngine.cosineSimilarity(tabDay, tabBright)
        val simCross = FaceClusteringEngine.cosineSimilarity(tuxDay, tabDay)
        assertTrue(
            "Same-cat coat similarity ($simSameTux, $simSameTab) must strongly exceed tuxedo-vs-tabby ($simCross)",
            simSameTux > simCross + 0.12f && simSameTab > simCross + 0.12f
        )
    }

    @Test
    fun topEdgeLandscapeSushiChinRejectedEvenWithHallucinatedCheekEyesAndInSideProfile() {
        // Exact 4:3 landscape sushi photo box [0.199, 0.000, 0.325, 0.124] on 1200x900 (w=151, h=112, h/w=0.74)
        // Even if SCRFD hallucinates eye points down on the cheeks at y=48 (0.43 * h > 0.32 * h)!
        val frontal = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 239f, bboxTop = 0f, bboxRight = 390f, bboxBottom = 112f,
            imageWidthPx = 1200f, imageHeightPx = 900f,
            eulerY = 24f, eulerX = 5f,
            eyeA = FaceClusteringEngine.Point2D(280f, 48f),
            eyeB = FaceClusteringEngine.Point2D(348f, 48f),
            nose = FaceClusteringEngine.Point2D(326f, 74f),
            mouth = FaceClusteringEngine.Point2D(322f, 96f),
            hasClassification = true
        )
        assertTrue("Landscape 4:3 top-edge sushi chin must be rejected in frontal gate", !frontal)

        val sideProfile = FaceClusteringEngine.isSideProfileRecoveryValid(
            bboxLeft = 239f, bboxTop = 0f, bboxRight = 390f, bboxBottom = 112f,
            imageWidthPx = 1200f, imageHeightPx = 900f,
            eulerY = 44f, eulerX = 5f,
            eyeA = FaceClusteringEngine.Point2D(280f, 48f),
            eyeB = FaceClusteringEngine.Point2D(348f, 48f),
            nose = FaceClusteringEngine.Point2D(326f, 74f),
            mouth = FaceClusteringEngine.Point2D(322f, 96f)
        )
        assertTrue("Landscape 4:3 top-edge sushi chin must also be rejected in side-profile recovery", !sideProfile)
    }

    @Test
    fun verticalDetectorFramingAndGiantCloseupHalfFaceDuplicatesCollapse() {
        // Real DB pair #1 from 10k audit (IoU=0.667, cont=0.920, offsetY=0.202, left=0.465 vs 0.467)
        val dbA = FaceBox(0.4654f, 0.2708f, 0.5801f, 0.4516f)
        val dbB = FaceBox(0.4669f, 0.3179f, 0.5768f, 0.4633f)
        assertTrue(
            "Vertical ML Kit vs SCRFD framing duplicate (IoU=0.667, cont=0.920) must collapse even at sim=0.38",
            SubjectVerificationJury.isSameFaceInPhoto(dbA, dbB, embeddingSimilarity = 0.38f)
        )

        // Real DB pair #3 (IoU=0.527, cont=0.831, right=0.582 vs 0.583)
        val db3A = FaceBox(0.5023f, 0.4335f, 0.5818f, 0.5586f)
        val db3B = FaceBox(0.5191f, 0.4650f, 0.5827f, 0.5761f)
        assertTrue(
            "Vertical framing duplicate (IoU=0.527, cont=0.831) must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(db3A, db3B, embeddingSimilarity = 0.35f)
        )

        // Screenshot #1 (Baby in bathtub: exact measured brackets IoU=0.493, cont=0.818, oy=0.219)
        val babyOuter = FaceBox(0.249f, 0.096f, 0.712f, 0.443f)
        val babyInner = FaceBox(0.320f, 0.212f, 0.635f, 0.492f)
        assertTrue(
            "Baby in bathtub vertical duplicate must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(babyOuter, babyInner, embeddingSimilarity = 0.28f)
        )

        // Screenshot #2 (Skiing girl in helmet — exact DB pair 17SP5_6_1GU5...: IoU=0.491, cont=0.916, ox=0.234)
        val skiOuter = FaceBox(0.5356f, 0.1249f, 0.6653f, 0.2349f)
        val skiInner = FaceBox(0.5766f, 0.1522f, 0.6662f, 0.2416f)
        assertTrue(
            "Helmeted skiing girl duplicate box must collapse at real AdaFace cosine 0.404",
            SubjectVerificationJury.isSameFaceInPhoto(skiOuter, skiInner, embeddingSimilarity = 0.404f)
        )

        // Real DB pair: IMG_20261121_162925.jpg (horizontal 3/4 framing shift: IoU=0.654, cont=0.860, ox=0.210)
        val profA = FaceBox(0.5941f, 0.4021f, 0.6774f, 0.4911f)
        val profB = FaceBox(0.5687f, 0.4007f, 0.6679f, 0.4885f)
        assertTrue(
            "Horizontal 3/4-profile framing duplicate (IoU=0.654, ox=0.210) must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(profA, profB, embeddingSimilarity = 0.30f)
        )

        // Real DB pair: 1Mmezkcsdo... (IoU=0.741, cont=0.876, sr=1.06, oy=0.135)
        val mmezA = FaceBox(0.2439f, 0.4577f, 0.6436f, 0.8378f)
        val mmezB = FaceBox(0.2304f, 0.4021f, 0.6441f, 0.7905f)
        assertTrue(
            "Nearly identical duplicate box (IoU=0.741, cont=0.876) must collapse even on bad crop",
            SubjectVerificationJury.isSameFaceInPhoto(mmezA, mmezB, embeddingSimilarity = 0.05f)
        )

        // Screenshot #4 (DSC_0004_filtered.jpg: exact measured brackets IoU=0.409, cont=0.867, sim=0.199)
        val toddlerFull = FaceBox(0.175f, 0.000f, 0.725f, 0.960f)
        val toddlerHalfGhost = FaceBox(0.125f, 0.030f, 0.502f, 0.735f)
        assertTrue(
            "Giant close-up toddler half-face tile ghost must collapse at real AdaFace sim=0.199",
            SubjectVerificationJury.isSameFaceInPhoto(toddlerFull, toddlerHalfGhost, embeddingSimilarity = 0.199f)
        )
    }

    @Test
    fun lvFaceConsolidationFixesDeadZonesLinkedYouthAndAnchorHijack() {
        val vAnchor = unitAxis(512, 0)
        val vChildFlicker = unitAxis(512, 0, sim = 0.65f, altAxis = 1)
        val vStrandedSingle = unitAxis(512, 0, sim = 0.43f, altAxis = 2)
        val vPairSingleA = unitAxis(512, 10)
        val vPairSingleB = unitAxis(512, 10, sim = 0.485f, altAxis = 11)
        val vUnrelated = unitAxis(512, 30)

        // Large established adult (n=553) holding a linked YOUNG_CHILD prototype PLUS a 0.65 YOUNG_CHILD
        // neighbor that previously hijacked partner[anchor] and blocked vStrandedSingle from LVFace-S!
        val anchor = ClusterCandidate(
            personId = "anchor_553",
            centroid = vAnchor,
            sampleCount = 553,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vAnchor),
            prototypes = listOf(
                FacePrototype(vAnchor, FaceClusteringEngine.FaceAgeBand.STANDARD, 1_000L, 9_000L, 550),
                FacePrototype(vChildFlicker, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, 1_000L, 1_000L, 3)
            )
        )
        val youthNeighbor = ClusterCandidate(
            personId = "youth_neighbor",
            centroid = vChildFlicker,
            sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vChildFlicker)
        )
        val strandedSingle = ClusterCandidate(
            personId = "stranded_single",
            centroid = vStrandedSingle,
            sampleCount = 1,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vStrandedSingle)
        )
        val singleA = ClusterCandidate(
            personId = "single_a", centroid = vPairSingleA, sampleCount = 1,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vPairSingleA)
        )
        val singleB = ClusterCandidate(
            personId = "single_b", centroid = vPairSingleB, sampleCount = 1,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vPairSingleB)
        )
        val other = ClusterCandidate(
            personId = "other", centroid = vUnrelated, sampleCount = 5,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            exemplarEmbeddings = listOf(vUnrelated)
        )

        val cands = FaceClusteringEngine.findAdaFaceConsolidationCandidates(
            listOf(anchor, youthNeighbor, strandedSingle, singleA, singleB, other)
        )
        val keys = cands.map { FaceClusteringEngine.canonicalPairKey(it.targetPersonId, it.sourcePersonId) }.toSet()
        assertTrue(
            "Stranded adult singleton must reach LVFace-S despite anchor having linked youth proto & youth neighbor: $keys",
            FaceClusteringEngine.canonicalPairKey("anchor_553", "stranded_single") in keys
        )
        assertTrue(
            "1+1 AdaFace IR101 pair at 0.485 must reach LVFace-S (no dead zone): $keys",
            FaceClusteringEngine.canonicalPairKey("single_a", "single_b") in keys
        )
        assertTrue(
            "shouldAutoMergeWithLvFaceConsensus must allow AdaFace primarySim=0.365 with strong LVFace=0.58",
            FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(primarySim = 0.365f, lvFaceSim = 0.58f)
        )
    }

    @Test
    fun adaFaceYouthDeltaDriveBatchGuardAndAgeFlickerWorkCleanly() {
        val t0 = 1_748_353_400_000L
        val sceneBath = ByteArray(768) { if (it == 1) 120.toByte() else 0.toByte() }
        val sceneSki = ByteArray(768) { if (it == 2) 120.toByte() else 0.toByte() }

        // 1. Fake Drive batch-upload 2-second burst across unrelated scenes (bathtub vs skiing) MUST NOT merge!
        val vKidA = unitAxis(512, 0)
        val vKidB = unitAxis(512, 0, sim = 0.56f, altAxis = 1)
        val bathBaby = ClusterCandidate(
            personId = "bath", centroid = vKidA, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(vKidA),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0, sceneEmbedding = sceneBath))
        )
        val skiKid = ClusterCandidate(
            personId = "ski", centroid = vKidB, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 + 2_000L, maxPhotoEpochMs = t0 + 2_000L,
            exemplarEmbeddings = listOf(vKidB),
            recentMoments = listOf(RecentPhotoMoment(epochMs = t0 + 2_000L, sceneEmbedding = sceneSki))
        )
        assertTrue(
            "Unrelated Drive batch-upload photos 2s apart with sceneSim=0 must NOT merge via fake burst",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(bathBaby, skiKid)).isEmpty()
        )

        // 2. Real AdaFace YOUNG_CHILD + YOUNG_CHILD with 2 shared companions (sim=0.59) MUST auto-consolidate!
        val vSameKid = unitAxis(512, 0, sim = 0.59f, altAxis = 2)
        val child1 = ClusterCandidate(
            personId = "kid1", centroid = vKidA, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(vKidA),
            companionAdultCounts = mapOf("compA" to 1, "compB" to 1)
        )
        val child2 = ClusterCandidate(
            personId = "kid2", centroid = vSameKid, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 + 2_000L, maxPhotoEpochMs = t0 + 2_000L,
            exemplarEmbeddings = listOf(vSameKid),
            companionAdultCounts = mapOf("compA" to 1, "compB" to 1)
        )
        assertEquals(
            "AdaFace YOUNG_CHILD pair at 0.59 with 2 shared companions must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(child1, child2)).size
        )

        // 3. Established adult (n=553) <-> YOUNG_CHILD flicker (sim=0.653) MUST auto-consolidate!
        val vAdult = unitAxis(512, 20)
        val vFlickerYoung = unitAxis(512, 20, sim = 0.653f, altAxis = 21)
        val vFlickerInfant = unitAxis(512, 20, sim = 0.605f, altAxis = 22)
        val adult553 = ClusterCandidate(
            personId = "adult_553", centroid = vAdult, sampleCount = 553,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 - 80_000_000_000L, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(vAdult)
        )
        val youngFlicker = ClusterCandidate(
            personId = "young_flicker", centroid = vFlickerYoung, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 - 10_000_000_000L, maxPhotoEpochMs = t0 - 10_000_000_000L,
            exemplarEmbeddings = listOf(vFlickerYoung)
        )
        val infantFlicker = ClusterCandidate(
            personId = "infant_flicker", centroid = vFlickerInfant, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 - 10_000_000_000L, maxPhotoEpochMs = t0 - 10_000_000_000L,
            exemplarEmbeddings = listOf(vFlickerInfant)
        )
        assertEquals(
            "Established adult <-> 0.653 YOUNG_CHILD flicker must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(adult553, youngFlicker)).size
        )
        val infantPrompts = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(adult553, infantFlicker))
        assertEquals(
            "Solo 0.605 INFANT_OR_TODDLER <-> established adult must surface as AGE_PROGRESSION_BRIDGE prompt",
            1,
            infantPrompts.size
        )
    }

    @Test
    fun crossDimMammalPetMergesAndLargeCrowdChildSingletonDemotionWork() {
        val coatA = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 0)
        val coatB = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 1)
        val spatA = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 0)
        val spatB = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 1)
        val visA1152 = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 0)
        val visB1152 = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 1)
        val headCat = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0)
        val headCatMatch = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.74f, altAxis = 1)

        // 1376-d Hybrid Tabby Cat (n=21) vs 608-d misclassified Dog singleton (raw~0.76 in common 608-d, head=0.74, coat=0.86, spat=0.86)
        val tabby1376 = buildHybridCatVector(coatA, coatB, 1f, spatA, spatB, 1f, visA1152, visB1152, 1f)
        val dog608 = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM).apply {
            this[0] = 0.14f
            val cMix = FaceClusteringEngine.l2Normalize(FloatArray(coatA.size) { i -> coatA[i] * 0.86f + coatB[i] * 0.51f })
            val sMix = FaceClusteringEngine.l2Normalize(FloatArray(spatA.size) { i -> spatA[i] * 0.86f + spatB[i] * 0.51f })
            for (i in cMix.indices) this[PetRecognitionEngine.PET_BREED_SLOTS + i] = cMix[i] * 0.195f
            for (i in sMix.indices) this[PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS + i] = sMix[i] * 0.180f
            // 384-d DINO visual slice at cosine 0.74 with tabby's DINO slice
            this[PetRecognitionEngine.PET_EMBEDDING_DIM + 0] = 0.74f * 0.955f
            this[PetRecognitionEngine.PET_EMBEDDING_DIM + 1] = 0.672f * 0.955f
        }.let { FaceClusteringEngine.l2Normalize(it) }

        val tabbyCluster = ClusterCandidate(
            personId = "tabby_21", centroid = tabby1376, sampleCount = 21,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p1"), petHeadCentroid = headCat
        )
        val misclassifiedDog = ClusterCandidate(
            personId = "tabby_as_dog", centroid = dog608, sampleCount = 1,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            photoIds = setOf("p2"), petHeadCentroid = headCatMatch
        )
        val crossMerges = FaceClusteringEngine.findCrossSpeciesMisclassifiedPetMerges(
            petClusters = listOf(tabbyCluster, misclassifiedDog),
            photoLabelsByItemId = mapOf("p2" to "Dog,Pet")
        )
        assertEquals(
            "608-d misclassified Dog singleton matching 1376-d established Tabby (n=21) must auto-merge",
            1,
            crossMerges.size
        )

        // 8+-face school/crowd photo YOUNG_CHILD singleton (< 8.5% width) demotes cleanly when uncorroborated
        val vSchoolKid = unitAxis(512, 99)
        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "school_crowd_kid", faceId = "f1", itemId = "i1", embedding = vSchoolKid,
                    bboxLeft = 0.30f, bboxTop = 0.40f, bboxRight = 0.375f, bboxBottom = 0.50f,
                    qualityScore = 0.82f, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    photoActiveFaceCount = 10
                )
            ),
            referenceEmbeddings = listOf(vSchoolKid),
            totalIndexedPhotos = 100
        )
        assertEquals(listOf("school_crowd_kid"), demoted.map { it.personId })
    }

    @Test
    fun youthLvFaceConsensusProtectsLookalikesAndMergesConfirmedSameChild() {
        val t0 = 1_748_000_000_000L
        val vKid = unitAxis(512, 5)
        val vSameKid = unitAxis(512, 5, sim = 0.54f, altAxis = 6) // below single-model child auto threshold
        val vRivalKid = unitAxis(512, 5, sim = 0.51f, altAxis = 7) // rival within 0.03 -> must block!
        val vOther = unitAxis(512, 40)

        val kidA = ClusterCandidate(
            personId = "kid_a", centroid = vKid, sampleCount = 2,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(vKid)
        )
        val kidB = ClusterCandidate(
            personId = "kid_b", centroid = vSameKid, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 + 86_400_000L, maxPhotoEpochMs = t0 + 86_400_000L,
            exemplarEmbeddings = listOf(vSameKid)
        )
        val rivalKid = ClusterCandidate(
            personId = "kid_rival", centroid = vRivalKid, sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 + 86_400_000L, maxPhotoEpochMs = t0 + 86_400_000L,
            exemplarEmbeddings = listOf(vRivalKid)
        )
        val other = ClusterCandidate(
            personId = "kid_other", centroid = vOther, sampleCount = 2,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(vOther)
        )

        val clearCands = FaceClusteringEngine.findLvFaceYouthConsolidationCandidates(listOf(kidA, kidB, other))
        assertEquals(1, clearCands.size)
        assertEquals("kid_a", clearCands[0].targetPersonId)
        assertEquals("kid_b", clearCands[0].sourcePersonId)

        // Rival lookalike within 0.085 margin must block LVFace youth candidate!
        assertTrue(
            "Ambiguous youth rival near-tie must block LVFace youth candidate",
            FaceClusteringEngine.findLvFaceYouthConsolidationCandidates(listOf(kidA, kidB, rivalKid)).isEmpty()
        )

        // Strict ViT + CNN consensus: strong ViT (0.58) merges; weak ViT (0.49) stays separate!
        assertTrue(FaceClusteringEngine.shouldAutoMergeYouthWithLvFaceConsensus(0.54f, 0.58f))
        assertTrue(!FaceClusteringEngine.shouldAutoMergeYouthWithLvFaceConsensus(0.54f, 0.49f))
        assertTrue(FaceClusteringEngine.shouldAutoMergeYouthWithLvFaceConsensus(0.52f, 0.53f, sharedCompanions = 2))
        // Infants require stricter consensus (0.60 ViT)
        assertTrue(!FaceClusteringEngine.shouldAutoMergeYouthWithLvFaceConsensus(0.54f, 0.57f, isInfant = true))
        assertTrue(FaceClusteringEngine.shouldAutoMergeYouthWithLvFaceConsensus(0.56f, 0.62f, isInfant = true))
    }

    @Test
    fun syntheticDriveBatchUploadGuardFolderYearHintsAnd32EraPrototypesWork() {
        val batchHourEpoch = 1_748_353_400_000L // May 27, 2025 upload hour
        val probes = buildList {
            // 25 undated Drive files all uploaded in the same hour -> synthetic!
            for (i in 0 until 25) {
                add(com.luminagallery.drive.data.local.MediaDateResolver.BatchUploadDateProbe("drive_$i", batchHourEpoch + i * 2_000L, false))
            }
            // 1 real EXIF file in that same hour -> NOT synthetic!
            add(com.luminagallery.drive.data.local.MediaDateResolver.BatchUploadDateProbe("exif_real", batchHourEpoch + 5_000L, true))
            // 2 undated files in a completely different month -> NOT a batch spike!
            add(com.luminagallery.drive.data.local.MediaDateResolver.BatchUploadDateProbe("normal_1", batchHourEpoch - 60L * 86_400_000L, false))
            add(com.luminagallery.drive.data.local.MediaDateResolver.BatchUploadDateProbe("normal_2", batchHourEpoch - 60L * 86_400_000L, false))
        }
        val synthetic = com.luminagallery.drive.data.local.MediaDateResolver.detectSyntheticBatchUploadItemIds(probes)
        assertEquals(25, synthetic.size)
        assertTrue("drive_0" in synthetic)
        assertTrue("exif_real" !in synthetic)
        assertTrue("normal_1" !in synthetic)

        // Folder-name year hints
        val winter2015 = com.luminagallery.drive.data.local.MediaDateResolver.parseFolderYearHint("Wintersport 2015")
        val july2014 = com.luminagallery.drive.data.local.MediaDateResolver.parseFolderYearHint("2014-07 Frankrijk")
        val noYear = com.luminagallery.drive.data.local.MediaDateResolver.parseFolderYearHint("Camera Roll")
        assertTrue("Folder 'Wintersport 2015' must yield 2015 epoch", winter2015 != null && winter2015 > 1_420_000_000_000L)
        assertTrue("Folder '2014-07 Frankrijk' must yield July 2014 epoch", july2014 != null && july2014 < winter2015!!)
        assertNull("Folder without year must return null", noYear)

        // Era-balanced 32-prototype bank protects 2017 era when 2025-2026 selfies fill all 32 slots!
        val year2017 = 1_500_000_000_000L
        val year2026 = 1_780_000_000_000L
        val oldEraVec = unitAxis(512, 0)
        var bank = listOf(
            FacePrototype(oldEraVec, FaceClusteringEngine.FaceAgeBand.STANDARD, year2017, year2017, sampleCount = 2)
        )
        for (k in 1..34) {
            // 34 distinct 2026 looks -> bank stays capped at 32 and preserves 2017 era prototype!
            val vec2026 = unitAxis(512, k, sim = 0.85f, altAxis = k + 50)
            bank = FaceClusteringEngine.updatePrototypeBank(
                existing = bank,
                newEmbedding = vec2026,
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                photoEpochMs = year2026 + k * 86_400_000L
            )
        }
        assertEquals(32, bank.size)
        assertTrue(
            "2017 era prototype must survive when 2026 selfies compact among themselves",
            bank.any { FaceClusteringEngine.cosineSimilarity(it.embedding, oldEraVec) >= 0.98f }
        )
    }

    @Test
    fun hybridRabbitCoatBoostBimodalClusterDetectionAndQwenPosterPolicyWork() {
        val coatA = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 0)
        val coatB = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 1)
        val spatA = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 0)
        val spatB = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 1)
        val visA = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 0)
        val visB = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 1)
        val headA = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0)
        val headMatch = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.723f, altAxis = 1)

        // Exact 10k audit PET_RABBIT split: raw ~ 0.757, head = 0.723, coat = 0.870, spat = 0.850 -> must auto-merge!
        val rab1 = buildHybridCatVector(coatA, coatB, 1f, spatA, spatB, 1f, visA, visB, 1f)
        val rab2 = buildHybridCatVector(coatA, coatB, 0.870f, spatA, spatB, 0.850f, visA, visB, 0.750f)
        val rClusterA = ClusterCandidate(
            personId = "rab_3", centroid = rab1, sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_RABBIT, photoIds = setOf("r1", "r2", "r3"),
            petHeadCentroid = headA
        )
        val rClusterB = ClusterCandidate(
            personId = "rab_1", centroid = rab2, sampleCount = 1,
            entityKind = PersonClusterEntity.KIND_PET_RABBIT, photoIds = setOf("r4"),
            petHeadCentroid = headMatch
        )
        assertEquals(
            "Hybrid PET_RABBIT split at raw~0.757, head=0.723, coat=0.870 must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(rClusterA, rClusterB)).size
        )

        // Bimodal mixed-cluster catch: 12 main-person faces + 3 unbridged wrong-person faces (distinct
        // person at cosine 0.20 to main, matching each other at 1.0 -> LOO simToCore ~ 0.349 < 0.37)
        // MUST be surfaced in findUncertainFacesInCluster!
        val vMain = unitAxis(512, 10)
        val vWrong = unitAxis(512, 10, sim = 0.20f, altAxis = 11)
        val mixedFaces = buildList {
            for (i in 0 until 12) {
                add(FaceClusteringEngine.ClusterMemberFace("m_$i", "im_$i", vMain, 0.85f, isUserConfirmed = false))
            }
            for (i in 0 until 3) {
                add(FaceClusteringEngine.ClusterMemberFace("w_$i", "iw_$i", vWrong, 0.80f, isUserConfirmed = false))
            }
        }
        val uncertain = FaceClusteringEngine.findUncertainFacesInCluster(mixedFaces)
        assertTrue(
            "Unbridged 3-photo wrong-person minority sub-cluster must surface in uncertain audit: $uncertain",
            uncertain.any { it.faceId.startsWith("w_") }
        )

        // Qwen poster/printed-face verifier conservative policy
        assertTrue(QwenRoleReasonerCore.shouldRemovePrintedFaceCluster(listOf(0.06f, 0.11f)))
        assertTrue(!QwenRoleReasonerCore.shouldRemovePrintedFaceCluster(listOf(0.08f, 0.45f)))
        assertTrue(!QwenRoleReasonerCore.shouldRemovePrintedFaceCluster(emptyList()))
        assertEquals(0.85f, QwenRoleReasonerCore.parsePosterJudgeLogprobsResponse("{\"real\":\"yes\"}", null)!!, 1e-4f)
        assertEquals(0.15f, QwenRoleReasonerCore.parsePosterJudgeLogprobsResponse("{\"real\":\"no\"}", null)!!, 1e-4f)
    }

    @Test
    fun householdTabbyAndTuxedoCatsStayStrictlySeparateAcrossConsolidationQwenAndAutoSplit() {
        val coatA = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 0)
        val coatB = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 1)
        val spatA = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 0)
        val spatB = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 1)
        val visA = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 0)
        val visB = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 1)
        val headA = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0)
        val headCross = unitAxis(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, sim = 0.695f, altAxis = 1)
        val t0 = 1_763_659_413_000L

        // Exact real-phone Tabby (n=21) vs Tuxedo (n=5): centroidSim ~ 0.71, headSim = 0.695,
        // coatSim = 0.716, spatial = 0.853, photographed 37 seconds apart in the same room!
        val tabbyVec = buildHybridCatVector(coatA, coatB, 1f, spatA, spatB, 1f, visA, visB, 1f)
        val tuxedoVec = buildHybridCatVector(coatA, coatB, 0.716f, spatA, spatB, 0.853f, visA, visB, 0.690f)
        val sameScene = ByteArray(768) { if (it == 3) 120.toByte() else 0.toByte() }
        val tabbyCluster = ClusterCandidate(
            personId = "tabby_21", centroid = tabbyVec, sampleCount = 21,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p_t1", "p_t2"),
            exemplarEmbeddings = listOf(tabbyVec),
            petHeadCentroid = headA,
            recentMoments = listOf(RecentPhotoMoment(t0, albumId = "Camera", fileName = "IMG_20261120_182333.jpg", sceneEmbedding = sameScene))
        )
        val tuxedoCluster = ClusterCandidate(
            personId = "tuxedo_5", centroid = tuxedoVec, sampleCount = 5,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p_x1", "p_x2"),
            exemplarEmbeddings = listOf(tuxedoVec),
            petHeadCentroid = headCross,
            recentMoments = listOf(RecentPhotoMoment(t0 + 37_000L, albumId = "Camera", fileName = "IMG_20261120_182411.jpg", sceneEmbedding = sameScene))
        )

        // 1. Neither pairwise nor global-graph consolidation may merge Tabby + Tuxedo even 37s apart in same room!
        assertTrue(
            "Household Tabby (21) and Tuxedo (5) at coat=0.716 must NEVER auto-consolidate",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(tabbyCluster, tuxedoCluster)).isEmpty()
        )
        assertTrue(
            "Global graph consolidation must NEVER merge Tabby (21) and Tuxedo (5)",
            FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(tabbyCluster, tuxedoCluster)).isEmpty()
        )

        // 2. Qwen Pair Judge must NEVER silently AUTO_MERGE two established cats OR any pet with coat < 0.80!
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(
                pSame = 0.90f, isPet = true, isCrossAgeOrMultiYearBridge = false,
                rawSim = 0.68f, hasSamePhotoConflict = false,
                petCoatSim = 0.716f, isEstablishedMultiPetPair = true
            )
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(
                pSame = 0.85f, isPet = true, isCrossAgeOrMultiYearBridge = false,
                rawSim = 0.68f, hasSamePhotoConflict = false,
                petCoatSim = 0.72f, isEstablishedMultiPetPair = false
            )
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.AUTO_MERGE,
            QwenRoleReasonerCore.decidePairJudgeVerdict(
                pSame = 0.85f, isPet = true, isCrossAgeOrMultiYearBridge = false,
                rawSim = 0.68f, hasSamePhotoConflict = false,
                petCoatSim = 0.91f, isEstablishedMultiPetPair = false
            )
        )

        // 3. Bimodal auto-split MUST cleanly separate a merged Tabby (12) + Tuxedo (5) cluster back into 12 & 5!
        val coatC = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 2)
        val visC = unitAxis(PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS, 2)
        val mergedCatFaces = buildList {
            for (i in 0 until 12) {
                val v = buildHybridCatVector(coatA, coatC, 0.96f, spatA, spatB, 0.95f, visA, visC, 0.94f)
                add(FaceClusteringEngine.ClusterMemberFace("tab_$i", "it_$i", v, 0.88f, isUserConfirmed = false))
            }
            for (i in 0 until 5) {
                val v = buildHybridCatVector(coatA, coatB, 0.70f, spatA, spatB, 0.85f, visA, visB, 0.68f)
                add(FaceClusteringEngine.ClusterMemberFace("tux_$i", "ix_$i", v, 0.86f, isUserConfirmed = false))
            }
        }
        val split = FaceClusteringEngine.findBimodalCatClusterSplit(mergedCatFaces)
        assertTrue("Accidentally merged Tabby + Tuxedo cluster must auto-split cleanly", split != null)
        assertEquals(12, split!!.first.size)
        assertEquals(5, split.second.size)
        assertTrue(split.first.all { it.startsWith("tab_") })
        assertTrue(split.second.all { it.startsWith("tux_") })

        // 4. A single real cat (all coatSim >= 0.86) must NEVER be split!
        val singleCatFaces = (0 until 12).map { i ->
            val v = buildHybridCatVector(coatA, coatB, if (i < 6) 0.98f else 0.88f, spatA, spatB, 0.90f, visA, visB, 0.82f)
            FaceClusteringEngine.ClusterMemberFace("same_$i", "is_$i", v, 0.85f, isUserConfirmed = false)
        }
        assertNull("Single real cat must never be falsely split", FaceClusteringEngine.findBimodalCatClusterSplit(singleCatFaces))
    }

    @Test
    fun petV2OpenNoodleAndMegaDescriptorBGroupCatsAndDogsAndRescueCrossSpecies() {
        // 1. "PHD2" 512-d OpenNoodle-B Q4 head codec round-trips cleanly & stays isolated from human torso
        val head512 = unitAxis(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, 7, sim = 0.80f, altAxis = 19)
        val blob512 = PetRecognitionEngine.encodePetHeadEmbedding(head512)
        assertEquals(4 + 512, blob512.size)
        assertTrue(PetRecognitionEngine.isPetHeadBlob(blob512))
        assertNull(FaceClusteringEngine.decodeTorsoDescriptor(blob512))
        val decoded512 = PetRecognitionEngine.decodePetHeadEmbedding(blob512)
        assertNotNull(decoded512)
        assertTrue(FaceClusteringEngine.cosineSimilarity(head512, decoded512!!) >= 0.998f)

        fun mix(a: FloatArray, b: FloatArray, cos: Float): FloatArray {
            val s = kotlin.math.sqrt((1f - cos * cos).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(a.size) { i -> a[i] * cos + b[i] * s })
        }

        val coatA = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 0)
        val coatB = unitAxis(PetRecognitionEngine.PET_COAT_SLOTS, 1)
        val spatA = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 0)
        val spatB = unitAxis(PetRecognitionEngine.PET_SPATIAL_SLOTS, 1)
        val onA = unitAxis(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, 0)
        val onB = unitAxis(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, 1)
        val mbA = unitAxis(PetRecognitionEngine.PET_MEGADESCRIPTOR_B_VISUAL_SLOTS, 0)
        val mbB = unitAxis(PetRecognitionEngine.PET_MEGADESCRIPTOR_B_VISUAL_SLOTS, 1)

        fun buildV2Cat(coatCos: Float, spatCos: Float, onCos: Float, mbCos: Float): FloatArray {
            val vis = PetVisualEmbeddingEngine.fusePetV2OpenNoodleAndMegaB(
                mix(onA, onB, onCos),
                mix(mbA, mbB, mbCos)
            )
            return PetRecognitionEngine.buildDeepPetEmbedding(
                species = PetSpecies.CAT,
                probs = FloatArray(1000).apply { this[281] = 0.9f },
                coatDescriptor = mix(coatA, coatB, coatCos),
                spatialDescriptor = mix(spatA, spatB, spatCos),
                visualEmbedding = vis
            )
        }

        fun buildV2Dog(coatCos: Float, spatCos: Float, onCos: Float): FloatArray =
            PetRecognitionEngine.buildDeepPetEmbedding(
                species = PetSpecies.DOG,
                probs = FloatArray(1000).apply { this[207] = 0.9f },
                coatDescriptor = mix(coatA, coatB, coatCos),
                spatialDescriptor = mix(spatA, spatB, spatCos),
                visualEmbedding = mix(onA, onB, onCos)
            )

        val tabbyAnchor = buildV2Cat(1f, 1f, 1f, 1f)
        assertEquals(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM, tabbyAnchor.size)
        val headBase = unitAxis(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, 0)
        val tabbyCand = ClusterCandidate(
            personId = "tabby_v2",
            centroid = tabbyAnchor,
            sampleCount = 4,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("c1", "c2", "c3", "c4"),
            exemplarEmbeddings = listOf(tabbyAnchor),
            prototypes = listOf(FacePrototype(tabbyAnchor, FaceClusteringEngine.FaceAgeBand.STANDARD, 1000L, 4000L, 4)),
            petHeadCentroid = headBase,
            petHeadPrototypes = listOf(headBase)
        )

        // 2. Same tabby cat (onCos=0.56, mbCos=0.48, coat 0.85, head 0.52) matches online!
        val tabbySame = buildV2Cat(coatCos = 0.85f, spatCos = 0.80f, onCos = 0.56f, mbCos = 0.48f)
        val sameHead = unitAxis(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, 0, sim = 0.52f, altAxis = 3)
        val onlineMatch = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetSpecies.CAT,
            embedding = tabbySame,
            candidates = listOf(tabbyCand),
            context = PhotoMatchContext(petHeadEmbedding = sameHead)
        )
        assertEquals("tabby_v2", onlineMatch?.personId)

        // 2b. Dual-Backbone Cat Breed-Collapse Veto: purebred lookalike cat with high OpenNoodle-B
        //     (0.78) but low MegaDescriptor-B (0.34) MUST be blocked!
        val purebredLookalike = buildV2Cat(coatCos = 0.72f, spatCos = 0.68f, onCos = 0.78f, mbCos = 0.34f)
        assertNull(
            "Purebred lookalike cat (OpenNoodle=0.78, MegaB=0.34) must be vetoed by Dual-Backbone Cat Guard",
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetSpecies.CAT,
                embedding = purebredLookalike,
                candidates = listOf(tabbyCand)
            )
        )

        // 3. Tuxedo cat (visual ~0.34, coat 0.68, head 0.28) MUST NOT match online or consolidate!
        val tuxedoVec = buildV2Cat(coatCos = 0.68f, spatCos = 0.65f, onCos = 0.36f, mbCos = 0.24f)
        val tuxedoHead = unitAxis(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, 0, sim = 0.28f, altAxis = 5)
        assertNull(
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetSpecies.CAT,
                embedding = tuxedoVec,
                candidates = listOf(tabbyCand),
                context = PhotoMatchContext(petHeadEmbedding = tuxedoHead)
            )
        )
        val tuxCand = ClusterCandidate(
            personId = "tux_v2",
            centroid = tuxedoVec,
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("x1", "x2", "x3"),
            exemplarEmbeddings = listOf(tuxedoVec),
            petHeadCentroid = tuxedoHead,
            petHeadPrototypes = listOf(tuxedoHead)
        )
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(tabbyCand, tuxCand)).isEmpty())

        // 4. 736-d OpenNoodle-B Q4 Dogs match same dog (~0.66) & reject different dog (~0.38)
        val dogAnchor = buildV2Dog(1f, 1f, 1f)
        assertEquals(PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM, dogAnchor.size)
        val dogCand = ClusterCandidate(
            personId = "dog_v2",
            centroid = dogAnchor,
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            photoIds = setOf("d1", "d2", "d3"),
            exemplarEmbeddings = listOf(dogAnchor),
            prototypes = listOf(FacePrototype(dogAnchor, FaceClusteringEngine.FaceAgeBand.STANDARD, 1000L, 3000L, 3))
        )
        val sameDog = buildV2Dog(coatCos = 0.78f, spatCos = 0.74f, onCos = 0.66f)
        val diffDog = buildV2Dog(coatCos = 0.65f, spatCos = 0.60f, onCos = 0.38f)
        assertEquals("dog_v2", PetRecognitionEngine.findBestMatchingPetCluster(PetSpecies.DOG, sameDog, listOf(dogCand))?.personId)
        assertNull(PetRecognitionEngine.findBestMatchingPetCluster(PetSpecies.DOG, diffDog, listOf(dogCand)))

        // 5. Cross-species 736-d Dog <-> 1,760-d Cat rescue shares the exact 512-d OpenNoodle-B slice!
        val catMislabeledAsDog = buildV2Dog(coatCos = 0.88f, spatCos = 0.84f, onCos = 0.74f)
        val rescue = PetRecognitionEngine.findCrossSpeciesEstablishedPetRescue(
            detectedSpecies = PetSpecies.DOG,
            embedding = catMislabeledAsDog,
            candidates = listOf(tabbyCand),
            minEstablishedSamples = 2
        )
        assertNotNull("Cat mislabeled as 736-d Dog must rescue cleanly into 1,760-d Cat via shared OpenNoodle-B subspace", rescue)
        assertEquals("tabby_v2", rescue!!.personId)
        assertEquals(PetSpecies.CAT, rescue.targetSpecies)
        assertEquals(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM, rescue.alignedEmbedding.size)

        // 6. Legacy Mega-T is auto-pruned once MegaDescriptor-B Q4 activates while active v2 models stay intact
        val tmpDir = kotlin.io.path.createTempDirectory("lumina_pet_v2_prune").toFile()
        try {
            val legacyMegaT = java.io.File(tmpDir, PetVisualEmbeddingEngine.MEGADESCRIPTOR_ASSET_NAME).apply { writeText("old") }
            val newOpenNoodle = java.io.File(tmpDir, PetVisualEmbeddingEngine.OPEN_NOODLE_BASE_Q4_ASSET_NAME).apply { writeText("new1") }
            val newMegaB = java.io.File(tmpDir, PetVisualEmbeddingEngine.MEGADESCRIPTOR_B_Q4_ASSET_NAME).apply { writeText("new2") }
            val stale = SmartRecognitionManager.listStaleModelFilesToDelete(
                modelsDir = tmpDir,
                activeModelNames = setOf(
                    PetVisualEmbeddingEngine.DINOV2_ASSET_NAME,
                    PetVisualEmbeddingEngine.OPEN_NOODLE_BASE_Q4_ASSET_NAME,
                    PetVisualEmbeddingEngine.MEGADESCRIPTOR_B_Q4_ASSET_NAME
                )
            )
            assertEquals(listOf(legacyMegaT.name), stale.map { it.name })
            assertTrue(newOpenNoodle.name !in stale.map { it.name })
            assertTrue(newMegaB.name !in stale.map { it.name })
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun petFaceAlignmentEngineDecodesSimCcAlignsTiltedAndUpsideDownAndSkipsHiddenFaces() {
        // 1. Exact SimCC decoding with MMPose 1.25x padding un-letterboxing (200x200 image -> 256 canvas)
        val bins = 512
        val simccX = FloatArray(4 * bins) { -5f }
        val simccY = FloatArray(4 * bins) { -5f }
        // scale = (256 / 1.25) / 200 = 1.024, nw = 205, dx = 25, dy = 25
        val scale = 256f / 1.25f / 200f
        val dx = 25
        val dy = 25
        fun putPeak(kp: Int, origX: Float, origY: Float, conf: Float) {
            val bx = ((origX * scale + dx) * 2f).toInt().coerceIn(0, bins - 1)
            val by = ((origY * scale + dy) * 2f).toInt().coerceIn(0, bins - 1)
            simccX[kp * bins + bx] = conf
            simccY[kp * bins + by] = conf
        }
        putPeak(0, 120f, 80f, 1.30f) // Left Eye (viewer right)
        putPeak(1, 80f, 80f, 1.35f)  // Right Eye (viewer left)
        putPeak(2, 100f, 105f, 1.20f) // Nose below eyes
        putPeak(3, 100f, 145f, 0.90f) // Neck
        val decoded = PetFaceAlignmentEngine.decodeSimCcLandmarks(simccX, simccY, bins, scale, dx, dy)
        assertNotNull(decoded)
        assertEquals(120f, decoded!!.leftEye.x, 1.0f)
        assertEquals(80f, decoded.rightEye.x, 1.0f)
        assertEquals(105f, decoded.nose.y, 1.0f)
        assertEquals(1.30f, decoded.leftEye.confidence, 0.01f)

        // 2. Upright frontal pet -> angle ~ 0°, centered at eye midpoint (100, 80)
        val upright = PetFaceAlignmentEngine.computeAlignedFaceTransform(decoded, 200, 200)
        assertNotNull(upright)
        assertEquals(100f, upright!!.centerX, 1.0f)
        assertEquals(80f, upright.centerY, 1.0f)
        assertEquals(0f, upright.angleRad, 0.03f)
        assertTrue(!upright.isProfileFallback)

        // 3. Tilted 45° sideways cat (re=(80,60), le=(110,90), nose=(75,95)) -> angle ~ +45° (+pi/4)
        val tilted = PetFaceAlignmentEngine.PetFaceLandmarks(
            leftEye = PetFaceAlignmentEngine.PetLandmarkPoint(110f, 90f, 1.1f),
            rightEye = PetFaceAlignmentEngine.PetLandmarkPoint(80f, 60f, 1.1f),
            nose = PetFaceAlignmentEngine.PetLandmarkPoint(75f, 95f, 1.0f),
            neck = PetFaceAlignmentEngine.PetLandmarkPoint(50f, 120f, 0.8f)
        )
        val tiltedTx = PetFaceAlignmentEngine.computeAlignedFaceTransform(tilted, 200, 200)
        assertNotNull(tiltedTx)
        assertEquals(Math.PI.toFloat() / 4f, tiltedTx!!.angleRad, 0.03f)

        // 4. Upside-down cat (nose ABOVE eyes in raw pixels!) -> flips 180° so nose ends up below eyes!
        val upsideDown = PetFaceAlignmentEngine.PetFaceLandmarks(
            leftEye = PetFaceAlignmentEngine.PetLandmarkPoint(120f, 120f, 1.1f),
            rightEye = PetFaceAlignmentEngine.PetLandmarkPoint(80f, 120f, 1.1f),
            nose = PetFaceAlignmentEngine.PetLandmarkPoint(100f, 92f, 1.05f),
            neck = PetFaceAlignmentEngine.PetLandmarkPoint(100f, 60f, 0.8f)
        )
        val flippedTx = PetFaceAlignmentEngine.computeAlignedFaceTransform(upsideDown, 200, 200)
        assertNotNull(flippedTx)
        assertEquals(Math.PI.toFloat(), kotlin.math.abs(flippedTx!!.angleRad), 0.05f)

        // 5. True side-profile (1 eye + nose visible) -> clean profile fallback box
        val profile = PetFaceAlignmentEngine.PetFaceLandmarks(
            leftEye = PetFaceAlignmentEngine.PetLandmarkPoint(110f, 80f, 0.95f),
            rightEye = PetFaceAlignmentEngine.PetLandmarkPoint(90f, 80f, 0.20f),
            nose = PetFaceAlignmentEngine.PetLandmarkPoint(132f, 96f, 0.90f),
            neck = PetFaceAlignmentEngine.PetLandmarkPoint(95f, 130f, 0.70f)
        )
        val profTx = PetFaceAlignmentEngine.computeAlignedFaceTransform(profile, 200, 200)
        assertNotNull(profTx)
        assertTrue(profTx!!.isProfileFallback)
        assertTrue(profTx.profileRight > profTx.profileLeft + 20f)

        // 6. Curled-up / back-only / overhead-tail cat (low eye & nose confidence) -> MUST return null!
        val hiddenFace = PetFaceAlignmentEngine.PetFaceLandmarks(
            leftEye = PetFaceAlignmentEngine.PetLandmarkPoint(80f, 80f, 0.28f),
            rightEye = PetFaceAlignmentEngine.PetLandmarkPoint(110f, 82f, 0.22f),
            nose = PetFaceAlignmentEngine.PetLandmarkPoint(95f, 100f, 0.19f),
            neck = PetFaceAlignmentEngine.PetLandmarkPoint(95f, 130f, 0.35f)
        )
        assertNull(
            "Hidden/curled-up pet faces must return null so fur/blanket crops never pollute head prototypes",
            PetFaceAlignmentEngine.computeAlignedFaceTransform(hiddenFace, 200, 200)
        )

        // 7. Geometrically impossible nose (> 45% of image away from eyes) -> MUST return null!
        val bogusNose = PetFaceAlignmentEngine.PetFaceLandmarks(
            leftEye = PetFaceAlignmentEngine.PetLandmarkPoint(110f, 30f, 0.80f),
            rightEye = PetFaceAlignmentEngine.PetLandmarkPoint(90f, 30f, 0.80f),
            nose = PetFaceAlignmentEngine.PetLandmarkPoint(100f, 180f, 0.75f),
            neck = PetFaceAlignmentEngine.PetLandmarkPoint(100f, 190f, 0.60f)
        )
        assertNull(PetFaceAlignmentEngine.computeAlignedFaceTransform(bogusNose, 200, 200))
    }

    @Test
    fun multiSelectCombineIntoExistingRanksTargetsFromHighestToLowestMatch() {
        fun axisVec(axis: Int, simToAxis0: Float = 0f, dim: Int = 512): FloatArray {
            val v = FloatArray(dim)
            if (axis == 0) {
                v[0] = 1f
            } else {
                v[0] = simToAxis0
                v[axis] = sqrt((1f - simToAxis0 * simToAxis0).coerceAtLeast(0f))
            }
            return FaceClusteringEngine.l2Normalize(v)
        }
        fun summary(id: String, name: String, count: Int, photos: Set<String>) = PersonSummary(
            personId = id,
            name = name,
            coverCropPath = null,
            photoCount = count,
            photoIds = photos,
            isHidden = false,
            isFavorite = false,
            coverPhotoId = photos.firstOrNull(),
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        fun entity(id: String, name: String, count: Int, vec: FloatArray) = PersonClusterEntity(
            personId = id,
            name = name,
            centroidBlob = FaceClusteringEngine.encodeEmbedding(vec),
            sampleCount = count,
            updatedAtEpochMs = 1_700_000_000_000L,
            entityKind = PersonClusterEntity.KIND_HUMAN
        )

        // Two selected unnamed single-photo clusters belonging to the same person (near axis 0)
        val sel1 = summary("sel1", "", 1, setOf("p1"))
        val sel2 = summary("sel2", "", 1, setOf("p2"))
        // Three existing target people: high match (0.76), medium match (0.44), unrelated (0.08)
        val targetBest = summary("mom", "Mom", 25, setOf("m1", "m2"))
        val targetMid = summary("aunt", "Aunt", 12, setOf("a1"))
        val targetLow = summary("friend", "Friend", 40, setOf("f1"))

        val rawEntities = listOf(
            entity("sel1", "", 1, axisVec(1, simToAxis0 = 0.85f)),
            entity("sel2", "", 1, axisVec(2, simToAxis0 = 0.82f)),
            entity("mom", "Mom", 25, axisVec(0)),
            entity("aunt", "Aunt", 12, axisVec(3, simToAxis0 = 0.44f)),
            entity("friend", "Friend", 40, axisVec(4, simToAxis0 = 0.08f))
        )

        val ranked = buildRankedCombineCandidatesForMultiple(
            sources = listOf(sel1, sel2),
            sameKindOthers = listOf(targetLow, targetMid, targetBest), // intentionally unsorted input!
            rawPersons = rawEntities,
            allFaces = emptyList(),
            rejectedPairs = emptySet()
        )
        assertEquals(listOf("mom", "aunt", "friend"), ranked.map { it.person.personId })
        assertEquals(FaceClusteringEngine.CombineMatchTier.STRONG, ranked[0].tier)
        assertTrue(ranked[0].visualSimilarity > ranked[1].visualSimilarity)
        assertTrue(ranked[1].visualSimilarity > ranked[2].visualSimilarity)
    }
}
