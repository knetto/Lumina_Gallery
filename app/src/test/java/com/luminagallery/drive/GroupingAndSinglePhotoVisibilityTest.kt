package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class GroupingAndSinglePhotoVisibilityTest {

    private fun arcVec(vararg weights: Pair<Int, Float>): FloatArray {
        val v = FloatArray(512)
        for ((idx, w) in weights) v[idx] = w
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun dinoPetVec(
        visualAxis: Int,
        visualSecondary: Int? = null,
        visualSecondaryWeight: Float = 0f,
        coatLumaWeight: Float = 0.25f,
        coatAltLuma: Boolean = false
    ): FloatArray {
        val v = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM)
        val breedIdx = 281 // domestic cat class slot in 118-slot range (relative)
        v[breedIdx.coerceAtMost(PetRecognitionEngine.PET_BREED_SLOTS - 1)] = 0.15f
        val coatBase = PetRecognitionEngine.PET_BREED_SLOTS
        if (!coatAltLuma) {
            v[coatBase + 2] = coatLumaWeight
            v[coatBase + 26] = coatLumaWeight
        } else {
            v[coatBase + 14] = coatLumaWeight
            v[coatBase + 34] = coatLumaWeight
        }
        val spatialBase = PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS
        v[spatialBase] = 0.2f
        val visStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        v[visStart + visualAxis] = 1f
        if (visualSecondary != null && visualSecondaryWeight > 0f) {
            v[visStart + visualSecondary] = visualSecondaryWeight
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    @Test
    fun sameWindow512DimInfantFragmentsAutoConsolidateWhileLegacyOrOldInfantsStayIsolated() {
        val base = arcVec(0 to 0.94f, 1 to sqrt(1f - 0.94f * 0.94f))
        val axis0 = arcVec(0 to 1f)
        val t0 = 1_715_000_000_000L
        val day = 86_400_000L

        val boyA = FaceClusteringEngine.ClusterCandidate(
            personId = "boy_a",
            centroid = axis0,
            sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0,
            photoIds = setOf("img1"),
            exemplarEmbeddings = listOf(axis0)
        )
        val boyB = FaceClusteringEngine.ClusterCandidate(
            personId = "boy_b",
            centroid = base,
            sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = t0 + 3 * day,
            maxPhotoEpochMs = t0 + 3 * day,
            photoIds = setOf("img2"),
            exemplarEmbeddings = listOf(base)
        )
        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(boyA, boyB))
        assertEquals(1, merges.size)
        val graphGroups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(boyA, boyB))
        assertEquals(1, graphGroups.size)

        // > 14 days apart must NOT auto-merge for infants
        val boyLater = boyB.copy(minPhotoEpochMs = t0 + 30 * day, maxPhotoEpochMs = t0 + 30 * day)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(boyA, boyLater)).isEmpty())

        // Cross-era 1-photo singleton STANDARD <-> YOUNG_CHILD within 180d at 0.94 auto-merges cleanly,
        // while unlinked multi<->singleton STANDARD <-> YOUNG_CHILD still stays protected!
        val youngChild = boyB.copy(
            personId = "child_same",
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0 + 40 * day,
            maxPhotoEpochMs = t0 + 40 * day
        )
        val standardSingle = boyA.copy(
            personId = "std_same",
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            sampleCount = 1,
            photoIds = setOf("p1")
        )
        val preTeenMerges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(standardSingle, youngChild))
        assertEquals(1, preTeenMerges.size)
        val standardMulti = standardSingle.copy(sampleCount = 3, photoIds = setOf("p1", "p2", "p3"))
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(standardMulti, youngChild)).isEmpty())
    }

    @Test
    fun splitFragmentsDoNotSelfBlockPhotoAssignmentWhileTrueRivalsStillBlock() {
        val axis0 = arcVec(0 to 1f)
        val fragA = FaceClusteringEngine.ClusterCandidate(
            personId = "fragA",
            centroid = axis0,
            sampleCount = 2,
            photoIds = setOf("p1", "p2"),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(axis0, sampleCount = 2))
        )
        val fragB = FaceClusteringEngine.ClusterCandidate(
            personId = "fragB",
            centroid = arcVec(0 to 0.96f, 2 to 0.28f),
            sampleCount = 1,
            photoIds = setOf("p3")
        )
        // New photo matches fragA at ~0.95 — must NOT abort just because unmerged fragB also looks identical!
        val matched = FaceClusteringEngine.findBestMatchingCluster(
            embedding = arcVec(0 to 0.95f, 3 to 0.31f),
            candidates = listOf(fragA, fragB)
        )
        assertEquals("fragA", matched?.personId)

        // Confirmed co-occurring twins still reject unambiguously!
        val twinA = fragA.copy(personId = "twinA", isNamed = true, photoIds = setOf("shared"))
        val twinB = fragB.copy(personId = "twinB", isNamed = true, photoIds = setOf("shared"))
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = arcVec(0 to 0.95f, 3 to 0.31f),
                candidates = listOf(twinA, twinB)
            )
        )
    }

    @Test
    fun diverseBirdsAndCatsConsolidateWhileDistinctCoatsStaySeparate() {
        val birdKind = PersonClusterEntity.KIND_PET_BIRD
        val ex1 = dinoPetVec(0, 1, 0.35f)
        val ex2 = dinoPetVec(0, 2, 0.35f)
        val ex3 = dinoPetVec(0, 3, 0.38f)
        val ex4 = dinoPetVec(0, 4, 0.38f)
        val birdA = FaceClusteringEngine.ClusterCandidate(
            personId = "bird_a",
            centroid = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(ex1, ex2)),
            sampleCount = 4,
            entityKind = birdKind,
            photoIds = setOf("b1", "b2", "b3", "b4"),
            exemplarEmbeddings = listOf(ex1, ex2),
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(ex1, sampleCount = 2),
                FaceClusteringEngine.FacePrototype(ex2, sampleCount = 2)
            )
        )
        val birdB = FaceClusteringEngine.ClusterCandidate(
            personId = "bird_b",
            centroid = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(ex3, ex4)),
            sampleCount = 2,
            entityKind = birdKind,
            photoIds = setOf("b5", "b6"),
            exemplarEmbeddings = listOf(ex3, ex4),
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(ex3, sampleCount = 1),
                FaceClusteringEngine.FacePrototype(ex4, sampleCount = 1)
            )
        )
        val birdMerges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(birdA, birdB))
        assertEquals(1, birdMerges.size)

        // Two distinct cats with incompatible coat palettes must NOT auto-merge
        val catA = birdA.copy(personId = "cat_tux", entityKind = PersonClusterEntity.KIND_PET_CAT)
        val catOtherVec = dinoPetVec(0, 5, 0.2f, coatAltLuma = true)
        val catB = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_tabby",
            centroid = catOtherVec,
            sampleCount = 2,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("c1", "c2"),
            exemplarEmbeddings = listOf(catOtherVec)
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(catA, catB)).isEmpty())
    }

    @Test
    fun singlePhotoGroupsStayHiddenAndConfidentCombinesSurfaceWithPrimaryFirst() {
        val establishedHuman = PersonSummary("h_main", "Sam", false, false, null, "p1", 12, setOf("p1"))
        val singleHuman = PersonSummary("h_1", "", false, false, null, "p2", 1, setOf("p2"))
        val singleFavHuman = PersonSummary("h_fav", "", false, true, null, "p3", 1, setOf("p3"))
        val singleCat = PersonSummary("c_1", "", false, false, null, "p4", 1, setOf("p4"), entityKind = PersonClusterEntity.KIND_PET_CAT)
        val groupedCat = PersonSummary("c_main", "", false, false, null, "p5", 4, setOf("p5", "p6", "p7", "p8"), entityKind = PersonClusterEntity.KIND_PET_CAT)

        assertTrue(PeopleViewModel.isPrimaryVisibleGroup(establishedHuman))
        assertFalse(PeopleViewModel.isPrimaryVisibleGroup(singleHuman))
        assertTrue(PeopleViewModel.isPrimaryVisibleGroup(singleFavHuman))
        assertFalse(PeopleViewModel.isPrimaryVisibleGroup(singleCat))
        assertTrue(PeopleViewModel.isPrimaryVisibleGroup(groupedCat))

        // Confident 1-photo <-> established match surfaces & orders established first
        assertTrue(PeopleViewModel.shouldSurfaceMergeSuggestion(singleHuman, establishedHuman, 0.45f, 512))
        val (first, second) = PeopleViewModel.orderMergeSuggestionPair(singleHuman, establishedHuman)
        assertEquals("h_main", first.personId)
        assertEquals("h_1", second.personId)

        // Weak 1-photo <-> 1-photo suggestion stays hidden
        assertFalse(PeopleViewModel.shouldSurfaceMergeSuggestion(singleHuman, singleHuman.copy(personId = "h_1b"), 0.45f, 512))
        assertTrue(PeopleViewModel.shouldSurfaceMergeSuggestion(singleHuman, singleHuman.copy(personId = "h_1b"), 0.62f, 512))
        assertNotNull(first)
    }

    @Test
    fun gpsVenueBonusHelpsSameVenueSessionAndRejectsDistantPhotos() {
        val t0 = 1_700_000_000_000L
        val threeHours = 3L * 60L * 60L * 1000L
        val twelveHours = 12L * 60L * 60L * 1000L
        val latA = 52.3676
        val lonA = 4.9041
        val latNear = 52.3683 // ~80 m north
        val latFar = 52.3750  // ~820 m north (> 250 m)

        val anchorVec = arcVec(0 to 0.9f, 1 to 0.3f)
        val anchor = FaceClusteringEngine.ClusterCandidate(
            personId = "person_gps",
            centroid = anchorVec,
            sampleCount = 6,
            isNamed = true,
            photoIds = setOf("p0"),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = t0,
                    latitude = latA,
                    longitude = lonA
                )
            )
        )
        val nearBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = t0 + threeHours,
                latitude = latNear,
                longitude = lonA
            ),
            candidate = anchor,
            rawVisualSimilarity = 0.56f
        )
        val farBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = t0 + threeHours,
                latitude = latFar,
                longitude = lonA
            ),
            candidate = anchor,
            rawVisualSimilarity = 0.56f
        )
        assertEquals(0.022f, nearBonus, 0.0005f)
        assertEquals(0f, farBonus, 0.0005f)

        val petVec = dinoPetVec(visualAxis = 0)
        val petAnchor = FaceClusteringEngine.ClusterCandidate(
            personId = "dog_gps",
            centroid = petVec,
            sampleCount = 4,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = t0,
                    latitude = latA,
                    longitude = lonA
                )
            )
        )
        val petNear = PetRecognitionEngine.computePetContextBonus(
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = t0 + twelveHours,
                latitude = latNear,
                longitude = lonA
            ),
            candidate = petAnchor,
            rawVisualSimilarity = 0.72f
        )
        val petFar = PetRecognitionEngine.computePetContextBonus(
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = t0 + twelveHours,
                latitude = latFar,
                longitude = lonA
            ),
            candidate = petAnchor,
            rawVisualSimilarity = 0.72f
        )
        assertEquals(0.022f, petNear, 0.0005f)
        assertEquals(0f, petFar, 0.0005f)
    }
}
