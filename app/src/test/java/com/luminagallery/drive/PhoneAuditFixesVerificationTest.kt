package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.LvFaceVerifier
import com.luminagallery.drive.data.repository.ai.PersonBodyReIdEngine
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class PhoneAuditFixesVerificationTest {

    private fun basisUnit(dim: Int, i: Int): FloatArray = FloatArray(dim).apply { this[i] = 1f }

    private fun rotatedUnit(dim: Int, i: Int, j: Int, targetCos: Float): FloatArray {
        val v = FloatArray(dim)
        val c = targetCos.coerceIn(-1f, 1f)
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        v[i] = c
        v[j] = s
        return v
    }

    private fun makeDeepTorso(dinoCos: Float, sameOutfit: Boolean): FloatArray {
        val out = FloatArray(FaceClusteringEngine.DEEP_TORSO_COMBINED_DIM)
        val c = dinoCos.coerceIn(-1f, 1f)
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        out[0] = c
        out[1] = s
        if (sameOutfit) {
            out[FaceClusteringEngine.DEEP_TORSO_DINO_DIM] = 1f
        } else {
            out[FaceClusteringEngine.DEEP_TORSO_DINO_DIM + 1] = 1f
        }
        return out
    }

    private fun makePetVec608(
        visualCos: Float,
        coatCos: Float,
        spatialCos: Float,
        breedSame: Boolean = true
    ): FloatArray {
        val v = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM)
        // Breed slots [0..117]
        v[0] = 0.01f
        // Coat slots [118..159]
        val cC = coatCos.coerceIn(-1f, 1f)
        val cS = sqrt((1f - cC * cC).coerceAtLeast(0f))
        v[118] = cC
        v[119] = cS
        // Spatial slots [160..223]
        val sC = spatialCos.coerceIn(-1f, 1f)
        val sS = sqrt((1f - sC * sC).coerceAtLeast(0f))
        v[160] = sC
        v[161] = sS
        // DINOv2 visual slots [224..607]
        val vC = visualCos.coerceIn(-1f, 1f)
        val vS = sqrt((1f - vC * vC).coerceAtLeast(0f))
        v[224] = vC * 5f
        v[225] = vS * 5f
        if (!breedSame) v[1] = 0.01f
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun makePetBase608(): FloatArray {
        val v = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM)
        v[0] = 0.01f
        v[118] = 1f
        v[160] = 1f
        v[224] = 5f
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun makePetCandidate(
        id: String,
        kind: String,
        count: Int,
        vec: FloatArray,
        photoIds: Set<String> = setOf("p_$id"),
        isNamed: Boolean = false
    ): FaceClusteringEngine.ClusterCandidate = FaceClusteringEngine.ClusterCandidate(
        personId = id,
        centroid = vec,
        sampleCount = count,
        isNamed = isNamed,
        photoIds = photoIds,
        entityKind = kind,
        exemplarEmbeddings = listOf(vec)
    )

    private fun makeHumanSummary(
        id: String,
        count: Int,
        isYouth: Boolean = false,
        ageBand: String = if (isYouth) "YOUNG_CHILD" else "STANDARD",
        isNamed: Boolean = false
    ): PersonSummary = PersonSummary(
        personId = id,
        name = if (isNamed) "Person $id" else "",
        isHidden = false,
        isFavorite = false,
        coverCropPath = null,
        coverPhotoId = null,
        photoCount = count,
        photoIds = (1..count).mapTo(HashSet()) { "${id}_p$it" },
        entityKind = PersonClusterEntity.KIND_HUMAN,
        ageBand = ageBand
    )

    @Test
    fun adjacentInfantAndYoungChildSameWindow_autoMergesWhileInfantAdultStaysBlocked() {
        val baseTime = 1_750_000_000_000L
        val vBase = basisUnit(512, 0)
        val vMatch = rotatedUnit(512, 0, 1, 0.8866f)

        val child92 = FaceClusteringEngine.ClusterCandidate(
            personId = "child_92",
            centroid = vBase,
            sampleCount = 92,
            isNamed = false,
            photoIds = setOf("c1", "c2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = baseTime,
            maxPhotoEpochMs = baseTime + 60_000L,
            exemplarEmbeddings = listOf(vBase)
        )
        val infant21 = FaceClusteringEngine.ClusterCandidate(
            personId = "infant_21",
            centroid = vMatch,
            sampleCount = 21,
            isNamed = false,
            photoIds = setOf("i1", "i2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = baseTime,
            maxPhotoEpochMs = baseTime + 60_000L,
            exemplarEmbeddings = listOf(vMatch)
        )
        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(child92, infant21))
        assertEquals("Adjacent INFANT<->YOUNG_CHILD at sim=0.8866 dt=0s must merge", 1, merges.size)

        // INFANT <-> STANDARD stays strictly blocked!
        val adult = child92.copy(personId = "adult", ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(adult, infant21)).isEmpty())

        // > 14 day gap between INFANT <-> YOUNG_CHILD stays strictly blocked!
        val oldInfant = infant21.copy(
            minPhotoEpochMs = baseTime + 30L * 86_400_000L,
            maxPhotoEpochMs = baseTime + 31L * 86_400_000L
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(child92, oldInfant)).isEmpty())
    }

    @Test
    fun standardAndYoungChildSameOuting_autoMergesWhileUnlinkedFarApartStaysBlocked() {
        val t0 = 1_750_000_000_000L
        val vA = basisUnit(512, 2)
        val vB = rotatedUnit(512, 2, 3, 0.58f)
        val tA = makeDeepTorso(0.85f, sameOutfit = true)
        val tB = makeDeepTorso(0.85f, sameOutfit = true)

        val stdSameOuting = FaceClusteringEngine.ClusterCandidate(
            personId = "std_16",
            centroid = vA,
            sampleCount = 16,
            isNamed = false,
            photoIds = setOf("s1", "s2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 10_000L,
            exemplarEmbeddings = listOf(vA),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, torsoDescriptor = tA)),
            companionAdultCounts = mapOf("mom" to 2, "dad" to 2)
        )
        val childSameOuting = FaceClusteringEngine.ClusterCandidate(
            personId = "child_1",
            centroid = vB,
            sampleCount = 1,
            isNamed = false,
            photoIds = setOf("ch1"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0 + 5_000L,
            maxPhotoEpochMs = t0 + 5_000L,
            exemplarEmbeddings = listOf(vB),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 5_000L, torsoDescriptor = tB)),
            companionAdultCounts = mapOf("mom" to 1, "dad" to 1)
        )
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdSameOuting, childSameOuting)).size)

        // Without same-outing moments, unlinked multi STANDARD <-> YOUNG_CHILD stays blocked!
        val stdNoMoments = stdSameOuting.copy(recentMoments = emptyList())
        val childNoMoments = childSameOuting.copy(recentMoments = emptyList())
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdNoMoments, childNoMoments)).isEmpty())
    }

    @Test
    fun adultSameOutingOutfitAndCompanions_mergesBorderlineSplitButNotStranger() {
        val t0 = 1_750_000_000_000L
        val vA = basisUnit(512, 4)
        val vBorderlineGraph = rotatedUnit(512, 4, 5, 0.42f)
        val vBorderlinePair = rotatedUnit(512, 4, 5, 0.48f)
        val vStranger = rotatedUnit(512, 4, 5, 0.22f)
        val torso = makeDeepTorso(0.86f, sameOutfit = true)

        val a = FaceClusteringEngine.ClusterCandidate(
            personId = "adult_a",
            centroid = vA,
            sampleCount = 19,
            isNamed = false,
            photoIds = setOf("a1", "a2"),
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 10_000L,
            exemplarEmbeddings = listOf(vA),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, torsoDescriptor = torso)),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2, "c3" to 2)
        )
        val bGraph = a.copy(
            personId = "adult_b",
            centroid = vBorderlineGraph,
            sampleCount = 1,
            photoIds = setOf("b1"),
            exemplarEmbeddings = listOf(vBorderlineGraph),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 2_000L, torsoDescriptor = torso))
        )
        val bPair = bGraph.copy(centroid = vBorderlinePair, exemplarEmbeddings = listOf(vBorderlinePair))
        val s = bGraph.copy(
            personId = "stranger",
            centroid = vStranger,
            photoIds = setOf("s1"),
            exemplarEmbeddings = listOf(vStranger)
        )
        assertEquals(1, FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(a, bGraph)).size)
        assertTrue(FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(a, s)).isEmpty())
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(a, bPair)).size)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(a, s)).isEmpty())
    }

    @Test
    fun youngChildBurstSameAlbum_autoMergesBorderlineSplit() {
        val t0 = 1_750_000_000_000L
        val vA = basisUnit(512, 6)
        val vB = rotatedUnit(512, 6, 7, 0.59f)
        val a = FaceClusteringEngine.ClusterCandidate(
            personId = "c_a",
            centroid = vA,
            sampleCount = 20,
            isNamed = false,
            photoIds = setOf("p1", "p2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 2_000L,
            exemplarEmbeddings = listOf(vA),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, albumId = "alb1"))
        )
        val b = a.copy(
            personId = "c_b",
            centroid = vB,
            sampleCount = 3,
            photoIds = setOf("p3"),
            minPhotoEpochMs = t0 + 3_000L,
            maxPhotoEpochMs = t0 + 3_000L,
            exemplarEmbeddings = listOf(vB),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 3_000L, albumId = "alb1"))
        )
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(a, b)).size)
    }

    @Test
    fun catCoatAndSpatialCorroboration_mergesCrossPoseSplitWhileKeepingDifferentCatsSeparate() {
        val baseCat = makePetBase608()
        // Same cat, cross-pose visual ~0.70 but very strong coat (0.94) & spatial (0.90)
        val sameCatOtherPose = makePetVec608(visualCos = 0.695f, coatCos = 0.94f, spatialCos = 0.90f)
        // Different cat with completely different coat
        val diffCat = makePetVec608(visualCos = 0.695f, coatCos = 0.25f, spatialCos = 0.22f)

        val cMain = makePetCandidate("cat_main", PersonClusterEntity.KIND_PET_CAT, 45, baseCat, setOf("k1", "k2"))
        val cPose = makePetCandidate("cat_pose", PersonClusterEntity.KIND_PET_CAT, 1, sameCatOtherPose, setOf("k3"))
        val cDiff = makePetCandidate("cat_diff", PersonClusterEntity.KIND_PET_CAT, 1, diffCat, setOf("k4"))

        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(cMain, cPose)).size)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(cMain, cDiff)).isEmpty())
    }

    @Test
    fun crossSpeciesPetReconciliation_mergesCatAsDogAndCloneButNotRealDog() {
        val baseCat = makePetBase608()
        val catAsDogVec = makePetVec608(visualCos = 0.71f, coatCos = 0.78f, spatialCos = 0.79f)
        val cloneVec = makePetVec608(visualCos = 0.95f, coatCos = 0.99f, spatialCos = 0.99f)

        val mainCat = makePetCandidate("cat_45", PersonClusterEntity.KIND_PET_CAT, 45, baseCat, setOf("m1", "m2"))
        val misclassifiedDog = makePetCandidate("dog_wrong", PersonClusterEntity.KIND_PET_DOG, 1, catAsDogVec, setOf("d_wrong"))
        val realDog = makePetCandidate("dog_real", PersonClusterEntity.KIND_PET_DOG, 1, catAsDogVec, setOf("d_real"))
        val smallPetClone = makePetCandidate("small_clone", PersonClusterEntity.KIND_PET_SMALL, 1, cloneVec, setOf("sm1"))
        val bird = makePetCandidate("bird_1", PersonClusterEntity.KIND_PET_BIRD, 1, cloneVec, setOf("b1"))

        val labels = mapOf(
            "d_wrong" to "Cat,Pet,Dog",
            "d_real" to "Dog,Pet"
        )
        val merges = FaceClusteringEngine.findCrossSpeciesMisclassifiedPetMerges(
            petClusters = listOf(mainCat, misclassifiedDog, smallPetClone, bird),
            photoLabelsByItemId = labels
        )
        assertTrue(merges.any { it.targetPersonId == "cat_45" && it.sourcePersonId == "dog_wrong" })
        assertTrue(merges.any { it.targetPersonId == "cat_45" && it.sourcePersonId == "small_clone" })
        assertFalse(merges.any { it.sourcePersonId == "bird_1" || it.targetPersonId == "bird_1" })

        val realDogCheck = FaceClusteringEngine.findCrossSpeciesMisclassifiedPetMerges(
            petClusters = listOf(mainCat, realDog),
            photoLabelsByItemId = labels
        )
        assertTrue("Real dog without Cat label must never merge into cat", realDogCheck.isEmpty())
    }

    @Test
    fun collageFilenameDetection_identifiesMultiPanelEditorsOnly() {
        assertTrue(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("Picsart_25-07-26_15-16-17-654.png"))
        assertTrue(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("My_Collage_2026.jpg"))
        assertTrue(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("InShot_20260101.jpg"))
        assertFalse(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("IMG_20261120_182333.jpg"))
        assertFalse(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("20251113_130419.jpg"))
        assertFalse(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("DSCF1768.JPG"))
    }

    @Test
    fun artworkCueAndTightFastPath_blockPostersAndStatues() {
        assertTrue(SmartRecognitionManager.hasArtworkOrStatueSceneCue(listOf("Poster" to 0.72f, "Paper" to 0.55f)))
        assertTrue(SmartRecognitionManager.hasArtworkOrStatueSceneCue(listOf("Statue" to 0.40f)))
        assertFalse(SmartRecognitionManager.hasArtworkOrStatueSceneCue(listOf("Poster" to 0.15f, "Selfie" to 0.90f)))
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.90f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.25f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false,
                hasArtworkOrStatueSceneCue = SmartRecognitionManager.hasArtworkOrStatueSceneCue(listOf("Poster" to 0.65f))
            )
        )
    }

    @Test
    fun bystanderDemotion_demotesTwoFaceNightclubStrangerAndKeepsRecurringFriend() {
        val vStranger = basisUnit(512, 10)
        val vFriend = basisUnit(512, 11)
        val out = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "nc_stranger",
                    faceId = "f_nc",
                    itemId = "club1",
                    embedding = vStranger,
                    bboxLeft = 0.20f,
                    bboxTop = 0.30f,
                    bboxRight = 0.30f,
                    bboxBottom = 0.44f,
                    qualityScore = 0.50f,
                    photoActiveFaceCount = 2,
                    isCrowdOrStageOrVenueScene = true
                ),
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "nc_friend",
                    faceId = "f_fr",
                    itemId = "club2",
                    embedding = vFriend,
                    bboxLeft = 0.20f,
                    bboxTop = 0.30f,
                    bboxRight = 0.30f,
                    bboxBottom = 0.44f,
                    qualityScore = 0.50f,
                    photoActiveFaceCount = 2,
                    isCrowdOrStageOrVenueScene = true
                )
            ),
            referenceEmbeddings = listOf(vStranger, vFriend, vFriend),
            totalIndexedPhotos = 100
        )
        assertEquals(listOf("nc_stranger"), out.map { it.personId })
    }

    @Test
    fun singletonYouthMergePrompts_suppressNoisyLowSimGuesses() {
        val y1 = makeHumanSummary("y1", 1, isYouth = true)
        val y2 = makeHumanSummary("y2", 1, isYouth = true)
        assertFalse(PeopleViewModel.shouldSurfaceMergeSuggestion(y1, y2, similarity = 0.58f, embeddingDim = 512))
        assertTrue(PeopleViewModel.shouldSurfaceMergeSuggestion(y1, y2, similarity = 0.64f, embeddingDim = 512))
    }

    @Test
    fun backgroundRescue_promotesRecurringPersonWithSameOutingOutfitAtQuality040() {
        val t0 = 1_750_000_000_000L
        val vPerson = basisUnit(512, 20)
        val vSighting = rotatedUnit(512, 20, 21, 0.52f)
        val vRival = basisUnit(512, 22)
        val torso = makeDeepTorso(0.88f, sameOutfit = true)

        val person = FaceClusteringEngine.ClusterCandidate(
            personId = "p_rec",
            centroid = vPerson,
            sampleCount = 6,
            isNamed = false,
            photoIds = setOf("a1", "a2", "a3"),
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 120_000L,
            exemplarEmbeddings = listOf(vPerson),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, torsoDescriptor = torso))
        )
        val rival = FaceClusteringEngine.ClusterCandidate(
            personId = "p_rival",
            centroid = vRival,
            sampleCount = 6,
            isNamed = false,
            photoIds = setOf("r1", "r2", "r3"),
            exemplarEmbeddings = listOf(vRival)
        )
        val bgSighting = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "bg1",
            itemId = "vac_1",
            embedding = vSighting,
            bboxLeft = 0.3f,
            bboxTop = 0.3f,
            bboxRight = 0.38f,
            bboxBottom = 0.42f,
            qualityScore = 0.40f,
            photoEpochMs = t0 + 120_000L,
            torsoDescriptor = torso
        )
        val promos = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(person, rival),
            sightings = listOf(bgSighting)
        )
        assertTrue(promos.any { it.targetPersonId == "p_rec" && it.sighting.bgFaceId == "bg1" })
    }

    @Test
    fun remainingCatSingletons_autoMergeViaCoatAndSpatialBoostWhileDiffCoatStaysSeparate() {
        val baseCat = makePetBase608()
        val cMain = makePetCandidate("cat_main", PersonClusterEntity.KIND_PET_CAT, 45, baseCat, setOf("m1", "m2"))

        // 0.6827 / coat=0.911 / spatial=0.843
        val s1 = makePetCandidate("s1", PersonClusterEntity.KIND_PET_CAT, 1, makePetVec608(0.665f, 0.911f, 0.843f), setOf("p1"))
        // 0.6527 / head=0.639 / coat=0.850 / spatial=0.798 (with petHeadCentroid matching head=0.64)
        val headBase = basisUnit(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0)
        val headMatch = rotatedUnit(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 0, 1, 0.64f)
        val cMainWithHead = cMain.copy(petHeadCentroid = headBase, petHeadPrototypes = listOf(headBase))
        val s2 = makePetCandidate("s2", PersonClusterEntity.KIND_PET_CAT, 1, makePetVec608(0.645f, 0.850f, 0.798f), setOf("p2"))
            .copy(petHeadCentroid = headMatch, petHeadPrototypes = listOf(headMatch))
        // 0.6393 / coat=0.918 / spatial=0.866
        val s3 = makePetCandidate("s3", PersonClusterEntity.KIND_PET_CAT, 1, makePetVec608(0.635f, 0.918f, 0.866f), setOf("p3"))
        // Different cat with low coat/spatial
        val diff = makePetCandidate("diff", PersonClusterEntity.KIND_PET_CAT, 1, makePetVec608(0.665f, 0.20f, 0.20f), setOf("pd"))

        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(cMain, s1)).size)
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(cMainWithHead, s2)).size)
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(cMain, s3)).size)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(cMain, diff)).isEmpty())
    }

    @Test
    fun driveUltraTightBursts_autoMergeChildInfantAndCrossBandWhileMultiDayInfantStaysBlocked() {
        val t0 = 1_750_000_000_000L

        // Drive YOUNG_CHILD burst (dt=3s, albumId=null, sim=0.578)
        val ycA = basisUnit(512, 30)
        val ycB = rotatedUnit(512, 30, 31, 0.578f)
        val childA = FaceClusteringEngine.ClusterCandidate(
            personId = "yc_a", centroid = ycA, sampleCount = 20, isNamed = false, photoIds = setOf("a1", "a2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 1_000L,
            exemplarEmbeddings = listOf(ycA), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, albumId = null))
        )
        val childB = childA.copy(
            personId = "yc_b", centroid = ycB, sampleCount = 3, photoIds = setOf("b1"),
            minPhotoEpochMs = t0 + 3_000L, maxPhotoEpochMs = t0 + 3_000L, exemplarEmbeddings = listOf(ycB),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 3_000L, albumId = null))
        )
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(childA, childB)).size)

        // INFANT ultra-burst (dt=0s, sim=0.595) merges; multi-day infant (dt=1d, sim=0.65) stays blocked!
        val infA = basisUnit(512, 32)
        val infBurst = rotatedUnit(512, 32, 33, 0.595f)
        val infDay = rotatedUnit(512, 32, 33, 0.65f)
        val infantA = FaceClusteringEngine.ClusterCandidate(
            personId = "inf_a", centroid = infA, sampleCount = 3, isNamed = false, photoIds = setOf("i1", "i2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(infA), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0))
        )
        val infantSameSec = infantA.copy(
            personId = "inf_b", centroid = infBurst, sampleCount = 2, photoIds = setOf("i3"),
            exemplarEmbeddings = listOf(infBurst), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0))
        )
        val infantNextDay = infantA.copy(
            personId = "inf_c", centroid = infDay, sampleCount = 2, photoIds = setOf("i4"),
            minPhotoEpochMs = t0 + 86_400_000L, maxPhotoEpochMs = t0 + 86_400_000L,
            exemplarEmbeddings = listOf(infDay), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 86_400_000L))
        )
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(infantA, infantSameSec)).size)
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(infantA, infantNextDay)).isEmpty())

        // STANDARD <-> YOUNG_CHILD ultra-bursts (dt=1s + 8 companions at 0.548; dt=5s at 0.556)
        val scA = basisUnit(512, 34)
        val scComp = rotatedUnit(512, 34, 35, 0.548f)
        val scBurst = rotatedUnit(512, 34, 35, 0.556f)
        val stdBase = FaceClusteringEngine.ClusterCandidate(
            personId = "std_x", centroid = scA, sampleCount = 16, isNamed = false, photoIds = setOf("s1", "s2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(scA), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0)),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2, "c3" to 2)
        )
        val childComp = stdBase.copy(
            personId = "ch_comp", centroid = scComp, sampleCount = 1, photoIds = setOf("cc1"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = t0 + 1_000L, maxPhotoEpochMs = t0 + 1_000L,
            exemplarEmbeddings = listOf(scComp), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 1_000L))
        )
        val childNoComp = stdBase.copy(
            personId = "ch_nocomp", centroid = scBurst, sampleCount = 1, photoIds = setOf("cn1"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = t0 + 5_000L, maxPhotoEpochMs = t0 + 5_000L,
            exemplarEmbeddings = listOf(scBurst), recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 5_000L)),
            companionAdultCounts = emptyMap()
        )
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdBase, childComp)).size)
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdBase, childNoComp)).size)
    }

    @Test
    fun nearFlatNoBodyDepiction_catchesDscf6625StatueSignatureAndKeepsRealFaces() {
        // Exact DSCF6625.JPG logcat signature
        assertTrue(
            SmartRecognitionManager.isNearFlatNoBodyDepiction(
                noYoloBody = true,
                confirmedHumanGroupScene = false,
                hasStrongLivingCorroboration = false,
                depthJump = 0.010f,
                innerStdDev = 0.011f,
                realHumanProb = 0.70f
            )
        )
        // Genuine 3D relief keeps face
        assertFalse(
            SmartRecognitionManager.isNearFlatNoBodyDepiction(
                noYoloBody = true,
                confirmedHumanGroupScene = false,
                hasStrongLivingCorroboration = false,
                depthJump = 0.045f,
                innerStdDev = 0.032f,
                realHumanProb = 0.70f
            )
        )
        // High-confidence face keeps face
        assertFalse(
            SmartRecognitionManager.isNearFlatNoBodyDepiction(
                noYoloBody = true,
                confirmedHumanGroupScene = false,
                hasStrongLivingCorroboration = false,
                depthJump = 0.010f,
                innerStdDev = 0.011f,
                realHumanProb = 0.85f
            )
        )
    }

    @Test
    fun osnetTorso_roundTripsAndStaysCompatibleWithDvt1AndLegacyHsv() {
        val osnetA = basisUnit(FaceClusteringEngine.OSNET_TORSO_DIM, 7)
        val osnetB = rotatedUnit(FaceClusteringEngine.OSNET_TORSO_DIM, 7, 8, 0.82f)
        val hsvSame = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM).apply { this[2] = 1f }
        val hsvDiff = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM).apply { this[9] = 1f }

        val combA = FaceClusteringEngine.combineOsnetAndHsvTorso(osnetA, hsvSame)
        val combB = FaceClusteringEngine.combineOsnetAndHsvTorso(osnetB, hsvSame)
        assertEquals(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM, combA.size)

        val blobA = FaceClusteringEngine.encodeTorsoDescriptor(combA)
        val blobB = FaceClusteringEngine.encodeTorsoDescriptor(combB)
        assertEquals(4 + FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM, blobA.size)
        val decA = FaceClusteringEngine.decodeTorsoDescriptor(blobA)
        val decB = FaceClusteringEngine.decodeTorsoDescriptor(blobB)
        assertNotNull(decA)
        assertNotNull(decB)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decA, decB) >= 0.80f)
        assertEquals(
            FaceClusteringEngine.OSNET_TORSO_MIN_MATCH_COSINE,
            FaceClusteringEngine.torsoMatchThreshold(decA, decB),
            0.001f
        )

        // Cross-format fallback to trailing 32-d HSV slice
        val legacySame = FaceClusteringEngine.decodeTorsoDescriptor(FaceClusteringEngine.encodeTorsoDescriptor(hsvSame))
        val legacyDiff = FaceClusteringEngine.decodeTorsoDescriptor(FaceClusteringEngine.encodeTorsoDescriptor(hsvDiff))
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decA, legacySame) >= 0.99f)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decA, legacyDiff) <= 0.01f)
    }

    @Test
    fun sequentialCameraFilenames_detectsBurstsAndRejectsUnrelatedOrCollages() {
        assertTrue(FaceClusteringEngine.areSequentialCameraFilenames("DSCF6624.JPG", "DSCF6625.JPG"))
        assertTrue(FaceClusteringEngine.areSequentialCameraFilenames("IMG_4012.JPG", "IMG_4020.JPG"))
        assertTrue(FaceClusteringEngine.areSequentialCameraFilenames("PXL_20260426_181431.jpg", "PXL_20260426_181442.jpg"))
        assertFalse(FaceClusteringEngine.areSequentialCameraFilenames("DSCF6624.JPG", "DSCF6624.JPG"))
        assertFalse(FaceClusteringEngine.areSequentialCameraFilenames("DSCF6624.JPG", "DSCF6699.JPG"))
        assertFalse(FaceClusteringEngine.areSequentialCameraFilenames("Picsart_1001.jpg", "Picsart_1002.jpg"))
        assertFalse(FaceClusteringEngine.areSequentialCameraFilenames("100.jpg", "101.jpg"))
        assertFalse(FaceClusteringEngine.areSequentialCameraFilenames("IMG_4012.JPG", "DSC_4013.JPG"))
    }

    @Test
    fun siglipSceneSimilarity_boostsCoatCompatiblePetsAndBlocksDifferentCoatPets() {
        val sceneVec = ByteArray(768) { if (it % 2 == 0) 40 else -20 }
        val sameCoatPet = makePetBase608()
        val slightlyDifferentView = makePetVec608(visualCos = 0.72f, coatCos = 0.90f, spatialCos = 0.90f)
        val diffCoatPet = makePetVec608(visualCos = 0.72f, coatCos = 0.15f, spatialCos = 0.15f)
        val t0 = 1_750_000_000_000L

        val catA = makePetCandidate("cat_a", PersonClusterEntity.KIND_PET_CAT, 4, sameCoatPet, setOf("p1")).copy(
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, sceneEmbedding = sceneVec, fileName = "IMG_5001.JPG"))
        )
        val catB = makePetCandidate("cat_b", PersonClusterEntity.KIND_PET_CAT, 2, slightlyDifferentView, setOf("p2")).copy(
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 60_000L, sceneEmbedding = sceneVec, fileName = "IMG_5002.JPG"))
        )
        val catDiffCoat = makePetCandidate("cat_diff", PersonClusterEntity.KIND_PET_CAT, 2, diffCoatPet, setOf("p3")).copy(
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 60_000L, sceneEmbedding = sceneVec, fileName = "IMG_5002.JPG"))
        )

        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(catA, catB)).isNotEmpty())
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(catA, catDiffCoat)).isEmpty())
    }

    @Test
    fun catDualHeadCheck_allowsStrongCoatSpatialOverrideAndBlocksWeakMatches() {
        val base = makePetBase608()
        val matchVec = makePetVec608(visualCos = 0.87f, coatCos = 0.86f, spatialCos = 0.92f)
        val diffCoatVec = makePetVec608(visualCos = 0.87f, coatCos = 0.45f, spatialCos = 0.92f)
        val headA = basisUnit(384, 5)
        val headB = rotatedUnit(384, 5, 6, 0.77f)

        val a = makePetCandidate("cat_47", PersonClusterEntity.KIND_PET_CAT, 47, base).copy(petHeadCentroid = headA)
        val bMatch = makePetCandidate("cat_13", PersonClusterEntity.KIND_PET_CAT, 13, matchVec).copy(petHeadCentroid = headB)
        val bDiffCoat = makePetCandidate("cat_diff", PersonClusterEntity.KIND_PET_CAT, 13, diffCoatVec).copy(petHeadCentroid = headB)

        val bodySim = FaceClusteringEngine.cosineSimilarity(base, matchVec)
        assertTrue(PetRecognitionEngine.isDualHeadMatchStrong(a, bMatch, PetRecognitionEngine.PetSpecies.CAT, bodySim))
        assertFalse(PetRecognitionEngine.isDualHeadMatchStrong(a, bDiffCoat, PetRecognitionEngine.PetSpecies.CAT, bodySim))
    }

    @Test
    fun infantAndChildBurst_eligibleEvenWhenMultiMonthChildClusterHas16sMomentOverlap() {
        val t0 = 1_750_000_000_000L
        val monthMs = 30L * 86_400_000L
        val base = basisUnit(512, 10)
        val burstVec = rotatedUnit(512, 10, 11, 0.62f)
        val childMultiMonth = FaceClusteringEngine.ClusterCandidate(
            personId = "child_117", centroid = base, sampleCount = 117, isNamed = false,
            photoIds = setOf("c1", "c2"), ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0 - 4 * monthMs, maxPhotoEpochMs = t0 + 2 * monthMs,
            exemplarEmbeddings = listOf(base),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0))
        )
        val infant16s = FaceClusteringEngine.ClusterCandidate(
            personId = "inf_3", centroid = burstVec, sampleCount = 3, isNamed = false,
            photoIds = setOf("i1"), ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = t0 + 16_000L, maxPhotoEpochMs = t0 + 16_000L,
            exemplarEmbeddings = listOf(burstVec),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 16_000L))
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(childMultiMonth, infant16s)).isNotEmpty())
    }

    @Test
    fun standardChildUltraBurst_passesGlobalGraphMinRawBridgeAt051() {
        val t0 = 1_750_000_000_000L
        val base = basisUnit(512, 20)
        val burstVec = rotatedUnit(512, 20, 21, 0.51f)
        val std = FaceClusteringEngine.ClusterCandidate(
            personId = "std_1", centroid = base, sampleCount = 1, isNamed = false,
            photoIds = setOf("s1"), ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0,
            exemplarEmbeddings = listOf(base),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, albumId = "alb1")),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2)
        )
        val child = FaceClusteringEngine.ClusterCandidate(
            personId = "ch_1", centroid = burstVec, sampleCount = 1, isNamed = false,
            photoIds = setOf("c1"), ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0 + 16_000L, maxPhotoEpochMs = t0 + 16_000L,
            exemplarEmbeddings = listOf(burstVec),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 16_000L, albumId = "alb1")),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2)
        )
        val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(std, child))
        assertEquals(1, groups.size)
        val members = setOf(groups[0].targetPersonId) + groups[0].sourcePersonIds
        assertTrue(members.containsAll(listOf("std_1", "ch_1")))
    }

    @Test
    fun qwenPreFilter_skipsResolvedRecurringPromotedAndMicroscopicSpecks() {
        val fRecurring = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, faceId = "face_rec", bgFaceId = null,
            left = 0.1f, top = 0.1f, right = 0.3f, bottom = 0.3f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = true, relW = 0.2f, aiDepth = 0.8f, aiSaliency = 0.8f,
            matchedPersonHeight = 0.5f, sharpness = 10f, absEulerY = 5f
        )
        val fPromotedBg = fRecurring.copy(
            faceIndex = 1, somNumber = 2, faceId = null, bgFaceId = "bg_1",
            beforePrimary = false, left = 0.5f, top = 0.2f, right = 0.65f, bottom = 0.35f, relW = 0.15f
        )
        val fSpeck = fRecurring.copy(
            faceIndex = 2, somNumber = 3, faceId = "face_speck", bgFaceId = null,
            beforePrimary = false, left = 0.8f, top = 0.2f, right = 0.812f, bottom = 0.215f, relW = 0.012f
        )
        val payload = QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "item_1", totalFaces = 3, scenePersonCount = 3,
            hasNoFg = false, posterCue = false, faces = listOf(fRecurring, fPromotedBg, fSpeck)
        )
        // All resolved or microscopic speck -> skipped!
        assertNull(
            QwenRoleReasonerCore.pruneResolvedFacesBeforeVlm(
                payload = payload,
                confirmedRecurringFaceIds = setOf("face_rec"),
                alreadyPromotedBgBoxes = listOf(QwenRoleReasonerCore.FaceBoxNorm(0.50f, 0.20f, 0.65f, 0.35f))
            )
        )
        // Real non-recurring unknown face kept!
        val fUnknown = fRecurring.copy(faceIndex = 3, somNumber = 4, faceId = "face_unknown", relW = 0.12f)
        val kept = QwenRoleReasonerCore.pruneResolvedFacesBeforeVlm(
            payload = payload.copy(faces = listOf(fRecurring, fUnknown), totalFaces = 2),
            confirmedRecurringFaceIds = setOf("face_rec"),
            alreadyPromotedBgBoxes = emptyList()
        )
        assertNotNull(kept)
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S.name, kept!!.faces[0].gate)
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name, kept.faces[1].gate)
    }

    @Test
    fun qwenPairJudge_parsesLogprobsAndProtectsCrossAgeBridgesAndConflicts() {
        val lpJson = """[
            {"token":"same","top_logprobs":[]},
            {"token":"yes","top_logprobs":[{"token":"yes","logprob":-0.05},{"token":"no","logprob":-3.0}]}
        ]"""
        val lpArr = Json.parseToJsonElement(lpJson).jsonArray
        val pSame = QwenRoleReasonerCore.parsePairJudgeLogprobsResponse("""{"same":"yes"}""", lpArr)
        assertNotNull(pSame)
        assertTrue(pSame!! > 0.90f)

        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.AUTO_MERGE,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.95f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.44f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.SUPPRESS_PROMPT,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.08f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.42f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.98f, isPet = false, isCrossAgeOrMultiYearBridge = true, rawSim = 0.50f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.SUPPRESS_PROMPT,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.99f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.80f, hasSamePhotoConflict = true)
        )
    }

    @Test
    fun v2355_osnetAinThresholdsAreEmpiricallyCalibrated() {
        assertEquals(0.80f, FaceClusteringEngine.OSNET_TORSO_MIN_MATCH_COSINE, 0.0001f)
        assertEquals(0.75f, FaceClusteringEngine.OSNET_TORSO_SHARED_OUTFIT_CONFLICT_COSINE, 0.0001f)
        assertEquals("osnet_ain_x1_0_msmt17.onnx", PersonBodyReIdEngine.ASSET_NAME)
    }

    @Test
    fun v2355_calibratedPairJudgeAndPreGrammarFallback() {
        // Pre-grammar fallback when only "yes" or "no" appears without both in top_logprobs
        assertEquals(0.85f, QwenRoleReasonerCore.parsePairJudgeLogprobsResponse("""{"same":"yes"}""", null)!!, 0.001f)
        assertEquals(0.15f, QwenRoleReasonerCore.parsePairJudgeLogprobsResponse("""{"same":"no"}""", null)!!, 0.001f)

        // Calibrated human (0.60 / 0.22) and pet (0.65 / 0.22) thresholds unlock confident fallbacks
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.AUTO_MERGE,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.62f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.42f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.AUTO_MERGE,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.85f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.42f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.SUPPRESS_PROMPT,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.15f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.42f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.50f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.42f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.AUTO_MERGE,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.66f, isPet = true, isCrossAgeOrMultiYearBridge = false, rawSim = 0.65f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.62f, isPet = true, isCrossAgeOrMultiYearBridge = false, rawSim = 0.65f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.95f, isPet = false, isCrossAgeOrMultiYearBridge = true, rawSim = 0.50f, hasSamePhotoConflict = false)
        )
        assertEquals(
            QwenRoleReasonerCore.PairJudgeVerdict.SUPPRESS_PROMPT,
            QwenRoleReasonerCore.decidePairJudgeVerdict(0.95f, isPet = false, isCrossAgeOrMultiYearBridge = false, rawSim = 0.50f, hasSamePhotoConflict = true)
        )
    }

    @Test
    fun v2355_selectiveDenseCrowdPromptRouting() {
        val sampleFace = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0,
            somNumber = 1,
            left = 0.2f,
            top = 0.2f,
            right = 0.4f,
            bottom = 0.4f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name,
            beforePrimary = true,
            relW = 0.2f,
            aiDepth = 0.5f,
            aiSaliency = 0.5f,
            matchedPersonHeight = 0.5f,
            sharpness = 12f,
            absEulerY = 5f
        )
        val normalGroup = QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "g1",
            totalFaces = 3,
            scenePersonCount = 3,
            hasNoFg = false,
            posterCue = false,
            faces = listOf(sampleFace)
        )
        val denseCrowd = normalGroup.copy(itemId = "c1", scenePersonCount = 8)
        val noFgScene = normalGroup.copy(itemId = "n1", scenePersonCount = 2, hasNoFg = true)

        assertFalse(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(normalGroup))
        assertTrue(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(denseCrowd))
        assertTrue(QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(noFgScene))

        val normalPrompt = QwenRoleReasonerCore.buildUserPromptWithContext(listOf(sampleFace), useDenseCrowdPrompt = false)
        val crowdPrompt = QwenRoleReasonerCore.buildUserPromptWithContext(listOf(sampleFace), useDenseCrowdPrompt = true)
        assertEquals(QwenRoleReasonerCore.buildUserPrompt(1), normalPrompt)
        assertTrue(crowdPrompt.contains("spectators"))
        assertTrue(crowdPrompt.contains("standing in front"))
        assertTrue(crowdPrompt.contains("behind spectators closer to the camera"))
    }

    @Test
    fun v2355_lvFaceRgbFlipAndDiskCacheRoundTrip() {
        // Verify RGB channel ordering + horizontal flip on a 2x2 image
        val pixels = intArrayOf(
            0xFFFF0000.toInt(), // (0,0) pure red
            0xFF00FF00.toInt(), // (1,0) pure green
            0xFF0000FF.toInt(), // (0,1) pure blue
            0xFFFFFFFF.toInt()  // (1,1) white
        )
        val batch = LvFaceVerifier.rgbPair(pixels, side = 2)
        val plane = 4
        assertEquals(24, batch.size)
        // Original (0,0) = red -> R=+1, G=-1, B=-1
        assertEquals(1f, batch[0], 0.001f)
        assertEquals(-1f, batch[plane + 0], 0.001f)
        assertEquals(-1f, batch[2 * plane + 0], 0.001f)
        // Flipped (0,0) comes from original (1,0) = green -> R=-1, G=+1, B=-1
        assertEquals(-1f, batch[3 * plane + 0], 0.001f)
        assertEquals(1f, batch[4 * plane + 0], 0.001f)
        assertEquals(-1f, batch[5 * plane + 0], 0.001f)

        // LVF1 disk cache round-trip
        val vec = rotatedUnit(512, 3, 19, 0.72f)
        val encoded = LvFaceVerifier.encodeDiskCacheVector(vec)
        assertEquals(516, encoded.size)
        assertEquals('L'.code.toByte(), encoded[0])
        assertEquals('V'.code.toByte(), encoded[1])
        assertEquals('F'.code.toByte(), encoded[2])
        assertEquals('1'.code.toByte(), encoded[3])
        val decoded = LvFaceVerifier.decodeDiskCacheVector(encoded)
        assertNotNull(decoded)
        assertTrue(FaceClusteringEngine.cosineSimilarity(vec, decoded!!) >= 0.995f)
    }

    @Test
    fun v2355_lvFaceDualBackboneConsensusDecisions() {
        // Strong borderline merge
        assertTrue(FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(0.45f, 0.52f))
        // Impostor rejected even when primary is near threshold
        assertFalse(FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(0.45f, 0.30f))
        // Deep-same-outing tie-breaker helps moderate borderline pairs
        assertFalse(FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(0.44f, 0.455f, hasSameOutingDeepBody = false))
        assertTrue(FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(0.44f, 0.455f, hasSameOutingDeepBody = true))
        // Very low primary requires strong LVFace agreement
        assertFalse(FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(0.38f, 0.50f))
        assertTrue(FaceClusteringEngine.shouldAutoMergeWithLvFaceConsensus(0.38f, 0.58f))
    }

    @Test
    fun v2355_lazyMultiSubjectSceneModelsSkipOnlyClearPortraits() {
        // Clear close-up portrait -> skip
        assertFalse(
            SmartRecognitionManager.shouldRunMultiSubjectSceneModels(
                gate1Count = 1, minFaceRelWidth = 0.14f, hasPrintCue = false,
                toyScene = false, hasWholeAnimal = false, scenePersonCount = 1, singleScenePersonHeight = 0.65f
            )
        )
        // Clear corroborated medium single-person portrait -> skip
        assertFalse(
            SmartRecognitionManager.shouldRunMultiSubjectSceneModels(
                gate1Count = 1, minFaceRelWidth = 0.098f, hasPrintCue = false,
                toyScene = false, hasWholeAnimal = false, scenePersonCount = 1, singleScenePersonHeight = 0.62f
            )
        )
        // Small single face without tall single-person mask -> run
        assertTrue(
            SmartRecognitionManager.shouldRunMultiSubjectSceneModels(
                gate1Count = 1, minFaceRelWidth = 0.098f, hasPrintCue = false,
                toyScene = false, hasWholeAnimal = false, scenePersonCount = 2, singleScenePersonHeight = 0f
            )
        )
        // Multi-face -> always run
        assertTrue(
            SmartRecognitionManager.shouldRunMultiSubjectSceneModels(
                gate1Count = 2, minFaceRelWidth = 0.20f, hasPrintCue = false,
                toyScene = false, hasWholeAnimal = false, scenePersonCount = 2, singleScenePersonHeight = 0f
            )
        )
        // Print/poster/pet -> always run
        assertTrue(
            SmartRecognitionManager.shouldRunMultiSubjectSceneModels(
                gate1Count = 1, minFaceRelWidth = 0.20f, hasPrintCue = true,
                toyScene = false, hasWholeAnimal = false, scenePersonCount = 1, singleScenePersonHeight = 0.70f
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldRunMultiSubjectSceneModels(
                gate1Count = 1, minFaceRelWidth = 0.20f, hasPrintCue = false,
                toyScene = false, hasWholeAnimal = true, scenePersonCount = 1, singleScenePersonHeight = 0.70f
            )
        )
    }
}
