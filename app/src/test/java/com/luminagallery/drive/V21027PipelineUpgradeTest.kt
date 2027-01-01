package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.ClusterGraphChronoSolver
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.ScanPipelineOptimizer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.VideoAndOcclusionMatcher
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class V21027PipelineUpgradeTest {

    private val yearMs = 365L * 24L * 3_600_000L

    private fun unitBasis(dim: Int, idx: Int): FloatArray = FloatArray(dim).apply { this[idx] = 1f }

    /** Creates a unit vector in the (primary, ortho) plane with exact cosine [cosWithPrimary] to basis[primary]. */
    private fun vecAtCosine(dim: Int, primary: Int, ortho: Int, cosWithPrimary: Float): FloatArray {
        val v = FloatArray(dim)
        val c = cosWithPrimary.coerceIn(-1f, 1f)
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        v[primary] = c
        v[ortho] = s
        return v
    }

    /** Creates a 512-d unit vector with exact dot product against [base] by mixing orthogonal basis [orthoIdx]. */
    private fun mixWithBase(base: FloatArray, orthoIdx: Int, targetCos: Float): FloatArray {
        val out = FloatArray(base.size)
        val c = targetCos.coerceIn(-1f, 1f)
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        for (i in base.indices) out[i] = base[i] * c
        out[orthoIdx] += s
        var normSq = 0f
        for (x in out) normSq += x * x
        val inv = 1f / sqrt(normSq)
        for (i in out.indices) out[i] *= inv
        return out
    }

    private fun makeDeepOsnetTorso(primary: Int, ortho: Int = 1, cosSim: Float = 1f): FloatArray {
        val out = FloatArray(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM)
        val v = vecAtCosine(FaceClusteringEngine.OSNET_TORSO_DIM, primary, ortho, cosSim)
        v.copyInto(out, 0)
        // Non-zero HSV slice at tail
        out[FaceClusteringEngine.OSNET_TORSO_DIM] = 1f
        return out
    }

    private fun makeCatV2Embedding(
        visualPrimary: Int,
        visualOrtho: Int,
        visualCos: Float,
        coatPrimary: Int,
        coatOrtho: Int,
        coatCos: Float
    ): FloatArray {
        val out = FloatArray(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM)
        // Breed slice [0..118)
        out[0] = 1f
        // Coat slice [118..160)
        val coat = vecAtCosine(PetRecognitionEngine.PET_COAT_SLOTS, coatPrimary, coatOrtho, coatCos)
        coat.copyInto(out, PetRecognitionEngine.PET_BREED_SLOTS)
        // Spatial slice [160..224)
        out[PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS] = 1f
        // OpenNoodle visual slice [224..736)
        val on = vecAtCosine(PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS, visualPrimary, visualOrtho, visualCos)
        on.copyInto(out, PetRecognitionEngine.PET_EMBEDDING_DIM)
        // MegaDescriptor-B visual slice [736..1760)
        val md = vecAtCosine(PetRecognitionEngine.PET_MEGADESCRIPTOR_B_VISUAL_SLOTS, visualPrimary, visualOrtho, visualCos)
        md.copyInto(out, PetRecognitionEngine.PET_EMBEDDING_DIM + PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS)
        return out
    }

    // ──────────────────────────────────────────────────────────────────────────
    // 1. ClusterGraphChronoSolver: Mutual-Top1 Member Consensus & Aging Chains
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    fun clusterGraphChronoSolver_mergesMutualTop1MultiMemberAdultSplitAndBlocksRivals() {
        val base = unitBasis(512, 0)
        val aCent = vecAtCosine(512, 0, 1, 0.72f)
        val bCent = vecAtCosine(512, 0, 2, 0.72f) // dot(aCent, bCent) = 0.518 >= 0.38
        val aRep1 = vecAtCosine(512, 0, 3, 0.78f)
        val aRep2 = vecAtCosine(512, 0, 4, 0.76f)
        val bRep1 = vecAtCosine(512, 0, 5, 0.78f) // dot(aRep1, bRep1) = 0.608 >= 0.55
        val bRep2 = vecAtCosine(512, 0, 6, 0.76f) // dot(aRep2, bRep2) = 0.578 >= 0.52 (disjoint!)

        val rival = vecAtCosine(512, 0, 7, 0.30f) // max dot with reps ~0.23 -> margin > 0.35

        val cA = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alice_front",
            centroid = aCent,
            sampleCount = 4,
            isNamed = true,
            photoIds = setOf("ph1", "ph2", "ph3", "ph4"),
            memberReviewEmbeddings = listOf(aRep1, aRep2)
        )
        val cB = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alice_profile",
            centroid = bCent,
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("ph5", "ph6", "ph7"),
            memberReviewEmbeddings = listOf(bRep1, bRep2)
        )
        val cRival = FaceClusteringEngine.ClusterCandidate(
            personId = "p_bob",
            centroid = rival,
            sampleCount = 5,
            isNamed = true,
            photoIds = setOf("ph8", "ph9")
        )

        val groups = ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
            remainingHumanClusters = listOf(cA, cB, cRival),
            allHumanClustersForRivals = listOf(cA, cB, cRival)
        )
        assertEquals(1, groups.size)
        assertEquals("p_alice_front", groups[0].targetPersonId)
        assertEquals(listOf("p_alice_profile"), groups[0].sourcePersonIds)

        // Negative control 1: close look-alike rival within < 0.10 margin must block the merge!
        val closeRival = FaceClusteringEngine.ClusterCandidate(
            personId = "p_twin_rival",
            centroid = vecAtCosine(512, 0, 8, 0.73f), // dot with aRep1 ~0.57 -> margin ~0.04 < 0.10!
            sampleCount = 4,
            isNamed = true,
            photoIds = setOf("ph10")
        )
        val blockedByRival = ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
            remainingHumanClusters = listOf(cA, cB),
            allHumanClustersForRivals = listOf(cA, cB, closeRival)
        )
        assertTrue("Close 3rd rival must block consensus merge", blockedByRival.isEmpty())

        // Negative control 2: single-outlier pair (2nd distinct member pair < 0.52) must block!
        val bSingleOutlier = cB.copy(
            centroid = vecAtCosine(512, 0, 2, 0.58f), // centSim ~0.418
            memberReviewEmbeddings = listOf(bRep1, unitBasis(512, 20)) // only 1 pair >= 0.52!
        )
        val blockedOutlier = ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
            remainingHumanClusters = listOf(cA.copy(memberReviewEmbeddings = listOf(aRep1, unitBasis(512, 21))), bSingleOutlier),
            allHumanClustersForRivals = listOf(cA, bSingleOutlier, cRival)
        )
        assertTrue("Single outlier face without 2nd corroborating member pair must block", blockedOutlier.isEmpty())

        // Negative control 3: dual-named, photo overlap, cannot-link, and negative prototype all block!
        assertTrue(
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(cA, cB.copy(isNamed = true)),
                listOf(cA, cB.copy(isNamed = true), cRival)
            ).isEmpty()
        )
        assertTrue(
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(cA, cB.copy(photoIds = setOf("ph1", "ph99"))),
                listOf(cA, cB.copy(photoIds = setOf("ph1", "ph99")), cRival)
            ).isEmpty()
        )
        assertTrue(
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(cA.copy(cannotLinkPersonIds = setOf("p_alice_profile")), cB),
                listOf(cA.copy(cannotLinkPersonIds = setOf("p_alice_profile")), cB, cRival)
            ).isEmpty()
        )
        assertTrue(
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(cA.copy(negativePrototypes = listOf(bCent)), cB),
                listOf(cA.copy(negativePrototypes = listOf(bCent)), cB, cRival)
            ).isEmpty()
        )
        // Never touch INFANT_OR_TODDLER
        assertTrue(
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(cA.copy(ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER), cB),
                listOf(cA.copy(ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER), cB, cRival)
            ).isEmpty()
        )
        // Sanity check base used
        assertEquals(1f, base[0], 1e-4f)
    }

    @Test
    fun clusterGraphChronoSolver_bridgesForwardAgingChildToAdultAndBlocksReverseOrSiblings() {
        val t2019 = 1_550_000_000_000L
        val t2022 = t2019 + 3L * yearMs
        val t2025 = t2019 + 6L * yearMs

        val yCent = vecAtCosine(512, 0, 1, 0.70f)
        val aCent = vecAtCosine(512, 0, 2, 0.70f) // centSim = 0.49 >= 0.42
        val yR1 = vecAtCosine(512, 0, 3, 0.78f)
        val yR2 = vecAtCosine(512, 0, 4, 0.74f)
        val aR1 = vecAtCosine(512, 0, 5, 0.78f) // best = 0.608 >= 0.56
        val aR2 = vecAtCosine(512, 0, 6, 0.74f) // 2nd = 0.548 >= 0.50

        val child2019 = FaceClusteringEngine.ClusterCandidate(
            personId = "p_kid_2019",
            centroid = yCent,
            sampleCount = 3,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t2019,
            maxPhotoEpochMs = t2019 + 30L * 86_400_000L,
            photoIds = setOf("k1", "k2", "k3"),
            memberReviewEmbeddings = listOf(yR1, yR2)
        )
        val teen2022 = FaceClusteringEngine.ClusterCandidate(
            personId = "p_teen_2022",
            centroid = aCent,
            sampleCount = 4,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = t2022,
            maxPhotoEpochMs = t2022 + 30L * 86_400_000L,
            photoIds = setOf("a1", "a2", "a3", "a4"),
            memberReviewEmbeddings = listOf(aR1, aR2)
        )
        val otherPerson = FaceClusteringEngine.ClusterCandidate(
            personId = "p_other",
            centroid = unitBasis(512, 10),
            sampleCount = 5,
            isNamed = true,
            photoIds = setOf("o1")
        )

        // Positive: chronological forward aging (2019 child -> 2022 teen/adult, gap 3y <= 4.5y) merges!
        val merged = ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
            remainingHumanClusters = listOf(child2019, teen2022, otherPerson),
            allHumanClustersForRivals = listOf(child2019, teen2022, otherPerson)
        )
        assertEquals(1, merged.size)
        assertEquals("p_teen_2022", merged[0].targetPersonId)
        assertEquals(listOf("p_kid_2019"), merged[0].sourcePersonIds)

        // Negative 1: impossible reverse aging (child in 2025 AFTER adult in 2019!) must NEVER merge!
        val child2025 = child2019.copy(minPhotoEpochMs = t2025, maxPhotoEpochMs = t2025 + 86_400_000L)
        val adult2019 = teen2022.copy(minPhotoEpochMs = t2019, maxPhotoEpochMs = t2019 + 86_400_000L)
        assertTrue(
            "Reverse chronological child-after-adult merge must be blocked",
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(child2025, adult2019, otherPerson),
                listOf(child2025, adult2019, otherPerson)
            ).isEmpty()
        )

        // Negative 2: gap > 4.5 years (6 years) must block!
        val teen2025 = teen2022.copy(minPhotoEpochMs = t2025, maxPhotoEpochMs = t2025 + 86_400_000L)
        assertTrue(
            "Chronological gap > 4.5 years must be blocked",
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(child2019, teen2025, otherPerson),
                listOf(child2019, teen2025, otherPerson)
            ).isEmpty()
        )

        // Negative 3: youth sibling cannot-link rival protects siblings from cross-era merging!
        val sibling = FaceClusteringEngine.ClusterCandidate(
            personId = "p_sibling_kid",
            centroid = unitBasis(512, 11),
            sampleCount = 4,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            photoIds = setOf("s1")
        )
        val childWithSibling = child2019.copy(cannotLinkPersonIds = setOf("p_sibling_kid"))
        assertTrue(
            "Youth cluster with sibling cannot-link rival must not auto-bridge",
            ClusterGraphChronoSolver.findAdditionalHumanGraphGroups(
                listOf(childWithSibling, teen2022),
                listOf(childWithSibling, teen2022, sibling)
            ).isEmpty()
        )
    }

    // ──────────────────────────────────────────────────────────────────────────
    // 2. Cat Recurring Home + Multi-Owner Context Boost
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    fun catHomeAndMultiOwnerBoost_unlocksAbove046AndStaysZeroAtObservedDismissalCeiling() {
        val home = FaceClusteringEngine.GeoAnchor(latitude = 52.3702, longitude = 4.8952, photoCount = 12, distinctDays = 6)
        val catEmbA = makeCatV2Embedding(visualPrimary = 0, visualOrtho = 1, visualCos = 1f, coatPrimary = 0, coatOrtho = 1, coatCos = 1f)
        val catEmbB = makeCatV2Embedding(visualPrimary = 0, visualOrtho = 1, visualCos = 0.50f, coatPrimary = 0, coatOrtho = 1, coatCos = 0.86f)
        val catEmbBadCoat = makeCatV2Embedding(visualPrimary = 0, visualOrtho = 1, visualCos = 0.50f, coatPrimary = 0, coatOrtho = 1, coatCos = 0.45f)

        val owners = mapOf("owner_1" to 4, "owner_2" to 3)
        val catA = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_a",
            centroid = catEmbA,
            sampleCount = 5,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("c1", "c2", "c3", "c4", "c5"),
            recurringLocations = listOf(home),
            companionAdultCounts = owners
        )
        val catB = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_b",
            centroid = catEmbB,
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("c6", "c7", "c8"),
            recurringLocations = listOf(home),
            companionAdultCounts = owners
        )

        // Positive: shared unique home + >= 2 established owners + rawSim 0.48 + compatible coat -> +0.055f!
        val boost = FaceClusteringEngine.computeClusterPairOutingContextBoost(
            a = catA,
            b = catB,
            isHuman = false,
            rawSim = 0.48f,
            allClusters = listOf(catA, catB)
        )
        assertEquals(0.055f, boost, 0.001f)

        // Negative 1: observed live-rebuild dismissed cat FP ceiling (rawSim = 0.364) MUST receive 0 boost!
        val lowSimBoost = FaceClusteringEngine.computeClusterPairOutingContextBoost(
            a = catA,
            b = catB,
            isHuman = false,
            rawSim = 0.364f,
            allClusters = listOf(catA, catB)
        )
        assertEquals(0f, lowSimBoost, 0.001f)

        // Negative 2: incompatible coat MUST receive 0 boost even at same home + owners!
        val badCoatBoost = FaceClusteringEngine.computeClusterPairOutingContextBoost(
            a = catA,
            b = catB.copy(centroid = catEmbBadCoat),
            isHuman = false,
            rawSim = 0.50f,
            allClusters = listOf(catA, catB.copy(centroid = catEmbBadCoat))
        )
        assertEquals(0f, badCoatBoost, 0.001f)

        // Negative 3: without >= 2 shared owners, falls back to mild home-only boost (0.025f, never 0.055f)
        val noOwnersBoost = FaceClusteringEngine.computeClusterPairOutingContextBoost(
            a = catA.copy(companionAdultCounts = emptyMap()),
            b = catB.copy(companionAdultCounts = emptyMap()),
            isHuman = false,
            rawSim = 0.48f,
            allClusters = listOf(catA.copy(companionAdultCounts = emptyMap()), catB.copy(companionAdultCounts = emptyMap()))
        )
        assertTrue("Without shared owners, boost must stay <= 0.025f (got $noOwnersBoost)", noOwnersBoost <= 0.026f)
    }

    // ──────────────────────────────────────────────────────────────────────────
    // 3. ScanPipelineOptimizer: Lossless Speed & Guardrail Matrix
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    fun scanPipelineOptimizer_zeroSubjectFastExit_strictlyBlocksAnyLivingOrSubjectCue() {
        val emptyScene = SemanticSegmentationEngine.SceneOverview(
            persons = emptyList(),
            animals = emptyList(),
            teddyBears = emptyList(),
            petHeads = emptyList()
        )
        val cleanAnalysis = AnimalTaxonomy.Analysis(
            masses = emptyMap(),
            animalMass = 0.005f,
            humanCueMass = 0.02f,
            fakeFaceMass = 0f,
            inanimateObjectMass = 0.85f,
            dominant = null,
            dominantMass = 0f,
            runnerUpMass = 0f,
            parrotShareOfBirds = 0f,
            dominantTopIndex = -1,
            infantCueMass = 0f
        )
        val roomLabels = listOf("Room" to 0.91f, "Furniture" to 0.84f, "Table" to 0.72f)

        // Clean indoor room/car/document with 0 YOLO subjects fast-exits!
        assertTrue(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                sceneOverview = emptyScene,
                wholeAnimal = cleanAnalysis,
                rawMlLabels = roomLabels,
                hasNearbyChildHint = false,
                hasNeonColorCast = false
            )
        )

        // ANY YOLO person, animal, teddy, or pet head blocks fast-exit!
        val oneBox = PersonMemoryEngine.FaceBox(0.2f, 0.2f, 0.5f, 0.8f)
        val sceneWithPerson = emptyScene.copy(
            persons = listOf(SemanticSegmentationEngine.ScenePerson(box = oneBox, score = 0.45f))
        )
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                sceneWithPerson, cleanAnalysis, roomLabels, hasNearbyChildHint = false, hasNeonColorCast = false
            )
        )

        // ANY living ML label >= 0.35 blocks fast-exit!
        for (cue in listOf("Person", "Cat", "Dog", "Hand", "Shirt", "Toy", "Painting", "Face", "Animal")) {
            assertFalse(
                "ML label '$cue' must block zero-subject fast-exit",
                ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                    emptyScene, cleanAnalysis, roomLabels + (cue to 0.38f), false, false
                )
            )
        }

        // EfficientNet animal / human / infant mass, empty ML labels, neon cast, nearby child hint all block!
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                emptyScene, cleanAnalysis.copy(animalMass = 0.05f), roomLabels, false, false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                emptyScene, cleanAnalysis.copy(humanCueMass = 0.12f), roomLabels, false, false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                emptyScene, cleanAnalysis.copy(infantCueMass = 0.09f), roomLabels, false, false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                emptyScene, cleanAnalysis, emptyList(), false, false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                emptyScene, cleanAnalysis, roomLabels, hasNearbyChildHint = true, hasNeonColorCast = false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canFastExitZeroSubjectNonLandscapeScene(
                emptyScene, cleanAnalysis, roomLabels, hasNearbyChildHint = false, hasNeonColorCast = true
            )
        )
    }

    @Test
    fun scanPipelineOptimizer_headTileAndSoloDepthGuards_preserveAllSubjectsAndCoupleSelfies() {
        // Tiny distant crowd blob (>= 6 persons, < 22% width, < 18% height, < 3.2% area) skips redundant deep tile & extreme rotated YuNet
        assertFalse(
            ScanPipelineOptimizer.shouldRunDeepHeadTileRescue(
                scenePersonCount = 8, tileWidthFrac = 0.12f, tileHeightFrac = 0.13f, tileAreaFrac = 0.016f,
                isSmallScenicRescue = false, forceDeepRescue = false
            )
        )
        // Wide foreground person cropped at bottom frame edge (w >= 22%) MUST keep deep rescue!
        assertTrue(
            ScanPipelineOptimizer.shouldRunDeepHeadTileRescue(
                scenePersonCount = 10, tileWidthFrac = 0.28f, tileHeightFrac = 0.10f, tileAreaFrac = 0.028f,
                isSmallScenicRescue = false, forceDeepRescue = false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.shouldRunExtremeRotatedYuNetOnHeadTile(
                scenePersonCount = 7, tileAreaFrac = 0.020f, minRawSidePx = 140,
                isSmallScenicRescue = false, forceDeepRescue = false
            )
        )

        // Sideways couple selfie (1-2 YOLO persons, large tile) ALWAYS runs both deep rescue & rotated YuNet!
        assertTrue(
            ScanPipelineOptimizer.shouldRunDeepHeadTileRescue(
                scenePersonCount = 1, tileWidthFrac = 0.55f, tileHeightFrac = 0.40f, tileAreaFrac = 0.22f,
                isSmallScenicRescue = false, forceDeepRescue = false
            )
        )
        assertTrue(
            ScanPipelineOptimizer.shouldRunExtremeRotatedYuNetOnHeadTile(
                scenePersonCount = 1, tileAreaFrac = 0.22f, minRawSidePx = 300,
                isSmallScenicRescue = false, forceDeepRescue = false
            )
        )

        // Manual Rescan (forceDeepRescue = true) or small scenic rescue NEVER skips deep rescue!
        assertTrue(
            ScanPipelineOptimizer.shouldRunDeepHeadTileRescue(
                scenePersonCount = 12, tileWidthFrac = 0.10f, tileHeightFrac = 0.10f, tileAreaFrac = 0.010f,
                isSmallScenicRescue = false, forceDeepRescue = true
            )
        )
        assertTrue(
            ScanPipelineOptimizer.shouldRunDeepHeadTileRescue(
                scenePersonCount = 12, tileWidthFrac = 0.10f, tileHeightFrac = 0.10f, tileAreaFrac = 0.010f,
                isSmallScenicRescue = true, forceDeepRescue = false
            )
        )
        assertTrue(
            ScanPipelineOptimizer.shouldRunExtremeRotatedYuNetOnHeadTile(
                scenePersonCount = 12, tileAreaFrac = 0.015f, minRawSidePx = 120,
                isSmallScenicRescue = false, forceDeepRescue = true
            )
        )

        // Solo portrait Depth Anything V2 deferral
        assertTrue(
            ScanPipelineOptimizer.canDeferEagerDepthForCleanSoloSubject(
                gate1Count = 1, scenePersonCount = 1, hasPrintCue = false, toyScene = false,
                depictedFaceCount = 0, minFaceRelWidth = 0.14f, soloScrfdConfidence = 0.86f, hasWholeAnimal = false
            )
        )
        // Multi-person, print cue, toy, animal, depicted face, small face, or weak SCRFD keep eager Depth!
        assertFalse(
            ScanPipelineOptimizer.canDeferEagerDepthForCleanSoloSubject(
                gate1Count = 2, scenePersonCount = 2, hasPrintCue = false, toyScene = false,
                depictedFaceCount = 0, minFaceRelWidth = 0.14f, soloScrfdConfidence = 0.86f, hasWholeAnimal = false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canDeferEagerDepthForCleanSoloSubject(
                gate1Count = 1, scenePersonCount = 1, hasPrintCue = true, toyScene = false,
                depictedFaceCount = 0, minFaceRelWidth = 0.14f, soloScrfdConfidence = 0.86f, hasWholeAnimal = false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canDeferEagerDepthForCleanSoloSubject(
                gate1Count = 1, scenePersonCount = 1, hasPrintCue = false, toyScene = false,
                depictedFaceCount = 0, minFaceRelWidth = 0.04f, soloScrfdConfidence = 0.86f, hasWholeAnimal = false
            )
        )
        assertFalse(
            ScanPipelineOptimizer.canDeferEagerDepthForCleanSoloSubject(
                gate1Count = 1, scenePersonCount = 1, hasPrintCue = false, toyScene = false,
                depictedFaceCount = 0, minFaceRelWidth = 0.14f, soloScrfdConfidence = 0.65f, hasWholeAnimal = false
            )
        )
    }

    // ──────────────────────────────────────────────────────────────────────────
    // 4. PetFaceAlignmentEngine: Rotated Candidate Ranking
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    fun petFaceAlignment_rotatedCandidateRankScore_prefersFullTwoEyeOverProfileFallback() {
        val fullTwoEye = PetFaceAlignmentEngine.rotatedCandidateRankScore(0.64f, isProfileFallback = false)
        val profileSameConf = PetFaceAlignmentEngine.rotatedCandidateRankScore(0.64f, isProfileFallback = true)
        val profileMuchStronger = PetFaceAlignmentEngine.rotatedCandidateRankScore(0.78f, isProfileFallback = true)

        assertTrue("2-eye alignment should outrank profile fallback at equal confidence", fullTwoEye > profileSameConf)
        assertTrue("Strong profile fallback should still outrank much weaker 2-eye hit", profileMuchStronger > fullTwoEye)
    }

    // ──────────────────────────────────────────────────────────────────────────
    // 5. VideoAndOcclusionMatcher: Occluded Known-Person & Video Tracklets
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    fun occludedKnownPersonMatcher_recoversWithOutfitOrCompanionsAndBlocksUnestablishedOrRivals() {
        val tNow = 1_700_000_000_000L
        val qFace = unitBasis(512, 0)
        val qTorso = makeDeepOsnetTorso(primary = 0, ortho = 1, cosSim = 1f)

        val alice = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alice",
            centroid = vecAtCosine(512, 0, 1, 0.36f),
            sampleCount = 12,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = tNow - 15L * 60_000L,
                    torsoDescriptor = makeDeepOsnetTorso(primary = 0, ortho = 2, cosSim = 0.84f)
                )
            ),
            companionAdultCounts = mapOf("p_friend1" to 4, "p_friend2" to 3)
        )
        val bob = FaceClusteringEngine.ClusterCandidate(
            personId = "p_bob",
            centroid = vecAtCosine(512, 0, 3, 0.22f), // faceMargin = 0.14 >= 0.09
            sampleCount = 8,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = tNow - 15L * 60_000L,
                    torsoDescriptor = makeDeepOsnetTorso(primary = 0, ortho = 4, cosSim = 0.40f) // torsoMargin = 0.44
                )
            )
        )

        // Path A: upper-face 0.36 + same-outing OSNet torso 0.84 -> no-drift recovery!
        val matchA = VideoAndOcclusionMatcher.findOccludedKnownPersonMatch(
            faceEmbedding = qFace,
            faceTorsoDescriptor = qTorso,
            photoEpochMs = tNow,
            coOccurringPersonIdsInPhoto = emptySet(),
            candidates = listOf(alice, bob),
            forbiddenPersonIds = emptySet(),
            alreadyUsedPersonIds = emptySet()
        )
        assertNotNull(matchA)
        assertEquals("p_alice", matchA!!.personId)
        assertEquals(0.33f, matchA.requiredThreshold, 1e-4f)

        // Path B: upper-face 0.38 + >= 2 shared companions (even without torso!) -> recovers!
        val aliceNoTorso = alice.copy(centroid = vecAtCosine(512, 0, 1, 0.38f), recentMoments = emptyList())
        val matchB = VideoAndOcclusionMatcher.findOccludedKnownPersonMatch(
            faceEmbedding = qFace,
            faceTorsoDescriptor = null,
            photoEpochMs = tNow,
            coOccurringPersonIdsInPhoto = setOf("p_friend1", "p_friend2"),
            candidates = listOf(aliceNoTorso, bob),
            forbiddenPersonIds = emptySet(),
            alreadyUsedPersonIds = emptySet()
        )
        assertNotNull(matchB)
        assertEquals("p_alice", matchB!!.personId)

        // Negative 1: ambiguous shared outfit (bob wearing similar jacket: torso = 0.81 -> torsoMargin = 0.03 < 0.07) -> blocked!
        val bobSameOutfit = bob.copy(
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = tNow - 10L * 60_000L,
                    torsoDescriptor = makeDeepOsnetTorso(primary = 0, ortho = 5, cosSim = 0.81f)
                )
            )
        )
        assertNull(
            "Ambiguous shared outfit must block occluded torso recovery",
            VideoAndOcclusionMatcher.findOccludedKnownPersonMatch(
                qFace, qTorso, tNow, emptySet(), listOf(alice, bobSameOutfit), emptySet(), emptySet()
            )
        )

        // Negative 2: unestablished unnamed cluster (sampleCount < 3) -> blocked!
        val tinyCluster = alice.copy(isNamed = false, sampleCount = 2)
        assertNull(
            VideoAndOcclusionMatcher.findOccludedKnownPersonMatch(
                qFace, qTorso, tNow, emptySet(), listOf(tinyCluster, bob), emptySet(), emptySet()
            )
        )

        // Negative 3: youth cluster -> blocked!
        assertNull(
            VideoAndOcclusionMatcher.findOccludedKnownPersonMatch(
                qFace, qTorso, tNow, emptySet(),
                listOf(alice.copy(ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD), bob),
                emptySet(), emptySet()
            )
        )

        // Negative 4: close rival (faceMargin < 0.09) -> blocked!
        val closeBob = bob.copy(centroid = vecAtCosine(512, 0, 3, 0.31f))
        assertNull(
            VideoAndOcclusionMatcher.findOccludedKnownPersonMatch(
                qFace, qTorso, tNow, emptySet(), listOf(alice, closeBob), emptySet(), emptySet()
            )
        )
    }

    @Test
    fun spatialVideoTrackletMatcher_poolsTop2SharpFramesAndRejectsUnlinkedOrRivals() {
        val target = unitBasis(512, 0)
        val sharp0 = vecAtCosine(512, 0, 1, 0.56f)
        val blurry1 = vecAtCosine(512, 0, 2, 0.45f) // slightly noisier motion-blurred middle frame
        val sharp2 = vecAtCosine(512, 0, 3, 0.56f) // dot(sharp0, sharp2) = 0.313, dot(sharp0, blurry1) = 0.252 -> let's ensure inter-frame cos >= 0.45!

        // Build coherent tracklet embeddings around target: sharp frames at cos=0.72, blurry frame lower quality at cos=0.58
        val f0 = mixWithBase(target, 1, 0.72f)
        val f1Blur = mixWithBase(target, 2, 0.58f) // dot(f0, f1) = 0.418 -> lift slightly to 0.66 so spatial+appearance links!
        val f1Linked = mixWithBase(target, 2, 0.66f) // dot(f0, f1Linked) = 0.475 >= 0.45
        val f2 = mixWithBase(target, 3, 0.72f) // dot(f0, f2) = 0.518 >= 0.45

        val obs = listOf(
            FaceClusteringEngine.VideoTrackObservation(
                frameIndex = 0, observationIndex = 0, embedding = f0, qualityScore = 0.88f,
                bboxLeft = 0.30f, bboxTop = 0.20f, bboxRight = 0.50f, bboxBottom = 0.45f
            ),
            FaceClusteringEngine.VideoTrackObservation(
                frameIndex = 1, observationIndex = 0, embedding = f1Linked, qualityScore = 0.25f,
                bboxLeft = 0.32f, bboxTop = 0.21f, bboxRight = 0.52f, bboxBottom = 0.46f
            ),
            FaceClusteringEngine.VideoTrackObservation(
                frameIndex = 2, observationIndex = 0, embedding = f2, qualityScore = 0.85f,
                bboxLeft = 0.33f, bboxTop = 0.22f, bboxRight = 0.53f, bboxBottom = 0.47f
            )
        )

        val alice = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alice",
            centroid = target,
            sampleCount = 10,
            isNamed = true
        )
        val bob = FaceClusteringEngine.ClusterCandidate(
            personId = "p_bob",
            centroid = vecAtCosine(512, 0, 9, 0.25f),
            sampleCount = 10,
            isNamed = true
        )

        // Positive: pools ONLY top-2 sharp frames (frames 0 and 2, ignoring low-quality frame 1!)
        val matches = VideoAndOcclusionMatcher.matchSpatiallyTrackedVideoHumans(
            observations = obs,
            candidates = listOf(alice, bob),
            alreadyUsedPersonIds = emptySet()
        )
        assertEquals(1, matches.size)
        assertEquals("p_alice", matches[0].personId)
        assertEquals(2, matches[0].memberFrameCount)
        assertEquals(0, matches[0].representativeFrameIndex)
        assertTrue("Pooled top-2 sharp similarity should exceed single-frame 0.72 (got ${matches[0].pooledSimilarity})", matches[0].pooledSimilarity > 0.78f)

        // Negative 1: unlinked distant boxes across frames (IoU = 0, centerDist > 0.50) must NOT form a tracklet!
        val unlinkedObs = listOf(
            obs[0],
            obs[2].copy(bboxLeft = 0.75f, bboxTop = 0.70f, bboxRight = 0.92f, bboxBottom = 0.90f)
        )
        assertTrue(
            "Spatially unlinked distant faces must not pool",
            VideoAndOcclusionMatcher.matchSpatiallyTrackedVideoHumans(unlinkedObs, listOf(alice, bob), emptySet()).isEmpty()
        )

        // Negative 2: close rival within < 0.11 margin must block!
        // Note: pooled(f0, f2) has dot ~0.825 with target, so cos=0.92 with target gives ~0.759 with pooled (margin ~0.066 < 0.11).
        val closeRival = bob.copy(centroid = vecAtCosine(512, 0, 9, 0.92f))
        assertTrue(
            "Close rival must block video tracklet match",
            VideoAndOcclusionMatcher.matchSpatiallyTrackedVideoHumans(obs, listOf(alice, closeRival), emptySet()).isEmpty()
        )

        // Silence unused local vars check
        assertTrue(sharp0[0] > 0f && blurry1[0] > 0f && sharp2[0] > 0f && f1Blur[0] > 0f)
    }
}
