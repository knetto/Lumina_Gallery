package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.BurstFrameSnapshot
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.GeoAnchor
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine.PetLandmarkPoint
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine.PetViewpoint
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SparseKnnClusterIndex
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.abs

/**
 * Unit & regression tests for the 5 Must-Have AI speed & accuracy leaps (v2.3.79):
 *  1. NPU-first YOLO empty-scene fast-exit & parallel ML Kit || SCRFD overlap guards.
 *  2. Pet viewpoint classification (AP-10K 17-point), `"LPR3"` prototype codec + backward compat,
 *     viewpoint-diverse prototype retention & Household Closed-World Bayesian Pet Prior.
 *  3. Set-Transformer loader/scoring (permutation equivariance & fast-skip), burst motion cue.
 *  4. Uncapped Sparse k-NN Graph Consolidation (`> 850` nodes, tail reunion, Cannot-Link safety),
 *     quality-uncertainty precision weights & chronological era-proximal trajectory scoring.
 *  5. Forward-compatible `YOLOE-11m-seg` extended classes & bimodal cuddling multi-pet mask split.
 */
class MustHaveAiLeapsTest {

    private fun unitVec(dim: Int, vararg comps: Pair<Int, Float>): FloatArray {
        val v = FloatArray(dim)
        for ((i, x) in comps) v[i] = x
        return FaceClusteringEngine.l2Normalize(v)
    }

    // --- Must-Have #1: NPU-first empty-scene fast-exit & parallel ML Kit || SCRFD ---

    @Test
    fun yoloFirstTriageAndEmptySceneFastExit_guardsAreLosslessAndStrict() {
        assertTrue(
            SmartRecognitionManager.shouldUseYoloFirstEmptySceneTriage(
                isVideo = false,
                yoloOnQnnNpu = true,
                hasFlagshipScrfd = true,
                hasNearbyChildHint = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldUseYoloFirstEmptySceneTriage(
                isVideo = true,
                yoloOnQnnNpu = true,
                hasFlagshipScrfd = true,
                hasNearbyChildHint = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldUseYoloFirstEmptySceneTriage(
                isVideo = false,
                yoloOnQnnNpu = false,
                hasFlagshipScrfd = true,
                hasNearbyChildHint = false
            )
        )
        val emptyOverview = SemanticSegmentationEngine.SceneOverview(emptyList(), emptyList(), emptyList(), emptyList())
        assertTrue(
            SmartRecognitionManager.canFastExitEmptySceneAfterTriage(
                sceneOverview = emptyOverview,
                wholeAnimal = null,
                rawMlLabels = listOf("Sky" to 0.92f, "Landscape" to 0.85f),
                hasNearbyChildHint = false,
                hasNeonColorCast = false
            )
        )
        // Must NOT fast-exit if YOLO saw a person, animal, teddy, or pet_head
        val withPetHead = emptyOverview.copy(
            petHeads = listOf(
                SemanticSegmentationEngine.SceneAnimal(
                    PersonMemoryEngine.FaceBox(0.2f, 0.2f, 0.4f, 0.4f), 0.7f,
                    SemanticSegmentationEngine.YOLOE_CLASS_PET_HEAD
                )
            )
        )
        assertFalse(
            SmartRecognitionManager.canFastExitEmptySceneAfterTriage(
                sceneOverview = withPetHead,
                wholeAnimal = null,
                rawMlLabels = listOf("Sky" to 0.92f),
                hasNearbyChildHint = false,
                hasNeonColorCast = false
            )
        )
        // Must NOT fast-exit on neon color cast or nearby child burst hint
        assertFalse(
            SmartRecognitionManager.canFastExitEmptySceneAfterTriage(
                sceneOverview = emptyOverview,
                wholeAnimal = null,
                rawMlLabels = listOf("Sky" to 0.92f),
                hasNearbyChildHint = false,
                hasNeonColorCast = true
            )
        )
        assertTrue(SmartRecognitionManager.shouldOverlapMlKitFaceWithScrfd(isScrfdAccelerated = true, isVideo = false))
        assertFalse(SmartRecognitionManager.shouldOverlapMlKitFaceWithScrfd(isScrfdAccelerated = false, isVideo = false))
    }

    // --- Must-Have #2: Pet viewpoint, LPR3 codec, viewpoint diversity, Household prior ---

    @Test
    fun classifyPetViewpoint_distinguishesFrontProfileAndDorsalCurled() {
        val front = listOf(
            PetLandmarkPoint(120f, 80f, 0.9f), // L eye
            PetLandmarkPoint(80f, 80f, 0.9f),  // R eye
            PetLandmarkPoint(100f, 110f, 0.9f),// nose
            PetLandmarkPoint(100f, 150f, 0.8f) // neck
        )
        assertEquals(PetViewpoint.FRONT_FACE, PetFaceAlignmentEngine.classifyPetViewpoint(front))

        val leftProf = listOf(
            PetLandmarkPoint(90f, 80f, 0.85f),  // 1 eye visible
            PetLandmarkPoint(0f, 0f, 0.1f),
            PetLandmarkPoint(60f, 100f, 0.85f), // nose left of neck
            PetLandmarkPoint(120f, 130f, 0.8f)
        )
        assertEquals(PetViewpoint.LEFT_PROFILE, PetFaceAlignmentEngine.classifyPetViewpoint(leftProf))

        val rightProf = listOf(
            PetLandmarkPoint(0f, 0f, 0.1f),
            PetLandmarkPoint(110f, 80f, 0.85f),
            PetLandmarkPoint(145f, 100f, 0.85f), // nose right of neck
            PetLandmarkPoint(85f, 130f, 0.8f)
        )
        assertEquals(PetViewpoint.RIGHT_PROFILE, PetFaceAlignmentEngine.classifyPetViewpoint(rightProf))

        val dorsal = MutableList(17) { PetLandmarkPoint(0f, 0f, 0.05f) }.apply {
            this[3] = PetLandmarkPoint(100f, 60f, 0.8f)  // neck
            this[4] = PetLandmarkPoint(100f, 180f, 0.8f) // tail base
            this[5] = PetLandmarkPoint(70f, 90f, 0.75f)  // L shoulder
        }
        assertEquals(PetViewpoint.DORSAL_CURLED, PetFaceAlignmentEngine.classifyPetViewpoint(dorsal))
    }

    @Test
    fun prototypeCodecLpr3_roundTripsViewpointAndQualityWeight_andDecodesLegacy() {
        val v1 = unitVec(8, 0 to 1f)
        val v2 = unitVec(8, 1 to 1f)
        val protos = listOf(
            FacePrototype(v1, FaceAgeBand.STANDARD, 1000L, 2000L, 3, true, PetViewpoint.FRONT_FACE.code, 0.92f),
            FacePrototype(v2, FaceAgeBand.YOUNG_CHILD, 3000L, 4000L, 2, false, PetViewpoint.LEFT_PROFILE.code, 0.48f)
        )
        val encoded = FaceClusteringEngine.encodePrototypes(protos)
        assertTrue(FaceClusteringEngine.hasMultiAgeOrMultiplePrototypes(encoded, isPet = true))
        assertTrue(FaceClusteringEngine.hasMultiAgeOrMultiplePrototypes(encoded, isPet = false))
        val decoded = FaceClusteringEngine.decodePrototypes(encoded)
        assertEquals(2, decoded.size)
        assertEquals(PetViewpoint.FRONT_FACE.code, decoded[0].viewpointCode)
        assertEquals(0.92f, decoded[0].qualityWeight, 1e-4f)
        assertTrue(decoded[0].isUserConfirmed)
        assertEquals(PetViewpoint.LEFT_PROFILE.code, decoded[1].viewpointCode)
        assertEquals(0.48f, decoded[1].qualityWeight, 1e-4f)
    }

    @Test
    fun petPrototypeBank_preservesRareFlankViewpointAgainstAbundantFrontShots() {
        val bank = mutableListOf(
            FacePrototype(unitVec(16, 0 to 1f), viewpointCode = PetViewpoint.LEFT_PROFILE.code, sampleCount = 2)
        )
        var cur: List<FacePrototype> = bank
        for (k in 1..6) {
            cur = FaceClusteringEngine.updatePrototypeBank(
                existing = cur,
                newEmbedding = unitVec(16, k to 1f),
                ageBand = FaceAgeBand.STANDARD,
                photoEpochMs = k * 100_000L,
                sampleWeight = 0.9f,
                maxPrototypes = 4,
                isPet = true,
                viewpointCode = PetViewpoint.FRONT_FACE.code
            )
        }
        assertTrue(
            "Rare LEFT_PROFILE prototype must survive compaction when FRONT_FACE fills bank",
            cur.any { it.viewpointCode == PetViewpoint.LEFT_PROFILE.code }
        )
    }

    @Test
    fun householdPetPrior_boostsOnlyHomeOrOwnerMatchWithCleanCoatAndNoNegatives() {
        val homeLoc = GeoAnchor(latitude = 52.3702, longitude = 4.8952, photoCount = 12, distinctDays = 6)
        val cand = ClusterCandidate(
            personId = "dog_1",
            centroid = unitVec(PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM, 224 to 1f),
            sampleCount = 8,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            companionAdultCounts = mapOf("owner_a" to 5),
            recurringLocations = listOf(homeLoc)
        )
        val atHome = PhotoMatchContext(latitude = 52.3703, longitude = 4.8953)
        val bonusDog = PetRecognitionEngine.computeHouseholdPetPriorBonus(
            species = PetRecognitionEngine.PetSpecies.DOG,
            context = atHome,
            candidate = cand,
            rawSim = 0.56f,
            embeddingDim = PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM,
            coatCompatible = true
        )
        assertEquals(0.022f, bonusDog, 1e-4f)

        val bonusCat = PetRecognitionEngine.computeHouseholdPetPriorBonus(
            species = PetRecognitionEngine.PetSpecies.CAT,
            context = atHome,
            candidate = cand.copy(entityKind = PersonClusterEntity.KIND_PET_CAT),
            rawSim = 0.56f,
            embeddingDim = PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM,
            coatCompatible = true
        )
        assertEquals(0.012f, bonusCat, 1e-4f)

        // Rejected when negative prototype exists or coat fails
        assertEquals(
            0f,
            PetRecognitionEngine.computeHouseholdPetPriorBonus(
                PetRecognitionEngine.PetSpecies.DOG,
                atHome,
                cand.copy(negativePrototypes = listOf(unitVec(PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM, 225 to 1f))),
                0.56f,
                PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM,
                true
            ),
            1e-5f
        )
        assertEquals(
            0f,
            PetRecognitionEngine.computeHouseholdPetPriorBonus(
                PetRecognitionEngine.PetSpecies.DOG,
                atHome,
                cand,
                0.56f,
                PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM,
                false
            ),
            1e-5f
        )
    }

    // --- Must-Have #3: Set-Transformer & 3-Frame Burst Motion Cue ---

    @Test
    fun burstFaceMotion_detectsLinearWalkingPasserby_protectsSteadySubjectAndCameraPans() {
        val t0 = 1_700_000_000_000L
        val h1 = BurstFrameSnapshot(
            albumId = "trip",
            epochMs = t0,
            dHash64 = 0x0F0F_0F0F_0F0F_0F0FL,
            faceBoxes = listOf(
                PersonMemoryEngine.FaceBox(0.45f, 0.30f, 0.55f, 0.45f), // posed subject
                PersonMemoryEngine.FaceBox(0.10f, 0.35f, 0.16f, 0.44f)  // walking stranger
            ),
            absEulerY = listOf(4f, 55f)
        )
        val h2 = BurstFrameSnapshot(
            albumId = "trip",
            epochMs = t0 + 1_000L,
            dHash64 = 0x0F0F_0F0F_0F0F_0F0EL, // 1 bit flip: stationary camera!
            faceBoxes = listOf(
                PersonMemoryEngine.FaceBox(0.452f, 0.301f, 0.552f, 0.451f),
                PersonMemoryEngine.FaceBox(0.16f, 0.35f, 0.22f, 0.44f)
            ),
            absEulerY = listOf(5f, 52f)
        )
        val walker = FaceClusteringEngine.assessBurstFaceMotion(
            targetBox = PersonMemoryEngine.FaceBox(0.22f, 0.35f, 0.28f, 0.44f),
            targetAbsEulerY = 50f,
            targetAlbumId = "trip",
            targetEpochMs = t0 + 2_000L,
            targetDHash64 = 0x0F0F_0F0F_0F0F_0F0CL,
            history = listOf(h1, h2)
        )
        assertEquals(-1, walker.burstMotionState)
        assertTrue(walker.directionConsistency >= 0.9f)

        val steady = FaceClusteringEngine.assessBurstFaceMotion(
            targetBox = PersonMemoryEngine.FaceBox(0.453f, 0.300f, 0.553f, 0.450f),
            targetAbsEulerY = 3f,
            targetAlbumId = "trip",
            targetEpochMs = t0 + 2_000L,
            targetDHash64 = 0x0F0F_0F0F_0F0F_0F0CL,
            history = listOf(h1, h2)
        )
        assertEquals(1, steady.burstMotionState)

        // Camera pan (> 12 Hamming bits) must return neutral (0)
        val panned = FaceClusteringEngine.assessBurstFaceMotion(
            targetBox = PersonMemoryEngine.FaceBox(0.22f, 0.35f, 0.28f, 0.44f),
            targetAbsEulerY = 50f,
            targetAlbumId = "trip",
            targetEpochMs = t0 + 2_000L,
            targetDHash64 = 0xFFFF_FFFF_0000_0000uL.toLong(),
            history = listOf(h1, h2)
        )
        assertEquals(0, panned.burstMotionState)

        // Logit shift reflects motion cue while leaving named people untouched
        val walkerShift = QwenRoleReasonerCore.galleryPriorLogitShift(
            QwenRoleReasonerCore.FaceGalleryPrior(burstMotionState = -1)
        )
        assertEquals(-0.40f, walkerShift, 1e-4f)
        val namedShift = QwenRoleReasonerCore.galleryPriorLogitShift(
            QwenRoleReasonerCore.FaceGalleryPrior(isNamedOrFavorite = true, burstMotionState = -1)
        )
        assertEquals(0.45f, namedShift, 1e-4f)
    }

    @Test
    fun sceneRoleSetTransformer_ifPackaged_isPermutationEquivariantAndFast() {
        if (!SceneRoleSetTransformer.isAvailable) return
        val inputs = (0 until 6).map { i ->
            FaceClusteringEngine.FaceSalienceInput(
                index = i,
                box = PersonMemoryEngine.FaceBox(0.1f + i * 0.12f, 0.3f, 0.18f + i * 0.12f, 0.45f),
                sharpnessScore = 20f,
                aiSubjectSaliency = if (i < 3) 0.9f else 0.1f,
                aiDepthScore = if (i < 3) 0.85f else 0.2f,
                yoloPersonScore = if (i < 3) 0.9f else 0.2f
            )
        }
        val decs = FaceClusteringEngine.classifyFaceSalienceDetailed(inputs)
        // Warm up lazy model decode + JIT before timing steady-state latency
        repeat(3) { SceneRoleSetTransformer.scoreSceneFaces(inputs, decs) }
        var p1: FloatArray? = null
        var elapsedMs = Double.POSITIVE_INFINITY
        repeat(3) {
            val t0 = System.nanoTime()
            p1 = SceneRoleSetTransformer.scoreSceneFaces(inputs, decs)
            val dt = (System.nanoTime() - t0) / 1e6
            if (dt < elapsedMs) elapsedMs = dt
        }
        assertNotNull(p1)
        assertTrue("Expected < 15 ms warm inference on JVM, got ${elapsedMs}ms", elapsedMs < 15.0)
        val revInputs = inputs.reversed()
        val p2 = SceneRoleSetTransformer.scoreSceneFaces(revInputs, decs)
        assertNotNull(p2)
        for (i in inputs.indices) {
            assertEquals("Permutation equivariance violated at $i", p1!![i], p2!![inputs.lastIndex - i], 1e-4f)
        }
    }

    // --- Must-Have #4: Uncapped Sparse k-NN (> 850 nodes), quality weights, era trajectory ---

    @Test
    fun uncappedSparseKnnConsolidation_reunitesTailFragmentBeyond850AndObeysCannotLink() {
        val rng = Random(20261224L)
        val dim = 64
        val nodes = ArrayList<ClusterCandidate>(960)
        // 900 well-separated random clusters + 1 split pair sitting at indices 910 & 920 (beyond 850!)
        for (i in 0 until 950) {
            val vec = FloatArray(dim) { rng.nextGaussian().toFloat() }
            nodes.add(
                ClusterCandidate(
                    personId = "p_$i",
                    centroid = FaceClusteringEngine.l2Normalize(vec),
                    sampleCount = if (i < 10) 5 else 1,
                    isNamed = i == 0
                )
            )
        }
        val targetVec = unitVec(dim, 0 to 0.95f, 1 to 0.312f)
        val twinVec = unitVec(dim, 0 to 0.95f, 1 to 0.25f) // ~0.998 sim -> must reunite!
        val blockedVec = unitVec(dim, 0 to 0.80f, 1 to 0.60f) // sim~0.947 to target (well above merge th, rigorously tests Cannot-Link) with >0.05 margin vs 0.998 twin pair
        nodes.add(
            ClusterCandidate(
                personId = "tail_target",
                centroid = targetVec,
                sampleCount = 4,
                isNamed = true,
                exemplarEmbeddings = listOf(targetVec),
                cannotLinkPersonIds = setOf("tail_blocked")
            )
        )
        nodes.add(
            ClusterCandidate(
                personId = "tail_split",
                centroid = twinVec,
                sampleCount = 1,
                exemplarEmbeddings = listOf(twinVec)
            )
        )
        nodes.add(
            ClusterCandidate(
                personId = "tail_blocked",
                centroid = blockedVec,
                sampleCount = 1,
                exemplarEmbeddings = listOf(blockedVec)
            )
        )

        val groups = SparseKnnClusterIndex.findUncappedConsolidationGroups(
            rawKindClusters = nodes,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            rejectedPairs = emptySet()
        )
        val mergedGroup = groups.firstOrNull {
            it.targetPersonId == "tail_target" || "tail_target" in it.sourcePersonIds
        }
        assertNotNull("Expected tail_target and tail_split beyond index 850 to reunite!", mergedGroup)
        val allInGroup = setOf(mergedGroup!!.targetPersonId) + mergedGroup.sourcePersonIds
        assertTrue("tail_split must merge into tail_target", "tail_split" in allInGroup)
        assertFalse("Cannot-Link tail_blocked must NEVER merge into tail_target", "tail_blocked" in allInGroup)
    }

    @Test
    fun qualityPrecisionWeight_andEraTrajectoryBonus_resistBlurryDrift() {
        val sharpFront = FaceClusteringEngine.computeFaceQualityPrecisionWeight(
            rawFeatureNorm = 24f, absEulerY = 5f, sharpness = 26f, isOccluded = false, faceWidthPx = 120f
        )
        val blurryProfile = FaceClusteringEngine.computeFaceQualityPrecisionWeight(
            rawFeatureNorm = 15f, absEulerY = 65f, sharpness = 6f, isOccluded = true, faceWidthPx = 32f
        )
        assertTrue("Sharp frontal must outweigh blurry occluded profile", sharpFront > blurryProfile * 2.5f)
        assertEquals(1.0f, sharpFront, 1e-4f)
        assertEquals(0.25f, blurryProfile, 1e-4f)

        val dayMs = 86_400_000L
        val y2018 = 1_514_764_800_000L
        val y2024 = y2018 + 6L * 365L * dayMs
        val bonus = FaceClusteringEngine.computeEraTrajectoryBonus(
            queryEpochMs = y2018 + 90L * dayMs,
            protoMinEpochMs = y2018,
            protoMaxEpochMs = y2018 + 30L * dayMs,
            clusterMinEpochMs = y2018,
            clusterMaxEpochMs = y2024,
            ageBand = FaceAgeBand.STANDARD,
            rawSim = 0.50f,
            visualFloor = 0.44f
        )
        assertEquals(0.015f, bonus, 1e-4f)
        assertEquals(
            0f,
            FaceClusteringEngine.computeEraTrajectoryBonus(
                y2018, y2018, y2018, y2018, y2024, FaceAgeBand.STANDARD, 0.35f, 0.44f
            ),
            1e-5f
        )
    }

    // --- Must-Have #5: YOLOE extended classes & cuddling multi-pet mask split ---

    @Test
    fun yoloeExtendedClasses_andTwoLobeCuddlingPetSplit_workCorrectly() {
        assertTrue(SemanticSegmentationEngine.isExtendedAnimalClass(SemanticSegmentationEngine.YOLOE_CLASS_RABBIT))
        assertTrue(SemanticSegmentationEngine.isExtendedAnimalClass(SemanticSegmentationEngine.YOLOE_CLASS_GUINEA_PIG))
        assertTrue(SemanticSegmentationEngine.isExtendedAnimalClass(SemanticSegmentationEngine.YOLOE_CLASS_HAMSTER))
        assertTrue(SemanticSegmentationEngine.isExtendedFakeOrToyClass(SemanticSegmentationEngine.YOLOE_CLASS_PLUSH_TOY))
        assertTrue(SemanticSegmentationEngine.isExtendedFakeOrToyClass(SemanticSegmentationEngine.YOLOE_CLASS_STATUE))
        assertFalse(SemanticSegmentationEngine.isExtendedAnimalClass(SemanticSegmentationEngine.YOLOE_CLASS_PET_HEAD))

        // Build a bimodal 40x20 mask representing two cats cuddling side-by-side with a narrow valley
        val w = 40
        val h = 20
        val mask = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val leftCat = x in 2..15 && y in 2..17
                val rightCat = x in 24..37 && y in 2..17
                val tinyTouch = x in 16..23 && y in 12..13
                if (leftCat || rightCat || tinyTouch) mask[y * w + x] = 0.9f
            }
        }
        val box = PersonMemoryEngine.FaceBox(0.10f, 0.25f, 0.90f, 0.65f)
        val split = SemanticSegmentationEngine.detectMergedTwoLobePetSplit(mask, w, h, box)
        assertNotNull("Expected cuddling two-lobe mask to split cleanly", split)
        assertTrue(split!!.first.right > 0.40f && split.first.right < 0.60f)
        assertTrue(split.second.left > 0.40f && split.second.left < 0.60f)

        // Single solid cat blob must NOT split
        val solid = FloatArray(w * h) { 0.9f }
        assertNull(SemanticSegmentationEngine.detectMergedTwoLobePetSplit(solid, w, h, box))
    }
}
