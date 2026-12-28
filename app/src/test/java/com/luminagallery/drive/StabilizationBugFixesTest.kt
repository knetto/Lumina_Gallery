package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.GraphLabelPropagator
import com.luminagallery.drive.data.repository.ai.OutingEventGraphEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonalRoleAdapter
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine.PetLandmarkPoint
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine.PetViewpoint
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Targeted regression suite covering the stabilization bug-fix pass across:
 *  - PersonalRoleAdapter single-class collapse & slot-17 inversion guards
 *  - OutingEventGraphEngine crisp 1-photo friend protection & non-outing rival checks
 *  - GraphLabelPropagator bidirectional excludedPhotoIds & cross-bridge cannotLink guards
 *  - FaceSecondOpinion passerby/blurry, singleton, rejected-pair, and same-photo rival guards
 *  - PetFaceAlignmentEngine 2-eye 3/4 vs 1-eye side LEFT_PROFILE/RIGHT_PROFILE parity
 *  - SemanticSegmentationEngine physical aspect ratio two-lobe pet split
 *  - FaceClusteringEngine LNG2 model-versioned negative prototypes & motion-photo drift sign
 *  - SemanticEmbeddingCodec same-name human+pet collision handling
 *  - SubjectVerificationJury openSetSoftmax calibration
 *  - FaceEmbeddingEngine lock-free in-memory avatar cache revision bumping
 */
class StabilizationBugFixesTest {

    private fun unitVec512(seed: Int): FloatArray {
        val v = FloatArray(512) { i ->
            (((i + 1) * (seed * 31 + 17) % 997) - 498).toFloat()
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun mixUnit(a: FloatArray, b: FloatArray, alpha: Float): FloatArray {
        val out = FloatArray(a.size) { i -> alpha * a[i] + (1f - alpha) * b[i] }
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun humanCandidate(
        id: String,
        emb: FloatArray,
        sampleCount: Int = 6,
        isNamed: Boolean = false,
        isFavorite: Boolean = false,
        photoIds: Set<String> = emptySet(),
        cannotLink: Set<String> = emptySet(),
        excludedPhotos: Set<String> = emptySet(),
        negatives: List<FloatArray> = emptyList()
    ): ClusterCandidate = ClusterCandidate(
        personId = id,
        centroid = emb,
        sampleCount = sampleCount,
        isNamed = isNamed,
        photoIds = photoIds,
        memoryId = if (isNamed) "mem_$id" else null,
        entityKind = PersonClusterEntity.KIND_HUMAN,
        ageBand = FaceAgeBand.STANDARD,
        minPhotoEpochMs = 1_700_000_000_000L,
        maxPhotoEpochMs = 1_700_000_100_000L,
        exemplarEmbeddings = listOf(emb),
        prototypes = listOf(FacePrototype(emb, FaceAgeBand.STANDARD, 1_700_000_000_000L, 1_700_000_100_000L, sampleCount)),
        negativePrototypes = negatives,
        cannotLinkPersonIds = cannotLink,
        excludedPhotoIds = excludedPhotos,
        isFavorite = isFavorite,
        embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
    )

    // -------------------------------------------------------------------------
    // 1. PersonalRoleAdapter single-class guard & slot-17 non-inversion
    // -------------------------------------------------------------------------

    @Test
    fun personalRoleAdapterRefusesSingleClassCollapseAndZeroesSlot17() {
        val baseFace = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.35f, 0.25f, 0.55f, 0.55f),
            sharpnessScore = 18f,
            absEulerY = 8f,
            aiSubjectSaliency = 0.85f,
            aiDepthScore = 0.80f
        )
        val featsHighBase = PersonalRoleAdapter.extractFeaturesFromSalienceInput(baseFace, listOf(baseFace), baseRoleProb = 0.95f)
        val featsLowBase = PersonalRoleAdapter.extractFeaturesFromSalienceInput(baseFace, listOf(baseFace), baseRoleProb = 0.05f)
        assertEquals("Slot 17 must be zeroed to prevent label-correlation inversion", 0f, featsHighBase[17], 1e-6f)
        assertEquals("Slot 17 must be zeroed regardless of baseRoleProb", 0f, featsLowBase[17], 1e-6f)

        // 10 pure-negative ("Bystander") clicks with 0 positives must NEVER activate an adapter
        val singleClassNeg = (1..10).map { i ->
            PersonalRoleAdapter.FeedbackExample("neg_$i", featsHighBase.copyOf(), -1f, 1_700_000_000_000L + i)
        }
        assertNull("Single-class bystander feedback must not fit an adapter", PersonalRoleAdapter.fit(singleClassNeg))

        // 9 negative + 1 positive (< MIN_EXAMPLES_PER_CLASS = 2) must also stay inactive
        val almostSingle = singleClassNeg.dropLast(1) + PersonalRoleAdapter.FeedbackExample(
            "pos_1", featsHighBase.copyOf(), +1f, 1_700_000_000_100L
        )
        assertNull("Fewer than 2 positive examples must not fit an adapter", PersonalRoleAdapter.fit(almostSingle))

        // With >= 2 positives and >= 2 negatives (>= 6 total), adapter activates cleanly and ignores slot 17
        val balanced = (1..4).map { i ->
            val f = featsHighBase.copyOf().apply { this[17] = -1f } // corrupt slot 17 intentionally
            PersonalRoleAdapter.FeedbackExample("neg_$i", f, -1f, 1_700_000_000_000L + i)
        } + (1..4).map { i ->
            val f = featsHighBase.copyOf().apply { this[1] = 0.8f; this[3] = 0.95f; this[17] = +1f }
            PersonalRoleAdapter.FeedbackExample("pos_$i", f, +1f, 1_700_000_000_050L + i)
        }
        val fitted = PersonalRoleAdapter.fit(balanced)
        assertNotNull(fitted)
        assertEquals("Slot 17 weight must remain strictly 0", 0f, fitted!!.weights[17], 1e-6f)
    }

    // -------------------------------------------------------------------------
    // 2. OutingEventGraphEngine Stage 4 foreground 1-photo friend protection
    // -------------------------------------------------------------------------

    @Test
    fun outingStage4ProtectsCrispForegroundOnePhotoFriendInMultiFaceGroupPhoto() {
        val t0 = 1_714_550_000_000L
        val alice = unitVec512(101)
        val bob = unitVec512(102)
        val friend = unitVec512(103)

        val photos = listOf(
            OutingEventGraphEngine.OutingPhotoMeta("m1", t0),
            OutingEventGraphEngine.OutingPhotoMeta("m2", t0 + 15 * 60_000L),
            OutingEventGraphEngine.OutingPhotoMeta("m3", t0 + 40 * 60_000L),
            OutingEventGraphEngine.OutingPhotoMeta("m4", t0 + 70 * 60_000L)
        )
        val activeFaces = listOf(
            OutingEventGraphEngine.OutingActiveFace("a1", "m1", "alice", alice, null, photoEpochMs = t0, isNamedOrFavoriteOwner = true, ownerSampleCount = 12, photoActiveFaceCount = 2),
            OutingEventGraphEngine.OutingActiveFace("b1", "m1", "bob", bob, null, photoEpochMs = t0, isNamedOrFavoriteOwner = true, ownerSampleCount = 10, photoActiveFaceCount = 2),
            OutingEventGraphEngine.OutingActiveFace("a2", "m2", "alice", alice, null, photoEpochMs = t0 + 15 * 60_000L, isNamedOrFavoriteOwner = true, ownerSampleCount = 12, photoActiveFaceCount = 1),
            OutingEventGraphEngine.OutingActiveFace("b3", "m3", "bob", bob, null, photoEpochMs = t0 + 40 * 60_000L, isNamedOrFavoriteOwner = true, ownerSampleCount = 10, photoActiveFaceCount = 2),
            // Crisp foreground 1-photo friend posing with Bob (roleProb = 0.78f, above 0.62f floor)
            OutingEventGraphEngine.OutingActiveFace("f_friend", "m3", "p_friend", friend, null, photoEpochMs = t0 + 40 * 60_000L, isNamedOrFavoriteOwner = false, ownerSampleCount = 1, photoActiveFaceCount = 2, roleProb = 0.78f),
            OutingEventGraphEngine.OutingActiveFace("a4", "m4", "alice", alice, null, photoEpochMs = t0 + 70 * 60_000L, isNamedOrFavoriteOwner = true, ownerSampleCount = 12, photoActiveFaceCount = 1)
        )
        val clusters = mapOf(
            "alice" to humanCandidate("alice", alice, sampleCount = 12, isNamed = true, photoIds = setOf("m1", "m2", "m4")),
            "bob" to humanCandidate("bob", bob, sampleCount = 10, isNamed = true, photoIds = setOf("m1", "m3")),
            "p_friend" to humanCandidate("p_friend", friend, sampleCount = 1, isNamed = false, photoIds = setOf("m3"))
        )

        val res = OutingEventGraphEngine.analyzeOutingGraph(
            photos = photos,
            activeFaces = activeFaces,
            backgroundSightings = emptyList(),
            clustersById = clusters
        )
        assertFalse(
            "Crisp foreground 1-photo friend (roleProb=0.78) must NOT be demoted as single-moment bystander",
            "f_friend" in res.singleMomentBystanderFaceIds
        )
    }

    // -------------------------------------------------------------------------
    // 3. GraphLabelPropagator bidirectional excludedPhotoIds & cross-bridge firewall
    // -------------------------------------------------------------------------

    @Test
    fun graphLabelPropagatorBlocksBidirectionalExcludedPhotosAndCrossBridgeCannotLink() {
        val baseA = unitVec512(201)
        val n1 = unitVec512(202)
        val n2 = unitVec512(203)
        val oldA = mixUnit(baseA, n1, 0.80f)
        val oldB = mixUnit(baseA, n2, 0.80f)
        val mergedVec = mixUnit(oldA, oldB, 0.50f)
        val bridgeVec = mixUnit(baseA, mixUnit(n1, n2, 0.5f), 0.75f)

        val merged = humanCandidate("target", mergedVec, sampleCount = 10, isNamed = true, photoIds = setOf("p1", "p2"))

        // Reverse exclusion: cand explicitly excluded p1 which belongs to mergedCluster
        val reverseExcludedFrag = humanCandidate(
            id = "frag_rev_excl",
            emb = bridgeVec,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p3"),
            excludedPhotos = setOf("p1")
        )
        assertTrue(
            "Fragment whose excludedPhotoIds intersects mergedCluster.photoIds must be blocked",
            GraphLabelPropagator.findTransitiveBridgeMerges(
                mergedCluster = merged,
                oldCentroidA = oldA,
                oldCentroidB = oldB,
                allClusters = listOf(merged, reverseExcludedFrag),
                rejectedPairs = emptySet()
            ).isEmpty()
        )

        // Cross-bridge cannot-link: frag1 and frag2 are both similar to merged, but cannot-link each other
        val frag1 = humanCandidate(
            id = "frag1",
            emb = bridgeVec,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p3"),
            cannotLink = setOf("frag2")
        )
        val frag2 = humanCandidate(
            id = "frag2",
            emb = bridgeVec,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p4"),
            cannotLink = setOf("frag1")
        )
        val selected = GraphLabelPropagator.findTransitiveBridgeMerges(
            mergedCluster = merged,
            oldCentroidA = oldA,
            oldCentroidB = oldB,
            allClusters = listOf(merged, frag1, frag2),
            rejectedPairs = emptySet()
        )
        assertTrue(
            "At most one of two cannot-link bridge fragments may be absorbed into mergedCluster",
            selected.size <= 1
        )
    }

    // -------------------------------------------------------------------------
    // 4. FaceSecondOpinion hardened rival disambiguation guards
    // -------------------------------------------------------------------------

    @Test
    fun faceSecondOpinionEnforcesPasserbySingletonRejectedAndSamePhotoRivalGuards() {
        val twinA = unitVec512(301)
        val twinB = unitVec512(302)
        val query = mixUnit(mixUnit(twinA, twinB, 0.52f), unitVec512(303), 0.75f)
        val cA = humanCandidate("twinA", twinA, sampleCount = 6, isNamed = true)
        val cB = humanCandidate("twinB", twinB, sampleCount = 6, isNamed = true)
        val baseFace = PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = query,
            qualityScore = 0.85f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 1_700_000_000_000L,
            forbiddenPersonIds = emptySet(),
            context = PhotoMatchContext()
        )

        // 1. Background passerby must be refused
        val passerbyFace = baseFace.copy(isBackgroundPasserby = true)
        assertNull(
            FaceSecondOpinion.disambiguateAmbiguousRivals(
                face = passerbyFace,
                candidates = listOf(cA, cB),
                unavailable = emptySet(),
                rejectedPairs = emptySet(),
                verify = { id -> if (id == "twinB") 0.68f else 0.20f }
            )
        )

        // 2. Unnamed singleton winner must be refused
        val singletonB = cB.copy(sampleCount = 1, isNamed = false, isFavorite = false)
        assertNull(
            FaceSecondOpinion.disambiguateAmbiguousRivals(
                face = baseFace,
                candidates = listOf(cA, singletonB),
                unavailable = emptySet(),
                rejectedPairs = emptySet(),
                verify = { id -> if (id == "twinB") 0.68f else 0.20f }
            )
        )

        // 3. Same-photo rival beating us cleanly for twinB must veto stealing twinB
        val strongerSamePhotoFace = baseFace.copy(
            faceIndex = 1,
            embedding = mixUnit(twinB, unitVec512(304), 0.96f)
        )
        assertNull(
            FaceSecondOpinion.disambiguateAmbiguousRivals(
                face = baseFace,
                others = listOf(baseFace, strongerSamePhotoFace),
                candidates = listOf(cA, cB),
                unavailable = emptySet(),
                rejectedPairs = emptySet(),
                verify = { id -> if (id == "twinB") 0.68f else 0.20f }
            )
        )

        // 4. Rejected lookalike rival pair demands stricter consensus margin (>= 0.085)
        val rejectedKey = FaceClusteringEngine.canonicalPairKey("twinA", "twinB")
        val borderlineVerify: (String) -> Float = { id -> if (id == "twinB") 0.56f else 0.44f }
        // consensus margin = 0.45 * (0.56 - 0.44) = 0.054 (minus small primary diff) -> below 0.085!
        assertNull(
            FaceSecondOpinion.disambiguateAmbiguousRivals(
                face = baseFace,
                candidates = listOf(cA, cB),
                unavailable = emptySet(),
                rejectedPairs = setOf(rejectedKey),
                verify = borderlineVerify
            )
        )
    }

    // -------------------------------------------------------------------------
    // 5. PetFaceAlignmentEngine 2-eye 3/4 vs 1-eye side LEFT/RIGHT_PROFILE parity
    // -------------------------------------------------------------------------

    @Test
    fun petViewpointClassifierMatchesBetweenTwoEyeThreeQuarterAndOneEyeProfile() {
        fun kpList(le: PetLandmarkPoint, re: PetLandmarkPoint, nose: PetLandmarkPoint, neck: PetLandmarkPoint): List<PetLandmarkPoint> {
            val pts = MutableList(17) { PetLandmarkPoint(0f, 0f, 0f) }
            pts[0] = le
            pts[1] = re
            pts[2] = nose
            pts[3] = neck
            return pts
        }

        // Upright pet facing viewer-RIGHT: anatomical left eye (viewer-right) at x=110, right eye at x=90, nose at x=145
        val twoEyeRight = kpList(
            le = PetLandmarkPoint(110f, 140f, 0.9f),
            re = PetLandmarkPoint(90f, 140f, 0.9f),
            nose = PetLandmarkPoint(145f, 155f, 0.9f),
            neck = PetLandmarkPoint(95f, 200f, 0.9f)
        )
        val oneEyeRight = kpList(
            le = PetLandmarkPoint(110f, 140f, 0.9f),
            re = PetLandmarkPoint(90f, 140f, 0.05f),
            nose = PetLandmarkPoint(145f, 155f, 0.9f),
            neck = PetLandmarkPoint(95f, 200f, 0.9f)
        )
        assertEquals(PetViewpoint.RIGHT_PROFILE, PetFaceAlignmentEngine.classifyPetViewpoint(twoEyeRight))
        assertEquals(PetViewpoint.RIGHT_PROFILE, PetFaceAlignmentEngine.classifyPetViewpoint(oneEyeRight))

        // Upright pet facing viewer-LEFT: nose at x=55
        val twoEyeLeft = kpList(
            le = PetLandmarkPoint(110f, 140f, 0.9f),
            re = PetLandmarkPoint(90f, 140f, 0.9f),
            nose = PetLandmarkPoint(55f, 155f, 0.9f),
            neck = PetLandmarkPoint(105f, 200f, 0.9f)
        )
        val oneEyeLeft = kpList(
            le = PetLandmarkPoint(110f, 140f, 0.05f),
            re = PetLandmarkPoint(90f, 140f, 0.9f),
            nose = PetLandmarkPoint(55f, 155f, 0.9f),
            neck = PetLandmarkPoint(105f, 200f, 0.9f)
        )
        assertEquals(PetViewpoint.LEFT_PROFILE, PetFaceAlignmentEngine.classifyPetViewpoint(twoEyeLeft))
        assertEquals(PetViewpoint.LEFT_PROFILE, PetFaceAlignmentEngine.classifyPetViewpoint(oneEyeLeft))
    }

    // -------------------------------------------------------------------------
    // 6. SemanticSegmentationEngine physical aspect ratio two-lobe pet split
    // -------------------------------------------------------------------------

    @Test
    fun detectMergedTwoLobePetSplitUsesPhysicalPixelAspectRatio() {
        val w = 40
        val h = 20
        val mask = FloatArray(w * h)
        // Two dense side-by-side pet lobes with a clean zero-density valley in the middle
        for (y in 2 until 18) {
            for (x in 2 until 14) mask[y * w + x] = 0.95f
            for (x in 26 until 38) mask[y * w + x] = 0.95f
        }
        // Square normalized box (0.40 x 0.40): on 16:9 (1920x1080) it is physically wide (768x432, ratio 1.78),
        // whereas on 9:16 (1080x1920) it is physically tall (432x768, ratio 0.56).
        val squareNormBox = PersonMemoryEngine.FaceBox(0.30f, 0.30f, 0.70f, 0.70f)

        val landscapeSplit = SemanticSegmentationEngine.detectMergedTwoLobePetSplit(
            mask = mask, maskW = w, maskH = h, box = squareNormBox, imgW = 1920, imgH = 1080
        )
        assertNotNull("Physically wide 16:9 side-by-side pets must split cleanly", landscapeSplit)

        val portraitSplit = SemanticSegmentationEngine.detectMergedTwoLobePetSplit(
            mask = mask, maskW = w, maskH = h, box = squareNormBox, imgW = 1080, imgH = 1920
        )
        assertNull("Physically narrow 9:16 box must not falsely horizontal-split", portraitSplit)
    }

    // -------------------------------------------------------------------------
    // 7. LNG2 model-versioned negative prototype codec & motion-photo drift sign
    // -------------------------------------------------------------------------

    @Test
    fun negativePrototypeCodecIsolatesModelVersionsAndStaysBackwardCompatible() {
        val v1 = unitVec512(401)
        val v2 = unitVec512(402)
        val blob = FaceClusteringEngine.encodeNegativePrototypes(
            listOf(v1, v2),
            modelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val sameModel = FaceClusteringEngine.decodeNegativePrototypes(
            blob,
            expectedModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        assertEquals(2, sameModel.size)
        assertEquals(1f, FaceClusteringEngine.cosineSimilarity(v1, sameModel[0]), 1e-4f)

        // Different model version must be cleanly ignored (no cross-space ghost negatives)
        val wrongModel = FaceClusteringEngine.decodeNegativePrototypes(
            blob,
            expectedModelVersion = 3
        )
        assertTrue("Cross-model negative prototypes must be ignored", wrongModel.isEmpty())

        // Unfiltered call (expectedModelVersion = 0) still decodes for diagnostics/legacy readers
        val anyModel = FaceClusteringEngine.decodeNegativePrototypes(blob, expectedModelVersion = 0)
        assertEquals(2, anyModel.size)
    }

    @Test
    fun motionPhotoDynamicsUsesOppositeDriftSignForPrevVsNextFrames() {
        // Handheld camera pans right by +0.10 per step while a posing subject stays fixed in the world:
        //   stillBox centerX = 0.50
        //   prev frame centerX = 0.50 - 0.10 = 0.40  (matches expectedDriftSign = -1f)
        //   next frame centerX = 0.50 + 0.10 = 0.60  (matches expectedDriftSign = +1f)
        val still = PersonMemoryEngine.FaceBox(0.45f, 0.40f, 0.55f, 0.60f)
        val prev = PersonMemoryEngine.FaceBox(0.35f, 0.40f, 0.45f, 0.60f)
        val next = PersonMemoryEngine.FaceBox(0.55f, 0.40f, 0.65f, 0.60f)

        val dyn = FaceClusteringEngine.classifyMotionPhotoSubjectDynamics(
            stillBox = still,
            stillEulerY = 4f,
            prevFrameBoxes = listOf(prev to 3f),
            nextFrameBoxes = listOf(next to 5f),
            cameraDriftX = 0.10f,
            cameraDriftY = 0f
        )
        assertEquals(
            "Subject moving strictly with camera pan must be tracked across prev & next as POSING_STILL_SUBJECT",
            FaceClusteringEngine.MotionPhotoDynamicsKind.POSING_STILL_SUBJECT,
            dyn.kind
        )
        assertTrue("Net world displacement after drift cancellation should be ~0, was ${dyn.netDisplacement}", dyn.netDisplacement < 0.01f)
    }

    // -------------------------------------------------------------------------
    // 8. Same-name human + pet query parsing in SemanticEmbeddingCodec
    // -------------------------------------------------------------------------

    @Test
    fun parsePersonAndSceneQueryPreservesAllSameNameTargetsInSingleOrGroup() {
        val targets = listOf(
            SemanticEmbeddingCodec.NamedSearchTarget("human_max", "Max"),
            SemanticEmbeddingCodec.NamedSearchTarget("dog_max", "Max"),
            SemanticEmbeddingCodec.NamedSearchTarget("human_lisa", "Lisa")
        )
        val parsed = SemanticEmbeddingCodec.parsePersonAndSceneQuery("Max at the beach", targets)
        assertEquals(listOf("human_max", "dog_max"), parsed.matchedPersonIds)
        assertEquals(listOf(listOf("human_max", "dog_max")), parsed.matchedPersonIdGroups)
        assertEquals("beach", parsed.remainingSceneQuery)

        val both = SemanticEmbeddingCodec.parsePersonAndSceneQuery("Max and Lisa park", targets)
        assertEquals(2, both.matchedPersonIdGroups.size)
        assertTrue(both.matchedPersonIdGroups.any { it == listOf("human_max", "dog_max") })
        assertTrue(both.matchedPersonIdGroups.any { it == listOf("human_lisa") })
        assertEquals("park", both.remainingSceneQuery)

        val neg = SemanticEmbeddingCodec.parsePersonAndSceneQuery("beach without Max", targets)
        assertEquals(listOf("human_max", "dog_max"), neg.excludedPersonIds)
        assertEquals("beach", neg.remainingSceneQuery)
    }

    // -------------------------------------------------------------------------
    // 9. SubjectVerificationJury openSetSoftmax & Avatar cache revision keys
    // -------------------------------------------------------------------------

    @Test
    fun openSetSoftmaxAndLockFreeAvatarRevisionKeysBehaveCorrectly() {
        val probs = SubjectVerificationJury.openSetSoftmax(
            scores = floatArrayOf(0.28f, 0.05f, 0.04f),
            temperature = 18f,
            oodCosineFloor = 0.08f
        )
        assertTrue("Strong mirror/regime cosine (0.28) must exceed 0.42 threshold after openSetSoftmax, got ${probs[0]}", probs[0] >= 0.42f)
        assertTrue("Probabilities must stay bounded in [0, 1]", probs.all { it in 0f..1f })

        val before = FaceEmbeddingEngine.avatarCacheKeySuffix("face_test_1.jpg")
        FaceEmbeddingEngine.bumpAvatarRevision("face_test_1.jpg")
        val after = FaceEmbeddingEngine.avatarCacheKeySuffix("face_test_1.jpg")
        assertNotEquals("Overwriting a crop must bump its lock-free memory cache key", before, after)

        FaceEmbeddingEngine.bumpAllAvatarRevisions()
        val afterClear = FaceEmbeddingEngine.avatarCacheKeySuffix("face_test_1.jpg")
        assertNotEquals("Clearing all crops must invalidate every cached avatar key", after, afterClear)
    }

    // -------------------------------------------------------------------------
    // 10. Non-crowd scenic distant-person head-zoom & strict bystander gate
    // -------------------------------------------------------------------------

    @Test
    fun scenicHeadZoomRescuesDistantCanyonSubjectsWhileSkippingCrowdsAndHairBlobs() {
        // Mirrors DSCF1052.JPG: 1 large foreground photographer (h=0.36) + 3 distant standing people (h=0.105, w=0.055)
        val fgPhotographer = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.20f, 0.56f, 0.36f, 0.92f),
            score = 0.94f
        )
        val distant1 = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.26f, 0.47f, 0.315f, 0.575f),
            score = 0.68f
        )
        val distant2 = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.32f, 0.46f, 0.375f, 0.568f),
            score = 0.72f
        )
        val distant3 = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.38f, 0.465f, 0.435f, 0.572f),
            score = 0.70f
        )
        val canyonPersons = listOf(fgPhotographer, distant1, distant2, distant3)

        // 1. Non-crowd scenic scene (4 <= 5 persons): all 3 distant people get tagged small-scenic head-zoom tiles!
        val scenicTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = canyonPersons,
            existingFaceBoxes = emptyList(),
            imageWidth = 1707,
            imageHeight = 2560,
            maxTiles = 6,
            allowSmallScenicPersons = true,
            allowCrowdedRescan = false
        )
        val smallRescueTiles = scenicTiles.filter { it.isSmallScenicRescue }
        assertEquals("All 3 distant standing canyon subjects must get small-scenic head tiles", 3, smallRescueTiles.size)

        // 2. Street crowd (6+ persons) during auto-scan: distant small people stay skipped!
        val crowdPersons = canyonPersons + listOf(
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.55f, 0.48f, 0.605f, 0.585f), 0.66f),
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.65f, 0.48f, 0.705f, 0.585f), 0.66f)
        )
        val crowdAutoTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = crowdPersons,
            existingFaceBoxes = emptyList(),
            imageWidth = 1707,
            imageHeight = 2560,
            maxTiles = 12,
            allowSmallScenicPersons = true,
            allowCrowdedRescan = false
        )
        assertTrue(
            "6+ person street crowd must NOT trigger relaxed small-scenic head tiles during auto-scan",
            crowdAutoTiles.none { it.isSmallScenicRescue }
        )

        // 3. Manual full-photo Rescan (allowCrowdedRescan = true) unlocks smaller standing persons even in >5 scenes
        val crowdManualRescanTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = crowdPersons,
            existingFaceBoxes = emptyList(),
            imageWidth = 1707,
            imageHeight = 2560,
            maxTiles = 10,
            allowSmallScenicPersons = true,
            allowCrowdedRescan = true
        )
        assertTrue(
            "Manual Rescan must still unlock small standing persons",
            crowdManualRescanTiles.count { it.isSmallScenicRescue } >= 3
        )

        // 4. Disembodied bar hair blob (square/wide h=0.096, w=0.11, score=0.523) MUST stay rejected
        val barHairBlob = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.18f, 0.34f, 0.29f, 0.436f),
            score = 0.523f
        )
        val barTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(barHairBlob, fgPhotographer),
            existingFaceBoxes = emptyList(),
            imageWidth = 1000,
            imageHeight = 1400,
            maxTiles = 6,
            allowSmallScenicPersons = true,
            allowCrowdedRescan = true
        )
        assertTrue("Disembodied hair blob must never trigger small-scenic rescue", barTiles.none { it.isSmallScenicRescue })
    }

    @Test
    fun smallScenicBystanderGateRequiresCameraEngagementOrKnownPerson() {
        // 1. Looking straight into camera in a 4-person scenic shot -> allowed as foreground subject
        assertTrue(
            SmartRecognitionManager.qualifiesSmallScenicRescuedFaceAsForeground(
                confirmedFace = true,
                isUnclearBlurryOnly = false,
                isSideProfileOnly = false,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.88f,
                rawFeatureNorm = 20.5f,
                absEulerY = 8f,
                cameraEyeContactScore = 0.72f,
                smilingProb = 0.75f,
                scenePersonCount = 4,
                isCrowdOrClutterOrPrint = false,
                isKnownOrCompanionPrior = false
            )
        )

        // 2. Random passerby walking by / averted gaze (not looking at camera, unknown) -> strictly blocked from foreground!
        assertFalse(
            SmartRecognitionManager.qualifiesSmallScenicRescuedFaceAsForeground(
                confirmedFace = true,
                isUnclearBlurryOnly = false,
                isSideProfileOnly = false,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.88f,
                rawFeatureNorm = 20.5f,
                absEulerY = 18f,
                cameraEyeContactScore = 0.20f,
                smilingProb = 0.05f,
                scenePersonCount = 4,
                isCrowdOrClutterOrPrint = false,
                isKnownOrCompanionPrior = false
            )
        )

        // 3. Turned head / side profile -> strictly blocked from foreground
        assertFalse(
            SmartRecognitionManager.qualifiesSmallScenicRescuedFaceAsForeground(
                confirmedFace = true,
                isUnclearBlurryOnly = false,
                isSideProfileOnly = false,
                scrfdConfidence = 0.84f,
                juryRealHumanProb = 0.88f,
                rawFeatureNorm = 20.5f,
                absEulerY = 34f,
                cameraEyeContactScore = 0.65f,
                smilingProb = 0.60f,
                scenePersonCount = 4,
                isCrowdOrClutterOrPrint = false,
                isKnownOrCompanionPrior = true
            )
        )

        // 4. Known companion facing camera (even with moderate gaze) -> allowed
        assertTrue(
            SmartRecognitionManager.qualifiesSmallScenicRescuedFaceAsForeground(
                confirmedFace = true,
                isUnclearBlurryOnly = false,
                isSideProfileOnly = false,
                scrfdConfidence = 0.82f,
                juryRealHumanProb = 0.85f,
                rawFeatureNorm = 19.5f,
                absEulerY = 14f,
                cameraEyeContactScore = 0.40f,
                smilingProb = 0.10f,
                scenePersonCount = 4,
                isCrowdOrClutterOrPrint = false,
                isKnownOrCompanionPrior = true
            )
        )

        // 5. Crowd scene (> 5 persons) -> strictly blocked from foreground promotion
        assertFalse(
            SmartRecognitionManager.qualifiesSmallScenicRescuedFaceAsForeground(
                confirmedFace = true,
                isUnclearBlurryOnly = false,
                isSideProfileOnly = false,
                scrfdConfidence = 0.90f,
                juryRealHumanProb = 0.92f,
                rawFeatureNorm = 22f,
                absEulerY = 5f,
                cameraEyeContactScore = 0.85f,
                smilingProb = 0.80f,
                scenePersonCount = 7,
                isCrowdOrClutterOrPrint = false,
                isKnownOrCompanionPrior = true
            )
        )
    }
}
