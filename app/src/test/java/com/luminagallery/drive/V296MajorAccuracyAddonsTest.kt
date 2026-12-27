package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.GraphLabelPropagator
import com.luminagallery.drive.data.repository.ai.OutingEventGraphEngine
import com.luminagallery.drive.data.repository.ai.PersonalRoleAdapter
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.sqrt

class V296MajorAccuracyAddonsTest {

    private fun unitVec512(seed: Int): FloatArray {
        val v = FloatArray(512) { i ->
            val x = ((i + 1) * (seed * 31 + 17) % 997) - 498
            x.toFloat()
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun mixUnit(a: FloatArray, b: FloatArray, alpha: Float): FloatArray {
        val out = FloatArray(a.size) { i -> alpha * a[i] + (1f - alpha) * b[i] }
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun unitOsnetTorso(seed: Int): FloatArray {
        val osnet = FloatArray(FaceClusteringEngine.OSNET_TORSO_DIM) { i ->
            (((i + 3) * (seed * 29 + 13) % 883) - 441).toFloat()
        }
        val hsv = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM) { 1f / sqrt(32f) }
        val normOs = FaceClusteringEngine.l2Normalize(osnet)
        val combined = FloatArray(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM)
        System.arraycopy(normOs, 0, combined, 0, normOs.size)
        System.arraycopy(hsv, 0, combined, normOs.size, hsv.size)
        return combined
    }

    private fun candidate(
        id: String,
        emb: FloatArray,
        sampleCount: Int = 5,
        isNamed: Boolean = false,
        isFavorite: Boolean = false,
        photoIds: Set<String> = emptySet(),
        ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        cannotLink: Set<String> = emptySet(),
        negatives: List<FloatArray> = emptyList(),
        excludedPhotos: Set<String> = emptySet()
    ): ClusterCandidate = ClusterCandidate(
        personId = id,
        centroid = emb,
        sampleCount = sampleCount,
        isNamed = isNamed,
        photoIds = photoIds,
        memoryId = if (isNamed) "mem_$id" else null,
        entityKind = PersonClusterEntity.KIND_HUMAN,
        ageBand = ageBand,
        minPhotoEpochMs = 1_700_000_000_000L,
        maxPhotoEpochMs = 1_700_000_100_000L,
        exemplarEmbeddings = listOf(emb),
        prototypes = listOf(FacePrototype(emb, ageBand, 1_700_000_000_000L, 1_700_000_100_000L, sampleCount)),
        negativePrototypes = negatives,
        cannotLinkPersonIds = cannotLink,
        excludedPhotoIds = excludedPhotos,
        isFavorite = isFavorite,
        embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
    )

    // -------------------------------------------------------------------------
    // 1. OutingEventGraphEngine tests
    // -------------------------------------------------------------------------

    @Test
    fun outingPartitionCollapsesRapidBurstsAndSplitsDistinctDays() {
        val t0 = 1_714_550_000_000L // May 1, 2024
        val photos = listOf(
            // Rapid 10-second burst -> 1 moment
            OutingEventGraphEngine.OutingPhotoMeta("p1", t0, "alb1", 48.2660, 7.7220),
            OutingEventGraphEngine.OutingPhotoMeta("p2", t0 + 5_000L, "alb1", 48.2660, 7.7220),
            OutingEventGraphEngine.OutingPhotoMeta("p3", t0 + 12_000L, "alb1", 48.2660, 7.7220),
            // 20 minutes later -> moment 2 in same outing
            OutingEventGraphEngine.OutingPhotoMeta("p4", t0 + 20 * 60_000L, "alb1", 48.2665, 7.7225),
            // 2 days later -> separate outing
            OutingEventGraphEngine.OutingPhotoMeta("p5", t0 + 48 * 3_600_000L, "alb1", 52.3702, 4.8952),
            // Undated download -> ignored
            OutingEventGraphEngine.OutingPhotoMeta("p_undated", 0L, "dl")
        )
        val sessions = OutingEventGraphEngine.partitionIntoOutings(photos)
        assertEquals(2, sessions.size)
        assertEquals(4, sessions[0].itemIds.size)
        assertEquals(2, sessions[0].totalDistinctMoments)
        assertEquals(sessions[0].momentIdByItem["p1"], sessions[0].momentIdByItem["p3"])
        assertTrue(sessions[0].momentIdByItem["p4"] != sessions[0].momentIdByItem["p1"])
        assertEquals(1, sessions[1].itemIds.size)
        assertFalse(sessions.any { "p_undated" in it.itemIds })
    }

    @Test
    fun outingGraphPromotesCompanionViaOutfitBridgeAndFlagsSingleMomentBystander() {
        val t0 = 1_714_550_000_000L
        val aliceEmb = unitVec512(1)
        val bobEmb = unitVec512(2)
        val strangerEmb = unitVec512(3)
        val noiseEmb = unitVec512(99)
        val aliceOutfit = unitOsnetTorso(10)
        val bobOutfit = unitOsnetTorso(20)

        // Moderate face (cos ~= 0.40, strictly below 0.47 strong face floor) + strong same-outing OSNet outfit -> rescued by outfit bridge!
        val aliceProfileFace = mixUnit(aliceEmb, noiseEmb, 0.305f)
        val aliceProfileOutfit = mixUnit(aliceOutfit.copyOfRange(0, 512), unitOsnetTorso(11).copyOfRange(0, 512), 0.88f).let { os ->
            FloatArray(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM).apply {
                System.arraycopy(os, 0, this, 0, 512)
                for (i in 512 until size) this[i] = aliceOutfit[i]
            }
        }

        val photos = listOf(
            OutingEventGraphEngine.OutingPhotoMeta("m1", t0),
            OutingEventGraphEngine.OutingPhotoMeta("m2", t0 + 15 * 60_000L),
            OutingEventGraphEngine.OutingPhotoMeta("m3", t0 + 40 * 60_000L),
            OutingEventGraphEngine.OutingPhotoMeta("m4", t0 + 70 * 60_000L)
        )
        val activeFaces = listOf(
            OutingEventGraphEngine.OutingActiveFace("f_a1", "m1", "alice", aliceEmb, aliceOutfit, photoEpochMs = t0, isNamedOrFavoriteOwner = true, ownerSampleCount = 12, photoActiveFaceCount = 2),
            OutingEventGraphEngine.OutingActiveFace("f_b1", "m1", "bob", bobEmb, bobOutfit, photoEpochMs = t0, isNamedOrFavoriteOwner = true, ownerSampleCount = 10, photoActiveFaceCount = 2),
            OutingEventGraphEngine.OutingActiveFace("f_a2", "m2", "alice", aliceEmb, aliceOutfit, photoEpochMs = t0 + 15 * 60_000L, isNamedOrFavoriteOwner = true, ownerSampleCount = 12, photoActiveFaceCount = 1),
            OutingEventGraphEngine.OutingActiveFace("f_b3", "m3", "bob", bobEmb, bobOutfit, photoEpochMs = t0 + 40 * 60_000L, isNamedOrFavoriteOwner = true, ownerSampleCount = 10, photoActiveFaceCount = 2),
            // Europa-Park phone-at-ear stranger: 1-moment singleton in multi-person frame m3!
            OutingEventGraphEngine.OutingActiveFace("f_stranger", "m3", "p_stranger", strangerEmb, null, photoEpochMs = t0 + 40 * 60_000L, isNamedOrFavoriteOwner = false, ownerSampleCount = 1, photoActiveFaceCount = 2, roleProb = 0.48f),
            OutingEventGraphEngine.OutingActiveFace("f_a4", "m4", "alice", aliceEmb, aliceOutfit, photoEpochMs = t0 + 70 * 60_000L, isNamedOrFavoriteOwner = true, ownerSampleCount = 12, photoActiveFaceCount = 1)
        )
        // Alice's candid side-profile in m3 stored in background_face_memory
        val bgSightings = listOf(
            OutingEventGraphEngine.OutingBgSighting(
                bgFaceId = "bg_alice_m3",
                itemId = "m3",
                embedding = aliceProfileFace,
                torsoDescriptor = aliceProfileOutfit,
                qualityScore = 0.55f,
                photoEpochMs = t0 + 40 * 60_000L,
                modelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        )
        val clusters = mapOf(
            "alice" to candidate("alice", aliceEmb, sampleCount = 12, isNamed = true, photoIds = setOf("m1", "m2", "m4")),
            "bob" to candidate("bob", bobEmb, sampleCount = 10, isNamed = true, photoIds = setOf("m1", "m3")),
            "p_stranger" to candidate("p_stranger", strangerEmb, sampleCount = 1, isNamed = false, photoIds = setOf("m3"))
        )

        val res = OutingEventGraphEngine.analyzeOutingGraph(
            photos = photos,
            activeFaces = activeFaces,
            backgroundSightings = bgSightings,
            clustersById = clusters
        )

        // 1. Alice's candid side-profile in m3 is promoted via same-outing outfit bridge!
        assertEquals(1, res.backgroundPromotions.size)
        assertEquals("alice", res.backgroundPromotions[0].targetPersonId)
        assertTrue(res.backgroundPromotions[0].usedOutfitBridge)

        // 2. Single-moment stranger in 4-moment outing is flagged for reversible bystander demotion
        assertTrue("f_stranger" in res.singleMomentBystanderFaceIds)
        assertFalse("f_a1" in res.singleMomentBystanderFaceIds)
        assertFalse("f_b3" in res.singleMomentBystanderFaceIds)

        // 3. Rich outing priors mark stranger as transient and Alice as recurring across 4 moments
        val strangerPrior = res.priorsByFaceOrBgId["f_stranger"]
        assertNotNull(strangerPrior)
        assertTrue(strangerPrior!!.isOutingTransientStranger)
        assertEquals(4, strangerPrior.totalOutingMoments)
        assertEquals(1, strangerPrior.distinctMomentsInOuting)
    }

    @Test
    fun outingGraphRejectsRapidBurstStrangerAsRecurringCompanion() {
        val t0 = 1_714_550_000_000L
        val passerby = unitVec512(42)
        // 3 shots taken within 10 seconds -> 1 burst moment -> MUST NOT spawn recurring companion!
        val photos = listOf(
            OutingEventGraphEngine.OutingPhotoMeta("b1", t0, "cam"),
            OutingEventGraphEngine.OutingPhotoMeta("b2", t0 + 4_000L, "cam"),
            OutingEventGraphEngine.OutingPhotoMeta("b3", t0 + 9_000L, "cam")
        )
        val bgs = listOf(
            OutingEventGraphEngine.OutingBgSighting("bg1", "b1", passerby, qualityScore = 0.70f, photoEpochMs = t0),
            OutingEventGraphEngine.OutingBgSighting("bg2", "b2", passerby, qualityScore = 0.70f, photoEpochMs = t0 + 4_000L),
            OutingEventGraphEngine.OutingBgSighting("bg3", "b3", passerby, qualityScore = 0.70f, photoEpochMs = t0 + 9_000L)
        )
        val res = OutingEventGraphEngine.analyzeOutingGraph(photos, emptyList(), bgs, emptyMap())
        assertTrue("Rapid burst spam must not promote stranger", res.recurringCompanionGroups.isEmpty())
    }

    // -------------------------------------------------------------------------
    // 2. PersonalRoleAdapter tests
    // -------------------------------------------------------------------------

    @Test
    fun personalRoleAdapterLearnsFeatureSpecificPreferencesAndPersistsCleanly() {
        fun makeFeats(isEdgeAverted: Boolean): FloatArray {
            val f = FloatArray(PersonalRoleAdapter.FEATURE_DIM)
            f[0] = 1f
            f[1] = if (isEdgeAverted) 0.12f else 0.45f
            f[2] = if (isEdgeAverted) 0.30f else 0.95f
            f[3] = if (isEdgeAverted) 0.15f else 0.85f
            f[9] = if (isEdgeAverted) 0.90f else 0.15f // high yaw vs frontal
            f[10] = if (isEdgeAverted) 0.92f else 0.10f // edge vs center
            f[12] = if (isEdgeAverted) 1f else 0f
            f[15] = if (isEdgeAverted) 0.10f else 0.85f // eye contact
            return f
        }

        // Below minimum (5 examples) -> inactive
        val tooFew = (1..5).map { i ->
            PersonalRoleAdapter.FeedbackExample("k$i", makeFeats(i % 2 == 0), if (i % 2 == 0) -1f else 1f, 1_700_000_000_000L)
        }
        assertNull(PersonalRoleAdapter.fit(tooFew))

        // 12 user corrections: edge/averted = Bystander (-1), central candid = Subject (+1)
        val examples = (1..12).map { i ->
            val edge = i % 2 == 0
            PersonalRoleAdapter.FeedbackExample("k$i", makeFeats(edge), if (edge) -1f else 1f, 1_700_000_000_000L)
        }
        val adapter = PersonalRoleAdapter.fit(examples)
        assertNotNull(adapter)
        val edgeResidual = adapter!!.predictResidualLogit(makeFeats(true))
        val centerResidual = adapter.predictResidualLogit(makeFeats(false))
        assertTrue("Expected negative residual on edge/averted face, got $edgeResidual", edgeResidual < -0.15f)
        assertTrue("Expected positive residual on central face, got $centerResidual", centerResidual > 0.15f)
        assertTrue(edgeResidual >= -PersonalRoleAdapter.MAX_RESIDUAL_LOGIT)
        assertTrue(centerResidual <= PersonalRoleAdapter.MAX_RESIDUAL_LOGIT)

        // Binary round-trip + Store persistence
        val tmpDir = Files.createTempDirectory("pra_test").toFile()
        try {
            val storeFile = File(tmpDir, "personal_role_adapter_v1.bin")
            val store1 = PersonalRoleAdapter.Store(storeFile)
            for (ex in examples) {
                store1.recordFeedback(ex.key, ex.features, isSubject = ex.label > 0f, timestampMs = ex.timestampMs)
            }
            val store2 = PersonalRoleAdapter.Store(storeFile)
            assertEquals(12, store2.exampleCount())
            assertEquals(edgeResidual, store2.predictResidualLogit(makeFeats(true)), 1e-4f)
            assertEquals(centerResidual, store2.predictResidualLogit(makeFeats(false)), 1e-4f)
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    // -------------------------------------------------------------------------
    // 3. GraphLabelPropagator tests
    // -------------------------------------------------------------------------

    @Test
    fun transitiveBridgePropagationAbsorbsCorroboratedFragmentAndRespectsFirewalls() {
        val baseA = unitVec512(10)
        val noise1 = unitVec512(11)
        val noise2 = unitVec512(12)
        val rivalEmb = unitVec512(77)

        val oldA = mixUnit(baseA, noise1, 0.78f)
        val oldB = mixUnit(baseA, noise2, 0.78f)
        val mergedVec = mixUnit(oldA, oldB, 0.50f)
        val bridgeFragVec = mixUnit(baseA, mixUnit(noise1, noise2, 0.5f), 0.72f)

        val merged = candidate("target", mergedVec, sampleCount = 10, isNamed = true, photoIds = setOf("p1", "p2"))
        val validBridge = candidate("frag_ok", bridgeFragVec, sampleCount = 2, isNamed = false, photoIds = setOf("p3"))
        val rival = candidate("rival", rivalEmb, sampleCount = 8, isNamed = true, photoIds = setOf("p9"))

        // 1. Clean corroborated bridge fragment is absorbed when no competing lookalike rival exists
        val cleanBridges = GraphLabelPropagator.findTransitiveBridgeMerges(
            mergedCluster = merged,
            oldCentroidA = oldA,
            oldCentroidB = oldB,
            allClusters = listOf(merged, validBridge, rival),
            rejectedPairs = emptySet()
        )
        assertEquals(1, cleanBridges.size)
        assertEquals("frag_ok", cleanBridges[0].sourcePersonId)

        // 2. Firewalls block same-photo, named, and rejected fragments individually
        val samePhotoConflict = candidate("frag_same_photo", bridgeFragVec, sampleCount = 1, isNamed = false, photoIds = setOf("p1"))
        val namedBlocked = candidate("named_other", bridgeFragVec, sampleCount = 2, isNamed = true, photoIds = setOf("p4"))
        val rejectedBlocked = candidate("frag_rej", bridgeFragVec, sampleCount = 1, isNamed = false, photoIds = setOf("p5"))
        val rejected = setOf(FaceClusteringEngine.canonicalPairKey("target", "frag_rej"))

        assertTrue(
            GraphLabelPropagator.findTransitiveBridgeMerges(merged, oldA, oldB, listOf(merged, samePhotoConflict, rival), rejected).isEmpty()
        )
        assertTrue(
            GraphLabelPropagator.findTransitiveBridgeMerges(merged, oldA, oldB, listOf(merged, namedBlocked, rival), rejected).isEmpty()
        )
        assertTrue(
            GraphLabelPropagator.findTransitiveBridgeMerges(merged, oldA, oldB, listOf(merged, rejectedBlocked, rival), rejected).isEmpty()
        )
    }

    @Test
    fun cannotLinkSiblingSuppressionAndInformationGainRankingWorkAsExpected() {
        val alice = unitVec512(1)
        val bob = unitVec512(2)
        val bobClone = mixUnit(bob, unitVec512(3), 0.85f)
        val carol = unitVec512(4)

        val cAlice = candidate("alice", alice, sampleCount = 10, isNamed = true)
        val cBob = candidate("bob", bob, sampleCount = 8, isNamed = true)
        val cBobFrag = candidate("bob_frag", bobClone, sampleCount = 2, isNamed = false)
        val cCarol = candidate("carol", carol, sampleCount = 2, isNamed = false)

        val baseRejected = setOf(FaceClusteringEngine.canonicalPairKey("alice", "bob"))
        val expanded = GraphLabelPropagator.expandRejectedPromptPairsWithLookalikeSiblings(
            clusters = listOf(cAlice, cBob, cBobFrag, cCarol),
            rejectedPairs = baseRejected
        )
        assertTrue(FaceClusteringEngine.canonicalPairKey("alice", "bob_frag") in expanded)
        assertFalse(FaceClusteringEngine.canonicalPairKey("alice", "carol") in expanded)

        val highImpactScore = GraphLabelPropagator.computeInformationGainReviewScore(
            similarity = 0.44f,
            decisionBoundary = 0.44f,
            targetPhotoCount = 15,
            sourcePhotoCount = 8,
            bridgeNeighborCount = 3,
            isNamedTarget = true,
            verifierSim = 0.50f
        )
        val tinyScore = GraphLabelPropagator.computeInformationGainReviewScore(
            similarity = 0.44f,
            decisionBoundary = 0.44f,
            targetPhotoCount = 2,
            sourcePhotoCount = 1,
            bridgeNeighborCount = 0,
            isNamedTarget = false,
            verifierSim = 0.20f
        )
        assertTrue("High-impact bridge split ($highImpactScore) must outrank tiny fragment ($tinyScore)", highImpactScore > tinyScore * 2f)
    }

    // -------------------------------------------------------------------------
    // 4. Dual-Backbone Rival Disambiguation & Qwen Outing Unlock tests
    // -------------------------------------------------------------------------

    @Test
    fun dualBackboneDisambiguatesCloseRivalTieAndRejectsAmbiguousSecondOpinion() {
        val twinA = unitVec512(50)
        val twinB = unitVec512(51)
        val query = mixUnit(mixUnit(twinA, twinB, 0.52f), unitVec512(52), 0.75f)
        val cA = candidate("twinA", twinA, sampleCount = 6, isNamed = true)
        val cB = candidate("twinB", twinB, sampleCount = 6, isNamed = true)
        val face = PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = query,
            qualityScore = 0.85f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 1_700_000_000_000L,
            forbiddenPersonIds = emptySet(),
            context = PhotoMatchContext()
        )

        // LVFace-S decisively prefers twinB (0.64 vs 0.22) -> resolves cleanly to twinB!
        val resolved = FaceSecondOpinion.disambiguateAmbiguousRivals(
            face = face,
            candidates = listOf(cA, cB),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            verify = { id -> if (id == "twinB") 0.64f else 0.22f }
        )
        assertNotNull(resolved)
        assertEquals("twinB", resolved!!.personId)

        // When LVFace-S is also ambiguous (0.52 vs 0.50) -> stays null (zero false merges!)
        val stillAmbiguous = FaceSecondOpinion.disambiguateAmbiguousRivals(
            face = face,
            candidates = listOf(cA, cB),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            verify = { id -> if (id == "twinB") 0.52f else 0.50f }
        )
        assertNull(stillAmbiguous)
    }

    @Test
    fun qwenUnlocksConfidentBOnlyWithOutingRecurrenceAndInjectsOutingPromptContext() {
        val f1 = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, bgFaceId = "bg1",
            left = 0.1f, top = 0.2f, right = 0.2f, bottom = 0.35f,
            gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B.name,
            beforePrimary = false, relW = 0.04f, aiDepth = 0.30f, aiSaliency = 0.15f,
            matchedPersonHeight = 0.25f, sharpness = 15f, absEulerY = 40f
        )
        val f2 = f1.copy(faceIndex = 1, somNumber = 2, bgFaceId = "bg2")
        val payload = QwenRoleReasonerCore.VlmPhotoReviewPayload(
            itemId = "photo1", totalFaces = 2, scenePersonCount = 5,
            hasNoFg = false, posterCue = false, faces = listOf(f1, f2)
        )
        val priors = mapOf(
            0 to QwenRoleReasonerCore.FaceGalleryPrior(
                outingDistinctMoments = 3, outingTotalMoments = 6, isOutingRecurringSubject = true
            ),
            1 to QwenRoleReasonerCore.FaceGalleryPrior(
                outingDistinctMoments = 1, outingTotalMoments = 6, isOutingTransientStranger = true
            )
        )

        val unlocked = QwenRoleReasonerCore.unlockConfidentBWithOutingPriors(payload, priors)
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name, unlocked.faces[0].gate)
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_B.name, unlocked.faces[1].gate)

        val prompt = QwenRoleReasonerCore.buildUserPromptWithContext(unlocked.faces, priors)
        assertTrue(prompt.contains("seen in 3 of 6 moments in this outing"))
        assertTrue(prompt.contains("0 other sightings across 6-moment outing"))
        assertTrue(QwenRoleReasonerCore.galleryPriorLogitShift(priors[0]) > 0.25f)
        assertTrue(QwenRoleReasonerCore.galleryPriorLogitShift(priors[1]) < -0.20f)
    }
}
