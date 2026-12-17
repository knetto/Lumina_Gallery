package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AdaFaceVerifier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetHeadLocalizer
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SubjectSaliencyScorer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class PillarUpgradesVerificationTest {

    private fun unitVec(dim: Int, seed: Int): FloatArray {
        val rng = java.util.Random(seed.toLong() * 1000003L + 17L)
        val out = FloatArray(dim) { rng.nextGaussian().toFloat() }
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun makePetVec(species: PetRecognitionEngine.PetSpecies, visualSeed: Int, coatSeed: Int): FloatArray {
        val dim = if (species == PetRecognitionEngine.PetSpecies.DOG) {
            PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
        } else {
            PetRecognitionEngine.PET_HYBRID_EMBEDDING_DIM
        }
        val out = FloatArray(dim)
        val coat = unitVec(PetRecognitionEngine.PET_COAT_SLOTS, coatSeed)
        val spat = unitVec(PetRecognitionEngine.PET_SPATIAL_SLOTS, coatSeed + 3)
        val visDim = dim - PetRecognitionEngine.PET_EMBEDDING_DIM
        val vis = unitVec(visDim, visualSeed)
        for (i in coat.indices) out[PetRecognitionEngine.PET_BREED_SLOTS + i] = coat[i] * 0.30f
        for (i in spat.indices) out[PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS + i] = spat[i] * 0.30f
        for (i in vis.indices) out[PetRecognitionEngine.PET_EMBEDDING_DIM + i] = vis[i] * 0.90f
        return FaceClusteringEngine.l2Normalize(out)
    }

    @Test
    fun petHeadLocalizerResourceAndBinaryHeadCodecWorkAndIsolateTorso() {
        assertTrue("pet_head_probe_v1.bin must load cleanly from resources", PetHeadLocalizer.isAvailable)
        val head = unitVec(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 42)
        val blob = PetRecognitionEngine.encodePetHeadEmbedding(head)
        assertEquals(4 + 384, blob.size)
        val decoded = PetRecognitionEngine.decodePetHeadEmbedding(blob)
        assertNotNull(decoded)
        assertTrue(FaceClusteringEngine.cosineSimilarity(head, decoded!!) >= 0.998f)
        // Human torso decoder MUST reject PHD1 pet blobs!
        assertNull(FaceClusteringEngine.decodeTorsoDescriptor(blob))
        assertTrue(PetRecognitionEngine.isPetHeadBlob(blob))
    }

    @Test
    fun petHeadLocalizerHandlesInvalidInputsSafely() {
        assertNull(
            PetHeadLocalizer.localizeFromTokens(
                allTokens = FloatArray(257 * 384),
                numTokens = 257,
                dim = 384,
                patchAlphaWeights = FloatArray(256), // zero foreground alpha
                contentLeftNorm = 0f,
                contentTopNorm = 0f,
                contentRightNorm = 1f,
                contentBottomNorm = 1f
            )
        )
    }

    @Test
    fun petDualViewHeadBridgesSameCoatPortraitToBodyWhileBlockingMismatchedCoat() {
        val dogHead = unitVec(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 99)
        val bodyA = makePetVec(PetRecognitionEngine.PetSpecies.CAT, visualSeed = 10, coatSeed = 5)
        // Close-up head crop shares coat (coatSeed = 5) + near-identical localized head vector, lower body sim (~0.66)
        val queryBodySame = FaceClusteringEngine.l2Normalize(
            FloatArray(bodyA.size) { i ->
                if (i < PetRecognitionEngine.PET_EMBEDDING_DIM) bodyA[i]
                else bodyA[i] * 0.65f + unitVec(bodyA.size, 77)[i] * 0.75f
            }
        )
        val bodyDiffCoat = makePetVec(PetRecognitionEngine.PetSpecies.CAT, visualSeed = 10, coatSeed = 88)

        val candSame = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_same",
            centroid = bodyA,
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            petHeadCentroid = dogHead
        )
        val candDiffCoat = candSame.copy(personId = "cat_diff", centroid = bodyDiffCoat)
        val evalSame = PetRecognitionEngine.evaluatePetAgainstCandidate(
            embedding = queryBodySame,
            context = FaceClusteringEngine.PhotoMatchContext(petHeadEmbedding = dogHead),
            candidate = candSame
        )
        val evalDiff = PetRecognitionEngine.evaluatePetAgainstCandidate(
            embedding = queryBodySame,
            context = FaceClusteringEngine.PhotoMatchContext(petHeadEmbedding = dogHead),
            candidate = candDiffCoat
        )
        assertTrue("Dual-View head bridge should match same-coat cat (${evalSame.effectiveSim})", evalSame.eligible)
        assertFalse("Coat mismatch must still block false pet merge", evalDiff.eligible)
    }

    @Test
    fun deepTorsoCodecSupportsDeepToDeepAndLegacyHsvFallback() {
        val hsvA = FaceClusteringEngine.l2Normalize(FloatArray(32) { if (it < 10) 1f else 0.1f })
        val hsvB = FaceClusteringEngine.l2Normalize(FloatArray(32) { if (it in 20..30) 1f else 0.1f })
        val dinoA = unitVec(384, 101)
        val combinedA = FaceClusteringEngine.combineDeepAndHsvTorso(dinoA, hsvA)
        val blobA = FaceClusteringEngine.encodeTorsoDescriptor(combinedA)
        assertEquals(4 + 416, blobA.size)

        val decodedA = FaceClusteringEngine.decodeTorsoDescriptor(blobA)
        assertNotNull(decodedA)
        assertEquals(416, decodedA!!.size)
        // Deep-to-deep similarity uses DINOv2 slice (~1.0)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decodedA, decodedA) >= 0.995f)
        // Deep-to-legacy 32-byte HSV seamlessly falls back to HSV slice!
        val legacyBlobSame = FaceClusteringEngine.encodeTorsoDescriptor(hsvA)
        val legacyDecodedSame = FaceClusteringEngine.decodeTorsoDescriptor(legacyBlobSame)
        val legacyDecodedDiff = FaceClusteringEngine.decodeTorsoDescriptor(FaceClusteringEngine.encodeTorsoDescriptor(hsvB))
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decodedA, legacyDecodedSame) >= 0.99f)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(decodedA, legacyDecodedDiff) < 0.50f)
    }

    @Test
    fun alphaQeRefinementAndMultiYearPrototypesRespectSafetyAndChronology() {
        val y2019 = 1_546_300_800_000L
        val y2026 = y2019 + 7L * 365L * 24L * 3_600_000L
        val base = unitVec(512, 11)
        val glasses = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> base[i] * 0.58f + unitVec(512, 22)[i] * 0.81f })
        val seeds = List(8) { idx ->
            FaceClusteringEngine.FacePrototypeSeed(
                embedding = if (idx < 3) base else glasses,
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                photoEpochMs = if (idx < 4) y2019 + idx * 86_400_000L else y2026 + idx * 86_400_000L,
                qualityScore = 0.8f
            )
        }
        val protos = FaceClusteringEngine.buildPrototypeBankFromFaces(seeds, maxPrototypes = 6, isPet = false)
        assertTrue("Multi-year span must keep earliest and latest eras", protos.any { it.minEpochMs <= y2019 + 4 * 86_400_000L } && protos.any { it.maxEpochMs >= y2026 })

        val anchorVec = unitVec(512, 50)
        val rivalVec = unitVec(512, 99)
        val smallQuery = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> anchorVec[i] * 0.52f + unitVec(512, 51)[i] * 0.85f })
        val anchorCand = FaceClusteringEngine.ClusterCandidate(
            personId = "anchor_a",
            centroid = anchorVec,
            sampleCount = 4,
            isNamed = true,
            photoIds = setOf("p1", "p2", "p3", "p4"),
            exemplarEmbeddings = List(4) { anchorVec }
        )
        val rivalCand = FaceClusteringEngine.ClusterCandidate(
            personId = "anchor_b",
            centroid = rivalVec,
            sampleCount = 4,
            photoIds = setOf("p5", "p6")
        )
        val allowed = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
            anchors = listOf(anchorCand, rivalCand),
            smallFaces = listOf(
                FaceClusteringEngine.RetroactiveFaceCandidate(
                    faceId = "f_small",
                    itemId = "p99",
                    sourcePersonId = "singleton_1",
                    embedding = smallQuery,
                    qualityScore = 0.45f
                )
            )
        )
        assertEquals(1, allowed.size)
        assertEquals("anchor_a", allowed[0].targetPersonId)

        // Same-photo Cannot-Link must block reassignment even at high cosine!
        val blockedSamePhoto = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
            anchors = listOf(anchorCand, rivalCand),
            smallFaces = listOf(
                FaceClusteringEngine.RetroactiveFaceCandidate(
                    faceId = "f_same_photo",
                    itemId = "p2",
                    sourcePersonId = "singleton_2",
                    embedding = smallQuery,
                    qualityScore = 0.45f
                )
            )
        )
        assertTrue(blockedSamePhoto.isEmpty())
    }

    @Test
    fun adaFaceCacheCodecAndConsensusScoreBehaveAccurately() {
        val v = unitVec(512, 123)
        val enc = AdaFaceVerifier.encodeDiskCacheVector(v)
        assertEquals(516, enc.size)
        val dec = AdaFaceVerifier.decodeDiskCacheVector(enc)
        assertNotNull(dec)
        assertTrue(FaceClusteringEngine.cosineSimilarity(v, dec!!) >= 0.9999f)
        val consensus = FaceSecondOpinion.dualModelConsensusScore(glintSim = 0.42f, adaFaceSim = 0.56f)
        assertEquals(0.55f * 0.42f + 0.45f * 0.56f, consensus, 1e-4f)
    }

    @Test
    fun depthGatedSaliencyBlocksForegroundBleedWhilePreservingSubjects() {
        val mw = 32
        val mh = 32
        val salMask = FloatArray(mw * mh)
        val depthMap = FloatArray(mw * mh) { 0.12f }
        // Background person face in [0.60..0.80, 0.25..0.45], foreground lorikeet overlapping bottom of face [0.50..0.90, 0.39..0.95]
        for (y in 0 until mh) {
            for (x in 0 until mw) {
                val ny = (y + 0.5f) / mh
                if (ny >= 0.39f) {
                    salMask[y * mw + x] = 0.98f
                    depthMap[y * mw + x] = 0.92f
                }
            }
        }
        val bgFaceBox = PersonMemoryEngine.FaceBox(0.60f, 0.25f, 0.80f, 0.45f)
        val oldSal = SubjectSaliencyScorer.scoreFaceSubjectSaliency(salMask, mw, mh, bgFaceBox)
        val newSal = SubjectSaliencyScorer.scoreFaceSubjectSaliencyWithDepth(salMask, mw, mh, bgFaceBox, null, depthMap, mw, mh)
        assertTrue("Before depth-gating bleed inflated saliency ($oldSal)", oldSal >= 0.50f)
        assertTrue("Depth-gating must crush foreground occluder bleed ($newSal)", newSal <= 0.15f)

        // Foreground subject sitting AT same close plane depth=0.88 must stay high saliency!
        for (y in 0 until mh) {
            for (x in 0 until mw) {
                depthMap[y * mw + x] = 0.88f
                salMask[y * mw + x] = 0.95f
            }
        }
        val fgSal = SubjectSaliencyScorer.scoreFaceSubjectSaliencyWithDepth(salMask, mw, mh, bgFaceBox, null, depthMap, mw, mh)
        assertTrue("Real foreground subject must retain high saliency ($fgSal)", fgSal >= 0.85f)
    }

    @Test
    fun qwenBlindSpotsAndTwoPassSocialRecurrenceRouteAndFilterCorrectly() {
        // 1-face dominant pet photo (Lorikeet): must enqueue and veto!
        val lorikeetFace = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0,
            somNumber = 1,
            left = 0.70f,
            top = 0.35f,
            right = 0.77f,
            bottom = 0.41f,
            gate = QwenRoleReasonerCore.classifyFaceGate(
                beforePrimary = true,
                isPosedGroup = false,
                isDistantBystander = false,
                relW = 0.07f,
                aiSaliency = 0.46f,
                aiDepth = 0.11f,
                sharpness = 18f,
                matchedPersonHeight = 0f,
                hasNoFg = false,
                posterCue = false,
                sceneForegroundDepth = 0.92f,
                hasDominantPetOrNonFace = true
            ).name,
            beforePrimary = true,
            relW = 0.07f,
            aiDepth = 0.11f,
            aiSaliency = 0.46f,
            matchedPersonHeight = 0f,
            sharpness = 18f,
            absEulerY = 12f,
            sceneForegroundDepth = 0.92f
        )
        assertTrue(
            QwenRoleReasonerCore.shouldEnqueuePhotoForReview(
                faces = listOf(lorikeetFace),
                posterCue = false,
                hasNoFg = false,
                scenePersonCount = 0,
                hasDominantPetOrNonFace = true
            )
        )
        val loriDecision = QwenRoleReasonerCore.residualRoleDecision(
            face = lorikeetFace,
            allFaces = listOf(lorikeetFace),
            scenePersonCount = 0,
            probability = 0.152f
        )
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER, loriDecision)

        // Two-pass social recurrence: demote 1-shot stranger in 4-face photo, keep recurring friend & named!
        val vFriend = unitVec(512, 201)
        val vStranger = unitVec(512, 202)
        val demoteList = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "p_stranger",
                    faceId = "f_stranger",
                    itemId = "crowd_1",
                    embedding = vStranger,
                    bboxLeft = 0.05f,
                    bboxTop = 0.30f,
                    bboxRight = 0.10f,
                    bboxBottom = 0.38f,
                    qualityScore = 0.42f,
                    photoActiveFaceCount = 4
                ),
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "p_friend",
                    faceId = "f_friend",
                    itemId = "crowd_2",
                    embedding = vFriend,
                    bboxLeft = 0.40f,
                    bboxTop = 0.30f,
                    bboxRight = 0.45f,
                    bboxBottom = 0.38f,
                    qualityScore = 0.42f,
                    photoActiveFaceCount = 4
                ),
                FaceClusteringEngine.SingleShotBystanderCandidate(
                    personId = "p_named",
                    faceId = "f_named",
                    itemId = "crowd_3",
                    embedding = unitVec(512, 203),
                    bboxLeft = 0.60f,
                    bboxTop = 0.30f,
                    bboxRight = 0.65f,
                    bboxBottom = 0.38f,
                    qualityScore = 0.42f,
                    isNamedOrFavorited = true,
                    photoActiveFaceCount = 4
                )
            ),
            referenceEmbeddings = listOf(vStranger, vFriend, vFriend),
            totalIndexedPhotos = 50
        )
        assertEquals(listOf("p_stranger"), demoteList.map { it.personId })
    }

    @Test
    fun adaFaceGlobalConsolidationAndDeepBodyMergeSuggestionsWorkSafely() {
        val base = unitVec(512, 301)
        val orth = unitVec(512, 302)
        val nearSplit = FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * 0.435f + orth[it] * 0.900f })
        val deepBody = FaceClusteringEngine.combineDeepAndHsvTorso(unitVec(384, 77), unitVec(32, 88))
        val deepDiff = FaceClusteringEngine.combineDeepAndHsvTorso(unitVec(384, 99), unitVec(32, 88))
        val t0 = 1_700_000_000_000L

        val anchor = FaceClusteringEngine.ClusterCandidate(
            personId = "p_anchor",
            centroid = base,
            sampleCount = 4,
            isNamed = true,
            photoIds = setOf("ph1", "ph2"),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(t0, "a1", null, deepBody))
        )
        val sunglassesSplit = FaceClusteringEngine.ClusterCandidate(
            personId = "p_split",
            centroid = nearSplit,
            sampleCount = 1,
            isNamed = false,
            photoIds = setOf("ph3"),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(t0 + 600_000L, "a1", null, deepBody))
        )
        val orth2 = unitVec(512, 304)
        val youthBlocked = sunglassesSplit.copy(
            personId = "p_youth",
            centroid = FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * 0.430f + orth2[it] * 0.903f }),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            photoIds = setOf("ph4")
        )
        val orth3 = unitVec(512, 305)
        val cannotLinkBlocked = sunglassesSplit.copy(
            personId = "p_cl",
            centroid = FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * 0.430f + orth3[it] * 0.903f }),
            cannotLinkPersonIds = setOf("p_anchor"),
            photoIds = setOf("ph5")
        )
        val rivalTwin = sunglassesSplit.copy(
            personId = "p_twin",
            centroid = FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * 0.432f + orth2[it] * 0.902f }),
            photoIds = setOf("ph_twin")
        )
        val cands = FaceClusteringEngine.findAdaFaceConsolidationCandidates(
            clusters = listOf(anchor, sunglassesSplit)
        )
        assertEquals(listOf("p_anchor" to "p_split"), cands.map { it.targetPersonId to it.sourcePersonId })
        assertTrue(cands.first().hasSameOutingDeepBody)
        assertTrue(
            FaceClusteringEngine.findAdaFaceConsolidationCandidates(
                clusters = listOf(anchor, youthBlocked)
            ).isEmpty()
        )
        assertTrue(
            FaceClusteringEngine.findAdaFaceConsolidationCandidates(
                clusters = listOf(anchor, cannotLinkBlocked)
            ).isEmpty()
        )
        assertTrue(
            "Rival near-tie must block ambiguous AdaFace merge",
            FaceClusteringEngine.findAdaFaceConsolidationCandidates(
                clusters = listOf(anchor, sunglassesSplit, rivalTwin)
            ).isEmpty()
        )
        assertTrue(FaceClusteringEngine.shouldAutoMergeWithAdaFaceConsensus(0.435f, 0.54f, hasSameOutingDeepBody = false))
        assertFalse(FaceClusteringEngine.shouldAutoMergeWithAdaFaceConsensus(0.435f, 0.30f, hasSameOutingDeepBody = false))
        assertTrue(FaceClusteringEngine.shouldAutoMergeWithAdaFaceConsensus(0.435f, 0.485f, hasSameOutingDeepBody = true))

        // Same-outing DVT1 bridge surfaces borderline face split (~0.34) for interactive Merge Suggestion
        val extremeOrth = unitVec(512, 303)
        val extremeOrth2 = unitVec(512, 306)
        val sunglassesHard = FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * 0.34f + extremeOrth[it] * 0.94f })
        val diffOutfitVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * 0.34f + extremeOrth2[it] * 0.94f })
        val hardSplit = sunglassesSplit.copy(personId = "p_hard", centroid = sunglassesHard, photoIds = setOf("ph6"))
        val diffOutfit = sunglassesSplit.copy(
            personId = "p_diff_outfit",
            centroid = diffOutfitVec,
            photoIds = setOf("ph7"),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(t0 + 600_000L, "a1", null, deepDiff))
        )
        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = listOf(anchor, hardSplit, diffOutfit),
            rejectedPairs = emptySet(),
            maxSuggestions = 4
        )
        assertTrue(suggestions.any {
            setOf(it.targetPersonId, it.sourcePersonId) == setOf("p_anchor", "p_hard")
        })
        assertFalse(suggestions.any {
            setOf(it.targetPersonId, it.sourcePersonId) == setOf("p_anchor", "p_diff_outfit")
        })
    }

    @Test
    fun petDualHeadConsolidationAndSameBreedTieBreakWorkAccurately() {
        // Adjustment gates: >= 0.86 bonus with coat match; < 0.52 & body < 0.90 penalty
        val bonus = PetRecognitionEngine.dualHeadConsolidationAdjustment(bodySim = 0.78f, headSim = 0.91f, coatCompatible = true)
        assertTrue("Strong dual head should boost ($bonus)", bonus in 0.02f..0.065f)
        val zeroBelow86 = PetRecognitionEngine.dualHeadConsolidationAdjustment(bodySim = 0.78f, headSim = 0.82f, coatCompatible = true)
        assertEquals(0f, zeroBelow86, 1e-5f)
        val veto = PetRecognitionEngine.dualHeadConsolidationAdjustment(bodySim = 0.82f, headSim = 0.45f, coatCompatible = true)
        assertEquals(-0.08f, veto, 1e-5f)

        // Competing same-breed tie-breaker picks true head match when body sims are within < 0.055
        val coat = 10
        val qVis = unitVec(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 401)
        val qBody = makePetVec(PetRecognitionEngine.PetSpecies.DOG, 401, coat)
        val bodyBestOnly = FaceClusteringEngine.l2Normalize(FloatArray(qVis.size) { i ->
            val v = unitVec(qVis.size, 402)
            qVis[i] * 0.95f + v[i] * 0.312f
        })
        val bodyRunnerUp = FaceClusteringEngine.l2Normalize(FloatArray(qVis.size) { i ->
            val v = unitVec(qVis.size, 403)
            qVis[i] * 0.93f + v[i] * 0.367f
        })
        fun dogWithVis(vis: FloatArray): FloatArray {
            val out = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM)
            val c = unitVec(PetRecognitionEngine.PET_COAT_SLOTS, coat)
            val sp = unitVec(PetRecognitionEngine.PET_SPATIAL_SLOTS, coat + 3)
            for (i in c.indices) out[PetRecognitionEngine.PET_BREED_SLOTS + i] = c[i] * 0.30f
            for (i in sp.indices) out[PetRecognitionEngine.PET_BREED_SLOTS + PetRecognitionEngine.PET_COAT_SLOTS + i] = sp[i] * 0.30f
            for (i in vis.indices) out[PetRecognitionEngine.PET_EMBEDDING_DIM + i] = vis[i] * 0.90f
            return FaceClusteringEngine.l2Normalize(out)
        }

        val queryHead = unitVec(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 555)
        val wrongHead = unitVec(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS, 556)
        val rightHead = FaceClusteringEngine.l2Normalize(FloatArray(queryHead.size) { i ->
            queryHead[i] * 0.92f + unitVec(queryHead.size, 557)[i] * 0.39f
        })

        val lookalike = FaceClusteringEngine.ClusterCandidate(
            personId = "dog_lookalike",
            centroid = dogWithVis(bodyBestOnly),
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            petHeadCentroid = wrongHead
        )
        val trueDog = FaceClusteringEngine.ClusterCandidate(
            personId = "dog_true",
            centroid = dogWithVis(bodyRunnerUp),
            sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            petHeadCentroid = rightHead
        )
        val matched = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.DOG,
            embedding = qBody,
            candidates = listOf(lookalike, trueDog),
            context = FaceClusteringEngine.PhotoMatchContext(petHeadEmbedding = queryHead)
        )
        assertNotNull(matched)
        assertEquals("dog_true", matched!!.personId)
    }

    @Test
    fun galleryPriorsAndCorrectionCalibrationShiftBorderlineResidualArbiter() {
        assertEquals(0f, QwenRoleReasonerCore.galleryPriorLogitShift(null), 1e-5f)
        assertEquals(0.45f, QwenRoleReasonerCore.galleryPriorLogitShift(
            QwenRoleReasonerCore.FaceGalleryPrior(isNamedOrFavorite = true, knownPhotoCount = 8)
        ), 1e-5f)
        assertEquals(-0.35f, QwenRoleReasonerCore.galleryPriorLogitShift(
            QwenRoleReasonerCore.FaceGalleryPrior(burstAppearances = 1, burstTotalFrames = 4)
        ), 1e-5f)
        assertEquals(0.35f, QwenRoleReasonerCore.correctionLogitShift(
            QwenRoleReasonerCore.CorrectionStats(rejectedVetoes = 10)
        ), 1e-5f)
        assertEquals(-0.35f, QwenRoleReasonerCore.correctionLogitShift(
            QwenRoleReasonerCore.CorrectionStats(rejectedRescues = 10)
        ), 1e-5f)

        val primary = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 0, somNumber = 1, left = 0.42f, top = 0.25f, right = 0.56f, bottom = 0.44f,
            gate = QwenRoleReasonerCore.VlmFaceGate.CONFIDENT_S.name, beforePrimary = true,
            relW = 0.14f, aiDepth = 0.72f, aiSaliency = 0.85f, matchedPersonHeight = 0.62f,
            sharpness = 20f, absEulerY = 5f
        )
        val borderlineUnkept = QwenRoleReasonerCore.VlmFaceEvidence(
            faceIndex = 1, somNumber = 2, left = 0.36f, top = 0.28f, right = 0.47f, bottom = 0.43f,
            gate = QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN.name, beforePrimary = false,
            relW = 0.11f, aiDepth = 0.62f, aiSaliency = 0.55f, matchedPersonHeight = 0.48f,
            sharpness = 16f, absEulerY = 12f
        )
        val baselineNull = QwenRoleReasonerCore.residualRoleDecision(
            face = borderlineUnkept,
            allFaces = listOf(primary, borderlineUnkept),
            scenePersonCount = 2,
            probability = 0.45f
        )
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.KEEP, baselineNull)
        val namedShift = QwenRoleReasonerCore.residualRoleDecision(
            face = borderlineUnkept,
            allFaces = listOf(primary, borderlineUnkept),
            scenePersonCount = 2,
            probability = 0.45f,
            galleryPrior = QwenRoleReasonerCore.FaceGalleryPrior(isNamedOrFavorite = true, knownPhotoCount = 12)
        )
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.RESCUE_TO_PRIMARY, namedShift)

        val transientBurst = borderlineUnkept.copy(beforePrimary = true)
        assertEquals(
            QwenRoleReasonerCore.VlmRoleDecision.KEEP,
            QwenRoleReasonerCore.residualRoleDecision(
                face = transientBurst,
                allFaces = listOf(primary, transientBurst),
                scenePersonCount = 2,
                probability = 0.22f
            )
        )
        val burstVeto = QwenRoleReasonerCore.residualRoleDecision(
            face = transientBurst,
            allFaces = listOf(primary, transientBurst),
            scenePersonCount = 2,
            probability = 0.22f,
            galleryPrior = QwenRoleReasonerCore.FaceGalleryPrior(burstAppearances = 1, burstTotalFrames = 4)
        )
        assertEquals(QwenRoleReasonerCore.VlmRoleDecision.VETO_TO_BYSTANDER, burstVeto)

        val focusedCtx = QwenRoleReasonerCore.focusedPromptWithContext(
            faces = listOf(borderlineUnkept),
            galleryPriors = mapOf(1 to QwenRoleReasonerCore.FaceGalleryPrior(isNamedOrFavorite = true, knownPhotoCount = 6))
        )
        assertTrue(focusedCtx.contains("known saved person (6 photos)"))
    }

    @Test
    fun viewerFaceOverlayDoesNotAutoRescanCurrentRevisionPhotos() {
        val currentRev = 23
        assertTrue(com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.isViewerFaceScanNeeded(null, currentRev))
        assertTrue(com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.isViewerFaceScanNeeded(0, currentRev))
        assertTrue(com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.isViewerFaceScanNeeded(22, currentRev))
        assertFalse(com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.isViewerFaceScanNeeded(23, currentRev))
        assertFalse(com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.isViewerFaceScanNeeded(27, currentRev))
    }
}
