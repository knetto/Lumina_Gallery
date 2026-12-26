package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.DepthSubjectEngine
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Unit & regression tests for all 8 holdout-proven Next-Gen AI leaps:
 *  1. Pass-1 Set-Context Bystander Veto (with posed-group & youth protection).
 *  2. LVFace-S Merge-Prompt Priority & Graph-Impact Active-Learning ranking.
 *  3. Personalized Lookalike Negative-Subspace Margin Separation (zero-allocation exact algebra).
 *  4. Constrained Reciprocal Jaccard Transitive Multi-Era Bridge (with cannot-link & rival guards).
 *  5. Same-Outing Masked-Face "DVT1" Outfit Linking & Multi-Event Social-Circle 2-Photo Promotion.
 *  6. Cross-Frame Burst Face Detection ROI Transfer.
 *  7. DepthAnything V2 QNN HTP static-grid vs CPU aspect-preserving grid selection.
 *  8. Heterogeneous NPU/GPU || CPU early SigLIP 2 overlap gating.
 */
class NextGenLeapsTest {

    private fun unitVec512(vararg components: Pair<Int, Float>): FloatArray {
        val v = FloatArray(512)
        for ((idx, value) in components) v[idx] = value
        var sumSq = 0.0
        for (x in v) sumSq += x.toDouble() * x.toDouble()
        val norm = sqrt(sumSq).toFloat().coerceAtLeast(1e-6f)
        for (i in v.indices) v[i] /= norm
        return v
    }

    private fun deepDvt1Descriptor(vararg bodyComponents: Pair<Int, Float>): FloatArray {
        val dim = FaceClusteringEngine.DEEP_TORSO_DINO_DIM
        val body = FloatArray(dim)
        for ((idx, value) in bodyComponents) body[idx % dim] = value
        val hsv = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM) { if (it == 0) 1f else 0f }
        return FaceClusteringEngine.combineDeepAndHsvTorso(body, hsv)
    }

    // =========================================================================
    // Leap 1: Pass-1 Set-Context Bystander Veto
    // =========================================================================

    @Test
    fun setContextBystanderVeto_vetoesIncidentalBystander_protectsPosedGroupAndChildrenAndPortraits() {
        val mainSubject = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = FaceBox(0.35f, 0.20f, 0.60f, 0.52f),
            sharpnessScore = 30f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.78f,
            absEulerY = 6f,
            aiSubjectSaliency = 0.92f,
            aiDepthScore = 0.88f,
            yoloPersonScore = 0.94f
        )
        val distantBystander = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = FaceBox(0.05f, 0.48f, 0.082f, 0.53f),
            sharpnessScore = 16f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.14f,
            absEulerY = 18f,
            aiSubjectSaliency = 0.08f,
            aiDepthScore = 0.25f,
            yoloPersonScore = 0.45f,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val allFaces = listOf(mainSubject, distantBystander)
        val primaryNonPosed = FaceClusteringEngine.FaceSalienceDecision(
            tier = FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            isPosedGroupMember = false,
            isDistantBystander = false,
            sceneType = FaceClusteringEngine.PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS
        )
        val primaryPosed = primaryNonPosed.copy(
            isPosedGroupMember = true,
            sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP
        )

        // Obvious portrait skips lazy SigLIP roleMargin completely and is never vetoed
        val portraitBase = FaceClusteringEngine.computeSetContextBystanderBaseLogit(
            mainSubject, allFaces, incidentalMargin = -0.02f, crowdMargin = -0.02f
        )
        assertTrue("Clear foreground portrait should bypass lazy roleMargin gate (got $portraitBase)",
            portraitBase > FaceClusteringEngine.SET_CONTEXT_BYSTANDER_LAZY_ROLE_MARGIN_GATE)
        assertFalse(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                mainSubject, allFaces, primaryNonPosed, roleMargin = 0.02f, incidentalMargin = -0.02f, crowdMargin = -0.02f
            )
        )

        // Small low-saliency scenic passerby hits lazy gate and is vetoed cleanly
        val bystanderBase = FaceClusteringEngine.computeSetContextBystanderBaseLogit(
            distantBystander, allFaces, incidentalMargin = 0.04f, crowdMargin = 0.02f
        )
        assertTrue("Distant scenic bystander should enter lazy roleMargin gate (got $bystanderBase)",
            bystanderBase <= FaceClusteringEngine.SET_CONTEXT_BYSTANDER_LAZY_ROLE_MARGIN_GATE)
        assertTrue(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                distantBystander, allFaces, primaryNonPosed, roleMargin = -0.025f, incidentalMargin = 0.04f, crowdMargin = 0.02f
            )
        )

        // Verified posed group member on a real posed group (crowdMargin < 0.015) is ALWAYS protected
        assertFalse(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                distantBystander, allFaces, primaryPosed, roleMargin = -0.025f, incidentalMargin = 0.04f, crowdMargin = -0.02f
            )
        )

        // Falsely-posed anonymous street/event crowd (crowdMargin >= 0.015) CAN be vetoed cleanly
        assertTrue(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                distantBystander, allFaces, primaryPosed, roleMargin = -0.025f, incidentalMargin = 0.04f, crowdMargin = 0.03f
            )
        )

        // Children are ALWAYS protected
        val childBystander = distantBystander.copy(ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD)
        assertFalse(
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                childBystander, listOf(mainSubject, childBystander), primaryNonPosed,
                roleMargin = -0.025f, incidentalMargin = 0.04f, crowdMargin = 0.02f
            )
        )
    }

    // =========================================================================
    // Leap 2: Graph-Impact Active-Learning & LVFace-S Merge Prompt Ordering
    // =========================================================================

    @Test
    fun mergePromptReviewPriority_ranksHighImpactSplitsAndVerifierConfirmationsHigher() {
        val bigSplit = FaceClusteringEngine.computeMergePromptReviewPriority(
            similarity = 0.43f,
            targetPhotoCount = 24,
            sourcePhotoCount = 18,
            verifierSim = null
        )
        val tinySingleton = FaceClusteringEngine.computeMergePromptReviewPriority(
            similarity = 0.45f,
            targetPhotoCount = 12,
            sourcePhotoCount = 1,
            verifierSim = null
        )
        assertTrue("Large split half ($bigSplit) should outrank tiny 1-photo singleton ($tinySingleton)", bigSplit > tinySingleton)

        val lvConfirmed = FaceClusteringEngine.computeMergePromptReviewPriority(
            similarity = 0.36f,
            targetPhotoCount = 8,
            sourcePhotoCount = 5,
            verifierSim = 0.45f,
            verifierBoostThreshold = 0.42f
        )
        val unconfirmed = FaceClusteringEngine.computeMergePromptReviewPriority(
            similarity = 0.43f,
            targetPhotoCount = 8,
            sourcePhotoCount = 5,
            verifierSim = 0.25f,
            verifierBoostThreshold = 0.42f
        )
        assertTrue("LVFace-S >= 0.42 confirmation should boost priority ($lvConfirmed > $unconfirmed)", lvConfirmed > unconfirmed)

        // Bounded impact bonus (<= 0.08) cannot let huge unrelated pair beat strong match
        val hugeLowSim = FaceClusteringEngine.computeMergePromptReviewPriority(0.30f, 500, 500)
        val strongSmallSim = FaceClusteringEngine.computeMergePromptReviewPriority(0.45f, 2, 2)
        assertTrue("Impact bonus must stay bounded ($strongSmallSim > $hugeLowSim)", strongSmallSim > hugeLowSim)
    }

    // =========================================================================
    // Leap 3: Personalized Lookalike Negative-Subspace Margin Separation
    // =========================================================================

    @Test
    fun lookalikeSubspaceProjection_matchesExplicitVectorAlgebra_andSeparatesTwins() {
        val pos = unitVec512(0 to 0.85f, 1 to 0.527f)
        val neg = unitVec512(0 to 0.85f, 1 to -0.527f)
        val queryImpostor = unitVec512(0 to 0.55f, 1 to -0.35f, 2 to 0.758f)

        val rQp = FaceClusteringEngine.cosineSimilarity(queryImpostor, pos)
        val rQn = FaceClusteringEngine.cosineSimilarity(queryImpostor, neg)
        val posNegCos = FaceClusteringEngine.cosineSimilarity(pos, neg)
        val fastProj = FaceClusteringEngine.computeLookalikeSubspaceProjection(rQp, rQn, posNegCos, beta = 0.35f)
        assertNotNull(fastProj)

        // Verify closed-form formula matches explicit 512-d projection to < 1e-4
        val s = FloatArray(512) { i -> pos[i] + neg[i] }
        val sNorm = sqrt(s.sumOf { it.toDouble() * it.toDouble() }).toFloat()
        for (i in s.indices) s[i] /= sNorm
        fun projectOut(v: FloatArray): FloatArray {
            val dot = FaceClusteringEngine.cosineSimilarity(v, s)
            val p = FloatArray(512) { i -> v[i] - 0.35f * dot * s[i] }
            val n = sqrt(p.sumOf { it.toDouble() * it.toDouble() }).toFloat()
            for (i in p.indices) p[i] /= n
            return p
        }
        val explicitProjPos = FaceClusteringEngine.cosineSimilarity(projectOut(queryImpostor), projectOut(pos))
        val explicitProjNeg = FaceClusteringEngine.cosineSimilarity(projectOut(queryImpostor), projectOut(neg))
        assertTrue(abs(fastProj!!.projectedPosSim - explicitProjPos) < 1e-4f)
        assertTrue(abs(fastProj.projectedNegSim - explicitProjNeg) < 1e-4f)

        // Sub-0.42 impostor (which bypassed the legacy 0.42 raw floor!) is now hard-vetoed
        val impostorRep = FaceClusteringEngine.evaluateNegativeRepulsionWithSubspace(
            maxNegSim = 0.40f,
            positiveRawSim = 0.38f,
            posNegCosine = 0.45f,
            embeddingDim = 512,
            isPet = false
        )
        assertTrue("Sub-0.42 lookalike closer to rejected twin should hard-veto", impostorRep.isHardVeto)

        // Genuine Twin A face keeps 0 penalty and is NOT vetoed!
        val genuineRep = FaceClusteringEngine.evaluateNegativeRepulsionWithSubspace(
            maxNegSim = 0.36f,
            positiveRawSim = 0.71f,
            posNegCosine = 0.45f,
            embeddingDim = 512,
            isPet = false
        )
        assertFalse("Genuine face must NOT be vetoed by lookalike subspace", genuineRep.isHardVeto)
        assertEquals(0f, genuineRep.penalty, 1e-5f)
    }

    // =========================================================================
    // Leap 4: Constrained Reciprocal Jaccard Multi-Era Graph Bridge
    // =========================================================================

    @Test
    fun reciprocalJaccardBridge_mergesMultiEraChain_andRespectsCannotLinkAndRivals() {
        // 3 eras of Person A: Era1-Era2 = 0.56, Era2-Era3 = 0.55, Era1-Era3 = 0.395
        // (Era1-Era3 sits below the direct 0.44 threshold, but all 3 share reciprocal neighborhoods!)
        val era1 = unitVec512(0 to 0.76f, 1 to 0.65f)
        val era2 = unitVec512(0 to 0.88f, 1 to 0.25f, 2 to 0.40f)
        val era3 = unitVec512(0 to 0.66f, 1 to -0.16f, 2 to 0.73f)
        val unrelated = unitVec512(10 to 1.0f)

        val c1 = FaceClusteringEngine.ClusterCandidate(
            personId = "a_era1", centroid = era1, sampleCount = 3, isNamed = true,
            minPhotoEpochMs = 1_000_000L, maxPhotoEpochMs = 2_000_000L
        )
        val c2 = FaceClusteringEngine.ClusterCandidate(
            personId = "a_era2", centroid = era2, sampleCount = 3,
            minPhotoEpochMs = 3_000_000L, maxPhotoEpochMs = 4_000_000L
        )
        val c3 = FaceClusteringEngine.ClusterCandidate(
            personId = "a_era3", centroid = era3, sampleCount = 2,
            minPhotoEpochMs = 5_000_000L, maxPhotoEpochMs = 6_000_000L
        )
        val cOther = FaceClusteringEngine.ClusterCandidate(
            personId = "other", centroid = unrelated, sampleCount = 4
        )

        val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(
            clusters = listOf(c1, c2, c3, cOther)
        )
        val mergedA = groups.firstOrNull { it.targetPersonId == "a_era1" || "a_era1" in it.sourcePersonIds }
        assertNotNull("Expected era1 to consolidate", mergedA)
        val allMembersA = setOf(mergedA!!.targetPersonId) + mergedA.sourcePersonIds
        assertTrue("Expected multi-era reciprocal Jaccard bridge to unite era3 with era1 (got $allMembersA)",
            "a_era3" in allMembersA)
        assertFalse("Unrelated person must never merge", "other" in allMembersA)

        // Hard safety guard: cannot-link blocks the bridge completely
        val blockedGroups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(
            clusters = listOf(c1.copy(cannotLinkPersonIds = setOf("a_era3")), c2, c3, cOther)
        )
        val mergedBlocked = blockedGroups.firstOrNull { it.targetPersonId == "a_era1" || "a_era1" in it.sourcePersonIds }
        val blockedMembers = mergedBlocked?.let { setOf(it.targetPersonId) + it.sourcePersonIds }.orEmpty()
        assertFalse("Cannot-link must block era3 from merging", "a_era3" in blockedMembers)
    }

    // =========================================================================
    // Leap 5A: Same-Outing Masked-Face "DVT1" Outfit Linking
    // =========================================================================

    @Test
    fun maskedFaceSameOutingLinking_linksKnownRecurringPerson_rejectsStrangersAndAmbiguousOutfits() {
        val nowMs = 1_700_000_000_000L
        val aliceFace = unitVec512(0 to 1.0f)
        val maskedAliceUpper = unitVec512(0 to 0.36f, 3 to 0.933f) // partial upper-face match >= 0.28
        val aliceOutfit = deepDvt1Descriptor(0 to 1.0f)
        val maskedAliceOutfit = deepDvt1Descriptor(0 to 0.92f, 1 to 0.39f) // ~0.92 body sim
        val bobOutfit = deepDvt1Descriptor(2 to 1.0f)

        val alice = FaceClusteringEngine.ClusterCandidate(
            personId = "alice",
            centroid = aliceFace,
            sampleCount = 4,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = nowMs - 20L * 60_000L,
                    torsoDescriptor = aliceOutfit
                )
            )
        )
        val bob = FaceClusteringEngine.ClusterCandidate(
            personId = "bob",
            centroid = unitVec512(5 to 1.0f),
            sampleCount = 4,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = nowMs - 20L * 60_000L,
                    torsoDescriptor = bobOutfit
                )
            )
        )

        val matched = FaceClusteringEngine.findBestMatchingSameOutingMaskedPerson(
            faceEmbedding = maskedAliceUpper,
            faceTorsoDescriptor = maskedAliceOutfit,
            photoEpochMs = nowMs,
            candidates = listOf(alice, bob)
        )
        assertNotNull("Known recurring person in same outfit within 6h should link", matched)
        assertEquals("alice", matched!!.personId)

        // 1-shot unnamed stranger must NEVER be linked
        val unnamedSingleton = alice.copy(personId = "stranger_1", sampleCount = 1, isNamed = false, isFavorite = false)
        assertNull(
            FaceClusteringEngine.findBestMatchingSameOutingMaskedPerson(
                faceEmbedding = maskedAliceUpper,
                faceTorsoDescriptor = maskedAliceOutfit,
                photoEpochMs = nowMs,
                candidates = listOf(unnamedSingleton, bob)
            )
        )

        // Ambiguous twin wearing matching uniform (margin < 0.09) must be rejected
        val uniformTwin = bob.copy(
            personId = "twin_uniform",
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = nowMs - 15L * 60_000L,
                    torsoDescriptor = deepDvt1Descriptor(0 to 0.88f, 1 to 0.475f)
                )
            )
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingSameOutingMaskedPerson(
                faceEmbedding = maskedAliceUpper,
                faceTorsoDescriptor = maskedAliceOutfit,
                photoEpochMs = nowMs,
                candidates = listOf(alice, uniformTwin)
            )
        )

        // Out-of-window (> 6 hours) must be rejected
        assertNull(
            FaceClusteringEngine.findBestMatchingSameOutingMaskedPerson(
                faceEmbedding = maskedAliceUpper,
                faceTorsoDescriptor = maskedAliceOutfit,
                photoEpochMs = nowMs + 8L * 3_600_000L,
                candidates = listOf(alice, bob)
            )
        )
    }

    // =========================================================================
    // Leap 5B: Multi-Event Social-Circle 2-Photo Background Promotion
    // =========================================================================

    @Test
    fun discoverRecurringBackgroundClusters_promotesTwoPhotoDistinctDaySharedTrustedCompanion() {
        val day1 = 1_700_000_000_000L
        val day3 = day1 + 48L * 3_600_000L
        val embA = unitVec512(0 to 0.90f, 1 to 0.436f)
        val embB = unitVec512(0 to 0.86f, 1 to 0.510f) // high adult match (~0.996)

        val s1 = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "bg1",
            itemId = "photo1",
            embedding = embA,
            bboxLeft = 0.20f, bboxTop = 0.20f, bboxRight = 0.28f, bboxBottom = 0.30f,
            qualityScore = 0.55f,
            photoEpochMs = day1,
            coOccurringTrustedPersonIds = setOf("trusted_mom")
        )
        val s2 = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "bg2",
            itemId = "photo2",
            embedding = embB,
            bboxLeft = 0.40f, bboxTop = 0.22f, bboxRight = 0.48f, bboxBottom = 0.32f,
            qualityScore = 0.52f,
            photoEpochMs = day3,
            coOccurringTrustedPersonIds = setOf("trusted_mom", "trusted_dad")
        )

        val promoted = FaceClusteringEngine.discoverRecurringBackgroundClusters(listOf(s1, s2))
        assertEquals("2 sightings >=24h apart with shared trusted companion should promote", 1, promoted.size)
        assertEquals(2, promoted.first().size)

        // Same-day (< 24h) without deep torso match must NOT promote on 2 photos
        val sameDay = s2.copy(photoEpochMs = day1 + 2L * 3_600_000L)
        assertTrue(
            "Same-day 2-photo background sighting without torso must stay unpromoted",
            FaceClusteringEngine.discoverRecurringBackgroundClusters(listOf(s1, sameDay)).isEmpty()
        )

        // Distinct days with NO shared trusted companion must NOT promote on 2 photos
        val noSharedFriend = s2.copy(coOccurringTrustedPersonIds = setOf("different_person"))
        assertTrue(
            "Distinct-day 2-photo background sighting without shared trusted person must stay unpromoted",
            FaceClusteringEngine.discoverRecurringBackgroundClusters(listOf(s1, noSharedFriend)).isEmpty()
        )
    }

    // =========================================================================
    // Leap 6: Cross-Frame Burst Face Detection ROI Transfer
    // =========================================================================

    @Test
    fun burstFaceHintTransfer_validatesBurstContinuityAndComputesOnlyMissingRois() {
        val t0 = 1_700_000_000_000L
        assertTrue(
            FaceClusteringEngine.canTransferBurstFaceHints(
                prevParentId = "album_dcim",
                curParentId = "album_dcim",
                prevEpochMs = t0,
                curEpochMs = t0 + 4_000L,
                prevWidth = 1600,
                prevHeight = 1200,
                curWidth = 1600,
                curHeight = 1200,
                prevDHash = 0x123456789ABCDEF0L,
                curDHash = 0x123456789ABCDEF3L, // Hamming = 2 <= 14
                prevBoxCount = 8
            )
        )
        assertFalse(
            "Different albums must never transfer burst face hints",
            FaceClusteringEngine.canTransferBurstFaceHints(
                prevParentId = "album_a",
                curParentId = "album_b",
                prevEpochMs = t0,
                curEpochMs = t0 + 2_000L,
                prevWidth = 1600,
                prevHeight = 1200,
                curWidth = 1600,
                curHeight = 1200,
                prevDHash = 0x1234L,
                curDHash = 0x1234L,
                prevBoxCount = 8
            )
        )
        assertFalse(
            "Time gap > 45s must not transfer burst face hints",
            FaceClusteringEngine.canTransferBurstFaceHints(
                prevParentId = "album_dcim",
                curParentId = "album_dcim",
                prevEpochMs = t0,
                curEpochMs = t0 + 90_000L,
                prevWidth = 1600,
                prevHeight = 1200,
                curWidth = 1600,
                curHeight = 1200,
                prevDHash = 0x1234L,
                curDHash = 0x1234L,
                prevBoxCount = 8
            )
        )

        val prevBoxes = listOf(
            FaceBox(0.10f, 0.30f, 0.16f, 0.38f), // covered
            FaceBox(0.45f, 0.35f, 0.50f, 0.42f), // missing #1
            FaceBox(0.75f, 0.40f, 0.79f, 0.46f)  // missing #2
        )
        val curBoxes = listOf(
            FaceBox(0.105f, 0.302f, 0.162f, 0.382f) // overlaps prevBoxes[0]
        )
        val rois = FaceClusteringEngine.computeBurstMissingFaceRois(
            prevBoxes = prevBoxes,
            currentBoxes = curBoxes,
            imageWidth = 1600,
            imageHeight = 1200,
            maxRois = 4
        )
        assertEquals("Exactly 2 missing burst faces should yield 2 ROIs", 2, rois.size)
        for (roi in rois) {
            assertTrue(roi.left >= 0 && roi.top >= 0)
            assertTrue(roi.left + roi.width <= 1600 && roi.top + roi.height <= 1200)
            assertTrue(roi.width >= 96 && roi.height >= 96)
        }
    }

    // =========================================================================
    // Leaps 7 & 8: Depth QNN Static Grid + Early SigLIP 2 NPU/GPU Overlap Gate
    // =========================================================================

    @Test
    fun depthTargetGrid_usesStatic252OnQnnHtp_andPreservesAspectRatioOnCpu() {
        val qnnGrid = DepthSubjectEngine.computeTargetGridSize(1080, 1920, useStaticQnnGrid = true)
        assertEquals(DepthSubjectScorer.INPUT_SIZE to DepthSubjectScorer.INPUT_SIZE, qnnGrid)

        val cpuGrid = DepthSubjectEngine.computeTargetGridSize(1080, 1920, useStaticQnnGrid = false)
        assertTrue("CPU grid must preserve portrait aspect ratio (${cpuGrid.first} < ${cpuGrid.second})", cpuGrid.first < cpuGrid.second)
        assertEquals(0, cpuGrid.first % 14)
        assertEquals(0, cpuGrid.second % 14)
    }

    @Test
    fun earlySemanticOverlapWithMlKit_respectsAcceleratorThermalAndDeferralGuards() {
        assertTrue(
            SmartRecognitionManager.shouldEarlyOverlapSemanticWithMlKit(
                isSemanticOnAccelerator = true,
                isSemanticAvailable = true,
                canReuseBurstSemantic = false,
                isVideo = false,
                mayDeferSemanticOnZeroFaces = false,
                thermalStatus = 0,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            "Must not overlap when SigLIP 2 runs on CPU (would contend with EfficientNet)",
            SmartRecognitionManager.shouldEarlyOverlapSemanticWithMlKit(
                isSemanticOnAccelerator = false,
                isSemanticAvailable = true,
                canReuseBurstSemantic = false,
                isVideo = false,
                mayDeferSemanticOnZeroFaces = false,
                thermalStatus = 0,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            "Must not overlap when thermal throttling or hot battery",
            SmartRecognitionManager.shouldEarlyOverlapSemanticWithMlKit(
                isSemanticOnAccelerator = true,
                isSemanticAvailable = true,
                canReuseBurstSemantic = false,
                isVideo = false,
                mayDeferSemanticOnZeroFaces = false,
                thermalStatus = 2,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            "Must not overlap when semantic encoding may be deferred on zero-face photos",
            SmartRecognitionManager.shouldEarlyOverlapSemanticWithMlKit(
                isSemanticOnAccelerator = true,
                isSemanticAvailable = true,
                canReuseBurstSemantic = false,
                isVideo = false,
                mayDeferSemanticOnZeroFaces = true,
                thermalStatus = 0,
                batteryTempC = 34.0f
            )
        )
    }

    // =========================================================================
    // Real-Phone Group Photo & Bystander Fixes (Back-Row, Sideways, Border, Snapchat)
    // =========================================================================

    @Test
    fun posedMultiRowGroup_protectsSharpYoloBackRowMemberBehindFrontRowShoulders() {
        // Reproduces exact 10-person indoor group layout (tmp_ae44f4c2): back-left member F[5]
        // stands directly behind a front-row man (1.56x wider face) with dep=0.25, sal=0.01,
        // yolo=0.88, pH=0.168, ada=25.0 — must stay PRIMARY_SUBJECT (isPosedGroupMember=true)!
        val data = arrayOf(
            floatArrayOf(0f, 0.295f, 0.309f, 0.341f, 0.387f, 8.4f, 0.06f, 0.52f, 0.77f, 0.232f, 21.6f),
            floatArrayOf(1f, 0.671f, 0.257f, 0.725f, 0.338f, 10.5f, 0.11f, 0.59f, 0.88f, 0.759f, 22.8f),
            floatArrayOf(2f, 0.507f, 0.306f, 0.556f, 0.391f, 3.3f, 0.02f, 0.60f, 0.90f, 0.707f, 23.0f),
            floatArrayOf(3f, 0.356f, 0.410f, 0.409f, 0.496f, 11.4f, 0.92f, 0.79f, 0.90f, 0.608f, 26.1f),
            floatArrayOf(4f, 0.421f, 0.315f, 0.460f, 0.390f, 0.1f, 0.14f, 0.45f, 0.84f, 0.191f, 23.3f),
            floatArrayOf(5f, 0.232f, 0.253f, 0.273f, 0.308f, 5.2f, 0.01f, 0.25f, 0.88f, 0.168f, 25.0f),
            floatArrayOf(6f, 0.363f, 0.269f, 0.394f, 0.324f, 4.4f, 0.40f, 0.34f, 0.84f, 0.157f, 25.5f),
            floatArrayOf(7f, 0.607f, 0.287f, 0.652f, 0.362f, 5.8f, 0.18f, 0.50f, 0.73f, 0.672f, 22.6f),
            floatArrayOf(8f, 0.802f, 0.179f, 0.864f, 0.283f, 8.9f, 0.96f, 0.66f, 0.95f, 0.834f, 25.9f),
            floatArrayOf(9f, 0.153f, 0.271f, 0.217f, 0.375f, 11.2f, 0.03f, 0.70f, 0.95f, 0.742f, 24.3f)
        )
        val inputs = data.map { d ->
            val box = FaceBox(d[1], d[2], d[3], d[4])
            FaceClusteringEngine.FaceSalienceInput(
                index = d[0].toInt(),
                box = box,
                sharpnessScore = if (d[0].toInt() == 5) 15.16f else 25f,
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                edgeAcuityScore = 35f,
                matchedPersonHeight = d[9],
                absEulerY = d[5],
                aiSubjectSaliency = d[6],
                maskForegroundFraction = 0.201f,
                relMaxDim = ((box.width * 1280f + box.height * 960f) * 0.5f) / 1280f,
                hasNoForegroundSubject = false,
                scenePersonCount = 10,
                aiDepthScore = if (d[0].toInt() == 5) 0.237f else d[7],
                rawFeatureNorm = d[10],
                yoloPersonScore = d[8],
                sceneForegroundDepth = 0.737f,
                maxScenePersonHeight = 0.834f
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(inputs)
        for (i in 0 until 10) {
            val dec = decisions[i]!!
            assertEquals("All 10 posed indoor group members must be PRIMARY_SUBJECT (failed idx=$i)",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, dec.tier)
            assertFalse("Back-row member idx=$i must not be flagged as distant bystander", dec.isDistantBystander)
        }
    }

    @Test
    fun mirrorPaddedBorderSpan_acceptsTrueEdgeStraddlingFaces_andRejectsInteriorReflections() {
        // Real left-border half-face (pedal boat pink-shirt guy: unpadded [-77, 76], W=720)
        val leftAccept = FaceClusteringEngine.acceptMirrorPaddedBorderSpan(
            unpaddedLeft = -77.3f, unpaddedRight = 76.0f, imageWidth = 720f, isLeftBorder = true
        )
        assertNotNull("True left-edge straddling face should be accepted", leftAccept)
        assertEquals(0f, leftAccept!!.first, 0.01f)
        assertEquals(76.0f, leftAccept.second, 0.01f)

        // Mirrored duplicate of an interior face strictly inside the reflected padding ([-177, -105])
        assertNull(
            "Purely reflected interior ghost must be rejected",
            FaceClusteringEngine.acceptMirrorPaddedBorderSpan(
                unpaddedLeft = -177f, unpaddedRight = -105f, imageWidth = 720f, isLeftBorder = true
            )
        )
        // Interior face not touching the left edge ([105, 185])
        assertNull(
            "Non-straddling interior face must be ignored by border mirror pass",
            FaceClusteringEngine.acceptMirrorPaddedBorderSpan(
                unpaddedLeft = 105f, unpaddedRight = 185f, imageWidth = 720f, isLeftBorder = true
            )
        )

        // Real right-border half-face (pizza right guy: unpadded [653, 785], W=720)
        val rightAccept = FaceClusteringEngine.acceptMirrorPaddedBorderSpan(
            unpaddedLeft = 653.2f, unpaddedRight = 785.0f, imageWidth = 720f, isLeftBorder = false
        )
        assertNotNull("True right-edge straddling face should be accepted", rightAccept)
        assertEquals(653.2f, rightAccept!!.first, 0.01f)
        assertEquals(720f, rightAccept.second, 0.01f)
    }

    @Test
    fun snapchatScreenshotRescue_rescuesRealSnapchatFriendPhotos_andStillBlocksUiScreenshots() {
        // Real Snapchat photo with bottom "Reply to..." bar (screenshotSceneScore = 0.0956)
        assertTrue(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20230610_181739_Snapchat.jpg",
                relativePath = "DCIM/Camera",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.0956f,
                wholePhotoMlLabels = listOf("Text" to 0.72f, "Person" to 0.90f),
                hasLivingForegroundFace = true
            )
        )
        // Real gallery/app UI screenshot (0.1096, non-Snapchat) stays blocked!
        assertFalse(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_2026-12-24-12-14-41-157_com.luminagallery.drive.jpg",
                relativePath = "Pictures/Screenshots",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.1096f,
                wholePhotoMlLabels = listOf("Screenshot" to 0.85f),
                hasLivingForegroundFace = true
            )
        )
        // Snapchat cartoon/meme screenshot stays blocked!
        assertFalse(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20230610_181739_Snapchat.jpg",
                relativePath = "DCIM/Camera",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.085f,
                wholePhotoMlLabels = listOf("Cartoon" to 0.82f),
                hasLivingForegroundFace = true
            )
        )
    }

    @Test
    fun salientWidePosedGroup_withOverhangingRoofShiftedDepth_keepsAll13PrimarySubjects() {
        // Real deck group geometry (P032): 13 salient frontal people standing side-by-side at
        // identical depth 0.27..0.33 because an overhanging roof shifts DepthAnything V2's global
        // [0..1] normalization (`sceneForegroundDepth = 0.3135`).
        val xs = floatArrayOf(0.19f, 0.23f, 0.28f, 0.32f, 0.36f, 0.41f, 0.44f, 0.44f, 0.49f, 0.49f, 0.55f, 0.58f, 0.61f)
        val ys = floatArrayOf(0.56f, 0.55f, 0.56f, 0.56f, 0.55f, 0.57f, 0.55f, 0.57f, 0.55f, 0.57f, 0.55f, 0.56f, 0.55f)
        val inputs = xs.indices.map { i ->
            val w = if (i == 4) 0.033f else 0.026f
            val h = 0.025f
            val box = FaceBox(xs[i], ys[i], xs[i] + w, ys[i] + h)
            FaceClusteringEngine.FaceSalienceInput(
                index = i,
                box = box,
                sharpnessScore = 18f,
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                edgeAcuityScore = 34f,
                matchedPersonHeight = if (i < 6) 0.26f else 0f,
                absEulerY = 6f,
                aiSubjectSaliency = 0.92f,
                maskForegroundFraction = 0.142f,
                relMaxDim = 0.022f,
                hasNoForegroundSubject = false,
                scenePersonCount = 13,
                aiDepthScore = 0.29f + (i % 4) * 0.01f,
                rawFeatureNorm = 23.0f,
                yoloPersonScore = if (i < 6) 0.75f else 0f,
                sceneForegroundDepth = 0.3135f,
                maxScenePersonHeight = 0.30f,
                inForegroundDepthPlane = true
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(inputs)
        for (i in inputs.indices) {
            val dec = decisions[i]!!
            assertEquals("Deck group face #$i must be COHERENT_GROUP",
                FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP, dec.sceneType)
            assertEquals("Deck group face #$i must be PRIMARY_SUBJECT",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, dec.tier)
        }
    }

    @Test
    fun confirmedLargePosedGroup_protectsFrontRowSeatedMemberBelowStandingRow() {
        // Real 13-person family portrait (P031): 12 standing/seated adults & kids in rows at y=0.37..0.55
        // plus 1 little boy sitting on a low stool right in front center (x=0.42, y=0.74, closest dep=0.324).
        val standing = listOf(
            0.31f to 0.43f, 0.37f to 0.44f, 0.37f to 0.51f, 0.45f to 0.46f,
            0.43f to 0.55f, 0.51f to 0.52f, 0.53f to 0.46f, 0.57f to 0.52f,
            0.61f to 0.37f, 0.68f to 0.45f, 0.70f to 0.39f, 0.77f to 0.40f
        )
        val inputs = ArrayList<FaceClusteringEngine.FaceSalienceInput>(13)
        standing.forEachIndexed { i, (cx, cy) ->
            val box = FaceBox(cx - 0.015f, cy - 0.025f, cx + 0.015f, cy + 0.025f)
            inputs.add(
                FaceClusteringEngine.FaceSalienceInput(
                    index = i, box = box, sharpnessScore = 32f,
                    ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, edgeAcuityScore = 62f,
                    matchedPersonHeight = 0.36f, absEulerY = 5f,
                    aiSubjectSaliency = if (i % 2 == 0) 0.75f else 0.12f,
                    maskForegroundFraction = 0.068f, relMaxDim = 0.034f,
                    hasNoForegroundSubject = false, scenePersonCount = 13,
                    aiDepthScore = 0.18f + (i % 3) * 0.05f, rawFeatureNorm = 24.5f,
                    yoloPersonScore = 0.85f, sceneForegroundDepth = 0.097f,
                    maxScenePersonHeight = 0.45f, inForegroundDepthPlane = true
                )
            )
        }
        // Front-center child sitting on stool directly below the standing row
        inputs.add(
            FaceClusteringEngine.FaceSalienceInput(
                index = 12, box = FaceBox(0.405f, 0.719f, 0.432f, 0.762f), sharpnessScore = 24.6f,
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, edgeAcuityScore = 55.3f,
                matchedPersonHeight = 0.232f, absEulerY = 0.8f, aiSubjectSaliency = 0.11f,
                maskForegroundFraction = 0.068f, relMaxDim = 0.0294f,
                hasNoForegroundSubject = false, scenePersonCount = 13,
                aiDepthScore = 0.324f, rawFeatureNorm = 23.04f,
                yoloPersonScore = 0.69f, sceneForegroundDepth = 0.097f,
                maxScenePersonHeight = 0.45f, inForegroundDepthPlane = true
            )
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(inputs)
        val childDec = decisions[12]!!
        assertEquals("Front-row seated child in 13-person family group must be PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, childDec.tier)
        assertTrue("Front-row seated child must be recognized as posed group member", childDec.isPosedGroupMember)
    }

    @Test
    fun borderClippedForegroundSubject_isProtectedFromSetContextVetoAndNonFaceBystanderDrop() {
        // Case 1 (P005): Left-border half-face in 4-person friend selfie must not be vetoed by Leap 1
        val borderFriend = FaceClusteringEngine.FaceSalienceInput(
            index = 3, box = FaceBox(0.000f, 0.469f, 0.128f, 0.654f), sharpnessScore = 22.5f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, edgeAcuityScore = 30.8f,
            matchedPersonHeight = 0.226f, absEulerY = 0.2f, aiSubjectSaliency = 0.11f,
            maskForegroundFraction = 0.202f, relMaxDim = 0.124f, hasNoForegroundSubject = false,
            scenePersonCount = 4, aiDepthScore = 0.446f, rawFeatureNorm = 15.1f,
            yoloPersonScore = 0.77f, sceneForegroundDepth = 0.541f, maxScenePersonHeight = 0.352f,
            inForegroundDepthPlane = true
        )
        val centerFriend = borderFriend.copy(
            index = 0, box = FaceBox(0.44f, 0.55f, 0.65f, 0.67f), aiSubjectSaliency = 0.93f,
            aiDepthScore = 0.55f, rawFeatureNorm = 24.1f, yoloPersonScore = 0.92f, matchedPersonHeight = 0.352f
        )
        val dec = FaceClusteringEngine.FaceSalienceDecision(
            tier = FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            isPosedGroupMember = false,
            isDistantBystander = false,
            sceneType = FaceClusteringEngine.PhotoSceneType.STANDARD_OR_CROWD
        )
        assertFalse(
            "Large camera-border clipped foreground friend must NOT be vetoed by SetContextBystanderVeto",
            FaceClusteringEngine.evaluateSetContextBystanderVeto(
                face = borderFriend,
                allFaces = listOf(centerFriend, borderFriend),
                decision = dec,
                roleMargin = -0.017f,
                incidentalMargin = -0.027f,
                crowdMargin = -0.020f
            )
        )

        // Case 2 (P007): Right-border close-up friend at pizza table (`NON_FACE_MAIN_SUBJECT`)
        val pizzaFriendCenter = FaceClusteringEngine.FaceSalienceInput(
            index = 0, box = FaceBox(0.604f, 0.089f, 0.730f, 0.212f), sharpnessScore = 20.0f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, edgeAcuityScore = 43.4f,
            matchedPersonHeight = 0.382f, absEulerY = 19.7f, aiSubjectSaliency = 0.00f,
            maskForegroundFraction = 0.106f, relMaxDim = 0.097f, hasNoForegroundSubject = false,
            scenePersonCount = 3, aiDepthScore = 0.196f, rawFeatureNorm = 21.0f,
            yoloPersonScore = 0.84f, sceneForegroundDepth = 0.740f, maxScenePersonHeight = 0.474f,
            hasLargerNonFaceForegroundPerson = true, inForegroundDepthPlane = true
        )
        val pizzaFriendBorder = FaceClusteringEngine.FaceSalienceInput(
            index = 1, box = FaceBox(0.911f, 0.008f, 1.000f, 0.200f), sharpnessScore = 50.5f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, edgeAcuityScore = 53.6f,
            matchedPersonHeight = 0.474f, absEulerY = 2.4f, aiSubjectSaliency = 0.00f,
            maskForegroundFraction = 0.106f, relMaxDim = 0.121f, hasNoForegroundSubject = false,
            scenePersonCount = 3, aiDepthScore = 0.197f, rawFeatureNorm = 19.9f,
            yoloPersonScore = 0.93f, sceneForegroundDepth = 0.740f, maxScenePersonHeight = 0.474f,
            hasLargerNonFaceForegroundPerson = true, inForegroundDepthPlane = true
        )
        val pizzaDecs = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(pizzaFriendCenter, pizzaFriendBorder))
        assertEquals(
            "Close-up border-clipped friend at pizza table must stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            pizzaDecs[1]!!.tier
        )
        assertFalse("Close-up border-clipped friend must not be flagged as distant bystander",
            pizzaDecs[1]!!.isDistantBystander)
    }

    @Test
    fun qnnSustainedMode_andProactiveThermalPacing_keepContinuousScansCool() {
        // Continuous scan models use sustained_high_performance (not peak-voltage burst)
        assertEquals("sustained_high_performance", OnnxRuntimeSupport.resolveQnnHtpPerformanceMode(interactiveBurst = false))
        assertEquals("burst", OnnxRuntimeSupport.resolveQnnHtpPerformanceMode(interactiveBurst = true))

        // Proactive gentle micro-pacing kicks in smoothly before 37.5C charging / 38.5C unplugged
        assertEquals(
            65L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 0, isCharging = true, isPowerSaveMode = false,
                runningInBackground = true, batteryPercent = 80, batteryTempC = 36.8f
            )
        )
        assertEquals(
            45L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 0, isCharging = false, isPowerSaveMode = false,
                runningInBackground = true, batteryPercent = 80, batteryTempC = 37.8f
            )
        )

        // AdaFace WebGPU batching overlaps with NPU scene models ONLY when cool & GPU uncontested
        assertTrue(
            SmartRecognitionManager.shouldOverlapAdaFaceBatchWithSceneModels(
                isAdaFaceBatchReady = true, needsFreshSceneModel = true,
                isSaliencyOnWebGpu = false, thermalStatus = 0, batteryTempC = 34.0f
            )
        )
        assertFalse(
            "Do not heat-stack GPU+NPU overlap once battery reaches 38.5C",
            SmartRecognitionManager.shouldOverlapAdaFaceBatchWithSceneModels(
                isAdaFaceBatchReady = true, needsFreshSceneModel = true,
                isSaliencyOnWebGpu = false, thermalStatus = 0, batteryTempC = 38.6f
            )
        )
        assertFalse(
            "Do not contend WebGPU when U2-Net-P is also on WebGPU",
            SmartRecognitionManager.shouldOverlapAdaFaceBatchWithSceneModels(
                isAdaFaceBatchReady = true, needsFreshSceneModel = true,
                isSaliencyOnWebGpu = true, thermalStatus = 0, batteryTempC = 34.0f
            )
        )
    }
}
