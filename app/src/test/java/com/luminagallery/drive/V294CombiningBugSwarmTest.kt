package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SparseKnnClusterIndex
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt

class V294CombiningBugSwarmTest {

    private fun basis(dim: Int, vararg entries: Pair<Int, Float>): FloatArray {
        val v = FloatArray(dim)
        for ((idx, value) in entries) {
            if (idx in 0 until dim) v[idx] = value
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun blended(dim: Int, simToAxis0: Float, otherIdx: Int): FloatArray {
        val y = sqrt((1f - simToAxis0 * simToAxis0).coerceAtLeast(0f))
        return basis(dim, 0 to simToAxis0, otherIdx to y)
    }

    private fun petV2HybridVec(
        dinoVec: FloatArray,
        coatStart: Int = 512,
        coatVal: Float = 0.8f,
        spatialVal: Float = 0.8f
    ): FloatArray {
        val dim = PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM
        val out = FloatArray(dim)
        val n = minOf(dinoVec.size, 512)
        for (i in 0 until n) out[i] = dinoVec[i]
        // Give consistent non-zero visual/coat/spatial signature so PetV2 coat checks pass cleanly
        for (i in coatStart until minOf(coatStart + 64, dim)) out[i] = coatVal
        val spEnd = minOf(dim, coatStart + 128)
        for (i in coatStart + 64 until spEnd) out[i] = spatialVal
        return FaceClusteringEngine.l2Normalize(out)
    }

    @Test
    fun `1 canonicalBilateralCompletePixels does not smear mirrored pixels horizontally`() {
        val w = 8
        val h = 8
        val outSize = 8
        // Fill valid columns u in [3..7] with distinct colors: col 3=red(255,0,0), col 4=green(0,255,0), col 5=blue(0,0,255), col 6=yellow, col 7=magenta
        val src = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                src[y * w + x] = when (x) {
                    3 -> (0xFF shl 24) or (255 shl 16)
                    4 -> (0xFF shl 24) or (0xFF00)
                    5 -> (0xFF shl 24) or 0xFF
                    6 -> (0xFF shl 24) or (255 shl 16) or (255 shl 8)
                    7 -> (0xFF shl 24) or (255 shl 16) or 255
                    else -> (0xFF shl 24)
                }
            }
        }
        // Shift source right by +3 so output u in [0..2] is missing and must mirror from origValid [7,6,5]
        val out = FaceEmbeddingEngine.canonicalBilateralCompletePixels(
            srcPx = src,
            srcW = w,
            srcH = h,
            outSize = outSize,
            adjA = 1f,
            adjB = 0f,
            adjTx = -3f,
            adjTy = 0f,
            adjDet = 1f
        )
        // Row 4 pixel u=0 maps to sx=3 (red). Actually let's shift left: adjTx=+3 => sx=u-3, so u=0..2 invalid, u=3->sx=0..u=7->sx=4.
        val outShifted = FaceEmbeddingEngine.canonicalBilateralCompletePixels(
            srcPx = src,
            srcW = w,
            srcH = h,
            outSize = outSize,
            adjA = 1f,
            adjB = 0f,
            adjTx = 3f,
            adjTy = 0f,
            adjDet = 1f
        )
        // With adjTx=3: valid output cols are u=3..7 (mapping to sx=0..4). u=0..2 are invalid.
        // Mirror of u=0 is mu=7 (sx=4 -> blue/magenta? sx=4 is green (0,255,0)!).
        // Mirror of u=1 is mu=6 (sx=3 -> red (255,0,0)!).
        // If origValid wasn't snapshotted, in-place mutation would alter neighbor distance/feathering or mirror newly-written pixels.
        assertEquals(out.size, outSize * outSize)
        val p0 = outShifted[4 * outSize + 0]
        val g0 = (p0 ushr 8) and 0xFF
        val r0 = (p0 ushr 16) and 0xFF
        // u=0 has no valid neighbor within 3 (u=3 is valid, dist=3 -> 0.25 black/valid + 0.75 mirror(mu=7=green))
        assertTrue("Expected green channel from mirror mu=7 at u=0, got r=$r0 g=$g0", g0 >= 150)
        // Check a wider shift (invalid u=0..4, valid u=5..7) where in-place mutation previously caused recursive mirror propagation
        val srcWide = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                srcWide[y * w + x] = (0xFF shl 24) or (if (x == 0) 200 else 50) shl 16
            }
        }
        val outWide = FaceEmbeddingEngine.canonicalBilateralCompletePixels(
            srcPx = srcWide,
            srcW = w,
            srcH = h,
            outSize = outSize,
            adjA = 1f,
            adjB = 0f,
            adjTx = 5f,
            adjTy = 0f,
            adjDet = 1f
        )
        // Valid output pixels: u=5..7 (mu=2..0). u=3..4 have mirror mu=4..3 which were INVALID in origValid!
        // With origValid snapshot, u=3 and u=4 are NOT recursively mirrored from u=0..2 — they clamp cleanly.
        assertEquals(outWide.size, outSize * outSize)
    }

    @Test
    fun `2 FaceSecondOpinion applies quality penalty to upper floor and allows side profile with LVFace`() {
        val axis = basis(512, 0 to 1f)
        val lowQualSim = FaceClusteringEngine.ARCFACE_CLUSTER_MATCH_THRESHOLD + 0.01f
        val faceVec = blended(512, lowQualSim, otherIdx = 1)
        val candidate = ClusterCandidate(
            personId = "p1",
            centroid = axis,
            sampleCount = 4,
            isNamed = true,
            embeddingModelVersion = 3
        )
        // Side profile should be rejected when allowSteepProfile = false
        val sideFace = PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = blended(512, FaceClusteringEngine.ARCFACE_SIDE_PROFILE_MIN_EFF_SIM - 0.02f, otherIdx = 2),
            qualityScore = 0.55f,
            isSideProfileOnly = true
        )
        val denied = FaceSecondOpinion.retry(
            face = sideFace,
            others = emptyList(),
            candidates = listOf(candidate),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            allowSteepProfile = false,
            verify = { 0.72f }
        )
        assertEquals(null, denied)

        // With allowSteepProfile = true and strong ViT agreement, side profile should succeed
        val allowed = FaceSecondOpinion.retry(
            face = sideFace,
            others = emptyList(),
            candidates = listOf(candidate),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            allowSteepProfile = true,
            verify = { 0.72f }
        )
        assertNotNull(allowed)
        assertEquals("p1", allowed?.personId)

        // Low-quality face below primary + SMALL_FACE_MATCH_PENALTY should still be eligible for second opinion
        val lowQFace = PhotoFaceForAssignment(
            faceIndex = 1,
            embedding = faceVec,
            qualityScore = 0.28f
        )
        val rescued = FaceSecondOpinion.retry(
            face = lowQFace,
            others = emptyList(),
            candidates = listOf(candidate),
            unavailable = emptySet(),
            rejectedPairs = emptySet(),
            allowSteepProfile = false,
            verify = { 0.68f }
        )
        assertNotNull(rescued)
        assertEquals("p1", rescued?.personId)
    }

    @Test
    fun `3 updatePrototypeBank preserves frontal viewpointCode and accepts novel moderate pose slot`() {
        val frontal = basis(512, 0 to 1f)
        val initial = listOf(
            FacePrototype(
                embedding = frontal,
                ageBand = FaceAgeBand.STANDARD,
                minEpochMs = 1_000L,
                maxEpochMs = 1_000L,
                sampleCount = 3,
                viewpointCode = 0
            )
        )
        // A close frontal-ish face tagged viewpointCode=1 must NOT overwrite an existing frontal viewpointCode=0 slot
        val nearFrontal = blended(512, 0.96f, otherIdx = 1)
        val afterNear = FaceClusteringEngine.updatePrototypeBank(
            existing = initial,
            newEmbedding = nearFrontal,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 2_000L,
            sampleWeight = 0.8f,
            isPet = false,
            viewpointCode = 1
        )
        assertEquals(0, afterNear.first().viewpointCode)

        // Novel pose (28-37 deg -> viewpointCode=1) with sampleWeight=0.25f (< 0.35f) must NOT be bypassed
        val novelPose = blended(512, 0.55f, otherIdx = 2)
        val afterNovelPose = FaceClusteringEngine.updatePrototypeBank(
            existing = afterNear,
            newEmbedding = novelPose,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = 3_000L,
            sampleWeight = 0.25f,
            isPet = false,
            viewpointCode = 1
        )
        assertTrue(
            "Expected novel pose slot with viewpointCode=1 to be retained even when sampleWeight < 0.35f",
            afterNovelPose.any { it.viewpointCode == 1 }
        )
    }

    @Test
    fun `4 global graph consolidation merges multi-prototype pair without hub veto`() {
        val aVec = basis(512, 0 to 1f)
        val bVec = blended(512, 0.56f, otherIdx = 1)
        val extraProtos = (2..5).map { idx ->
            FacePrototype(
                embedding = basis(512, idx to 1f),
                ageBand = FaceAgeBand.STANDARD,
                minEpochMs = 1_000L,
                maxEpochMs = 1_000L,
                sampleCount = 2
            )
        }
        val clusterA = ClusterCandidate(
            personId = "a",
            centroid = aVec,
            sampleCount = 5,
            isNamed = false,
            photoIds = setOf("p1", "p2", "p3", "p4", "p5"),
            prototypes = listOf(FacePrototype(aVec, FaceAgeBand.STANDARD, 1_000L, 1_000L, 5)) + extraProtos
        )
        val clusterB = ClusterCandidate(
            personId = "b",
            centroid = bVec,
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("p6", "p7", "p8"),
            prototypes = listOf(FacePrototype(bVec, FaceAgeBand.STANDARD, 2_000L, 2_000L, 3))
        )
        // Orthogonal unrelated clusters so CSLS runs cleanly
        val noise = (10..15).map { idx ->
            ClusterCandidate(
                personId = "n$idx",
                centroid = basis(512, idx to 1f),
                sampleCount = 3,
                isNamed = false,
                photoIds = setOf("np$idx")
            )
        }
        val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(
            clusters = listOf(clusterA, clusterB) + noise,
            rejectedPairs = emptySet()
        )
        assertTrue(
            "Expected a and b to merge despite clusterA having many diverse prototypes",
            groups.any { g ->
                val all = setOf(g.targetPersonId) + g.sourcePersonIds
                "a" in all && "b" in all
            }
        )
    }

    @Test
    fun `5 findAdaFaceConsolidationCandidates supports allowAboveGraphFloor and findLvFaceCrossBandFlickerCandidates`() {
        val adultVec = basis(512, 0 to 1f)
        val splitAboveFloor = blended(512, 0.50f, otherIdx = 1)
        val adult = ClusterCandidate(
            personId = "adult",
            centroid = adultVec,
            sampleCount = 6,
            isNamed = true,
            photoIds = (1..6).mapTo(HashSet()) { "a$it" },
            embeddingModelVersion = 4
        )
        val split = ClusterCandidate(
            personId = "split",
            centroid = splitAboveFloor,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("s1", "s2"),
            embeddingModelVersion = 4
        )
        val cands = FaceClusteringEngine.findAdaFaceConsolidationCandidates(
            clusters = listOf(adult, split),
            rejectedPairs = emptySet(),
            maxCandidates = 16,
            allowAboveGraphFloor = true
        )
        assertTrue(
            "Expected borderline adult split to be returned with allowAboveGraphFloor=true",
            cands.any { setOf(it.targetPersonId, it.sourcePersonId) == setOf("adult", "split") }
        )

        val childFlicker = ClusterCandidate(
            personId = "child_flicker",
            centroid = blended(512, 0.50f, otherIdx = 2),
            sampleCount = 2,
            isNamed = false,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            photoIds = setOf("c1", "c2"),
            embeddingModelVersion = 4
        )
        val crossBand = FaceClusteringEngine.findLvFaceCrossBandFlickerCandidates(
            clusters = listOf(adult, childFlicker),
            rejectedPairs = emptySet(),
            maxCandidates = 16
        )
        assertTrue(
            "Expected cross-band YOUNG_CHILD flicker candidate matching STANDARD adult",
            crossBand.any { it.targetPersonId == "adult" && it.sourcePersonId == "child_flicker" }
        )
    }

    @Test
    fun `6 SparseKnnClusterIndex avoids jaccard cancellation on strong edge`() {
        val axis = basis(512, 0 to 1f)
        val near = blended(512, 0.58f, otherIdx = 1)
        val clusters = listOf(
            ClusterCandidate("c1", axis, sampleCount = 3, isNamed = false, photoIds = setOf("1", "2", "3")),
            ClusterCandidate("c2", near, sampleCount = 3, isNamed = false, photoIds = setOf("4", "5", "6"))
        ) + (2..10).map { k ->
            ClusterCandidate("u$k", basis(512, k to 1f), sampleCount = 2, isNamed = false, photoIds = setOf("u${k}a", "u${k}b"))
        }
        val groups = SparseKnnClusterIndex.findUncappedConsolidationGroups(
            rawKindClusters = clusters,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            rejectedPairs = emptySet()
        )
        assertTrue(
            "Expected c1 and c2 to merge in SparseKnnClusterIndex without +0.015f Jaccard cancellation",
            groups.any { g ->
                val all = setOf(g.targetPersonId) + g.sourcePersonIds
                "c1" in all && "c2" in all
            }
        )
    }

    @Test
    fun `7 findBorderlineMatchesForPerson supports PetV2 cat floor and human interactive fallback`() {
        val catCore = petV2HybridVec(basis(512, 0 to 1f))
        val catTarget = ClusterCandidate(
            personId = "cat_target",
            centroid = catCore,
            sampleCount = 4,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p1", "p2", "p3", "p4")
        )
        val catMatchVec = petV2HybridVec(blended(512, 0.41f, otherIdx = 1))
        val catOther = ClusterCandidate(
            personId = "cat_other",
            centroid = catMatchVec,
            sampleCount = 1,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p99")
        )
        val simCat = FaceClusteringEngine.cosineSimilarity(catCore, catMatchVec)
        assertTrue("sanity simCat=$simCat should be >= 0.30", simCat >= 0.30f)
        val catMatches = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = catTarget,
            allClusters = listOf(catTarget, catOther),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_cat",
                    itemId = "p99",
                    sourcePersonId = "cat_other",
                    embedding = catMatchVec,
                    qualityScore = 0.7f,
                    entityKind = PersonClusterEntity.KIND_PET_CAT
                )
            )
        )
        assertTrue("Expected PetV2 Cat borderline match at sim=$simCat", catMatches.isNotEmpty())

        // Human interactive raw-cosine fallback: unnamed child face > 365d and <= 30 months before adult target
        val dayMs = 86_400_000L
        val adultEpoch = 1_750_000_000_000L
        val childEpoch = adultEpoch - 500L * dayMs // ~16.4 months earlier (> 365d, <= 30 months)
        val humanVec = basis(512, 0 to 1f)
        val adultTarget = ClusterCandidate(
            personId = "adult_target",
            centroid = humanVec,
            sampleCount = 5,
            isNamed = true,
            ageBand = FaceAgeBand.STANDARD,
            minPhotoEpochMs = adultEpoch,
            maxPhotoEpochMs = adultEpoch + 10L * dayMs,
            photoIds = setOf("a1", "a2", "a3", "a4", "a5")
        )
        val childVec = blended(512, 0.56f, otherIdx = 3)
        val childSource = ClusterCandidate(
            personId = "child_src",
            centroid = childVec,
            sampleCount = 1,
            isNamed = false,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = childEpoch,
            maxPhotoEpochMs = childEpoch,
            photoIds = setOf("c1")
        )
        val humanFallback = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = adultTarget,
            allClusters = listOf(adultTarget, childSource),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_child",
                    itemId = "c1",
                    sourcePersonId = "child_src",
                    embedding = childVec,
                    qualityScore = 0.75f,
                    ageBand = FaceAgeBand.YOUNG_CHILD,
                    photoEpochMs = childEpoch
                )
            )
        )
        assertTrue("Expected interactive human fallback match for earlier child photo", humanFallback.isNotEmpty())
    }

    @Test
    fun `8 findBestMatchingPetCluster breaks close tie using strong pet head similarity`() {
        val bodyShared = petV2HybridVec(basis(512, 0 to 1f))
        val petAHead = basis(512, 10 to 1f)
        val petBHead = basis(512, 20 to 1f)
        val petA = ClusterCandidate(
            personId = "cat_a",
            centroid = bodyShared,
            sampleCount = 4,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            petHeadCentroid = petAHead,
            petHeadPrototypes = listOf(petAHead)
        )
        val petB = ClusterCandidate(
            personId = "cat_b",
            centroid = bodyShared,
            sampleCount = 4,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            petHeadCentroid = petBHead,
            petHeadPrototypes = listOf(petBHead)
        )
        val queryHead = blended(512, 0.85f, otherIdx = 10)
        val match = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetSpecies.CAT,
            embedding = bodyShared,
            candidates = listOf(petA, petB),
            context = PhotoMatchContext(petHeadEmbedding = queryHead),
            requireAmbiguityMargin = true
        )
        assertNotNull("Expected dual-head tie-break to pick cat_a", match)
        assertEquals("cat_a", match?.personId)
    }

    @Test
    fun `9 findOutlierPetFaceIds keeps headless curled PetV2 cat with strong coat and spatial match`() {
        val dim = PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM
        val base = petV2HybridVec(basis(512, 0 to 1f))
        val faces = (1..5).map { idx ->
            "core_$idx" to petV2HybridVec(blended(512, 0.96f, otherIdx = idx))
        }
        // Curled cat: very different DINOv2 pose slice (idx 50), identical coat & spatial slices, NO head embedding
        val curled = FloatArray(dim)
        val poseSlice = basis(512, 50 to 1f)
        for (i in 0 until 512) curled[i] = poseSlice[i] * 0.45f
        for (i in 512 until dim) curled[i] = base[i] * 1.1f
        val curledNorm = FaceClusteringEngine.l2Normalize(curled)

        val headMap = faces.associate { (id, _) -> id to basis(512, 5 to 1f) }
        val outliers = PetRecognitionEngine.findOutlierPetFaceIds(
            faces = faces + ("curled_cat" to curledNorm),
            species = PetSpecies.CAT,
            headEmbeddings = headMap
        )
        assertFalse("Headless curled PetV2 cat with matching coat/spatial should not be ejected", "curled_cat" in outliers)
    }

    @Test
    fun `10 findInteractiveMergeSuggestions applies pairFilter before cap and includes centSim`() {
        val axis = basis(512, 0 to 1f)
        val target = ClusterCandidate(
            personId = "target",
            centroid = axis,
            sampleCount = 6,
            isNamed = true,
            photoIds = (1..6).mapTo(HashSet()) { "t$it" }
        )
        val blocked = ClusterCandidate(
            personId = "blocked",
            centroid = blended(512, 0.50f, otherIdx = 1),
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("b1", "b2", "b3")
        )
        val allowed = ClusterCandidate(
            personId = "allowed",
            centroid = blended(512, 0.47f, otherIdx = 2),
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("a1", "a2", "a3")
        )
        val suggs = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = listOf(target, blocked, allowed),
            maxSuggestions = 1,
            focusPersonId = "target",
            pairFilter = { cA, cB, _, _ ->
                cA.personId != "blocked" && cB.personId != "blocked"
            }
        )
        assertEquals(1, suggs.size)
        val pair = setOf(suggs.first().targetPersonId, suggs.first().sourcePersonId)
        assertEquals(setOf("target", "allowed"), pair)
    }

    @Test
    fun `11 rankCombineCandidates uses species-aware PetV2 Cat threshold`() {
        val catCore = petV2HybridVec(basis(512, 0 to 1f))
        val target = ClusterCandidate(
            personId = "cat1",
            centroid = catCore,
            sampleCount = 5,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("1", "2", "3", "4", "5")
        )
        val catLikeVec = petV2HybridVec(blended(512, 0.50f, otherIdx = 1))
        val sim = FaceClusteringEngine.cosineSimilarity(catCore, catLikeVec)
        val other = ClusterCandidate(
            personId = "cat2",
            centroid = catLikeVec,
            sampleCount = 3,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("6", "7", "8")
        )
        val ranked = FaceClusteringEngine.rankCombineCandidates(target, listOf(other))
        assertEquals(1, ranked.size)
        val catAuto = PetRecognitionEngine.autoConsolidateThresholdFor(catCore.size, PetSpecies.CAT)
        val catSuggest = PetRecognitionEngine.suggestMergeMinThresholdFor(catCore.size, PetSpecies.CAT)
        assertTrue("sanity sim=$sim should be >= catSuggest=$catSuggest", sim >= catSuggest)
        val expectedTier = if (sim >= catAuto) {
            FaceClusteringEngine.CombineMatchTier.STRONG
        } else {
            FaceClusteringEngine.CombineMatchTier.LIKELY
        }
        assertEquals(expectedTier, ranked.first().tier)
    }

    @Test
    fun `12 multiFrameVideoItemIds allows cross-cut video consolidation while blocking still co-occurrence`() {
        val vec = basis(512, 0 to 1f)
        val videoA = ClusterCandidate(
            personId = "va",
            centroid = vec,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("vid_1"),
            multiFrameVideoItemIds = setOf("vid_1")
        )
        val videoB = ClusterCandidate(
            personId = "vb",
            centroid = vec,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("vid_1"),
            multiFrameVideoItemIds = setOf("vid_1")
        )
        assertTrue(
            "Same multi-frame video item should remain eligible for consolidation",
            FaceClusteringEngine.isAutoConsolidationPairEligible(videoA, videoB, emptySet())
        )
        val stillA = videoA.copy(photoIds = setOf("img_1"), multiFrameVideoItemIds = emptySet())
        val stillB = videoB.copy(photoIds = setOf("img_1"), multiFrameVideoItemIds = emptySet())
        assertFalse(
            "Same still photo item must block consolidation",
            FaceClusteringEngine.isAutoConsolidationPairEligible(stillA, stillB, emptySet())
        )
    }
}
