package com.luminagallery.drive

import com.luminagallery.drive.data.local.dao.ClusterFaceRow
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class V293AspectAndMemberMatchingTest {

    private fun unitVec(components: Map<Int, Float>, dim: Int = 512): FloatArray {
        val out = FloatArray(dim)
        var normSq = 0f
        for ((idx, v) in components) {
            out[idx] = v
            normSq += v * v
        }
        val inv = if (normSq > 0f) 1f / sqrt(normSq) else 0f
        for (i in out.indices) out[i] *= inv
        return out
    }

    /** Creates a unit vector in R^512 with exact cosine similarity `sim` to `base` along orthogonal axis `orthoIdx`. */
    private fun vecWithCosine(base: FloatArray, sim: Float, orthoIdx: Int): FloatArray {
        val clamped = sim.coerceIn(-1f, 1f)
        val orthoScale = sqrt((1f - clamped * clamped).coerceAtLeast(0f))
        val out = FloatArray(base.size)
        for (i in base.indices) out[i] = base[i] * clamped
        out[orthoIdx] += orthoScale
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun frontalLandmarks(left: Float, top: Float, right: Float, bottom: Float): Array<Point2D> {
        val w = right - left
        val h = bottom - top
        return arrayOf(
            Point2D(left + w * 0.30f, top + h * 0.36f), // left eye
            Point2D(left + w * 0.70f, top + h * 0.36f), // right eye
            Point2D(left + w * 0.50f, top + h * 0.56f), // nose
            Point2D(left + w * 0.50f, top + h * 0.76f)  // mouth
        )
    }

    @Test
    fun gate1AspectInvariantPassesWide16x9RiverWallWomanAndBlocksTinyDistantFace() {
        // Exact geometry from case1_river.jpg trace: 42x54 at 1920x1080 (relW = 0.0219 < 0.022)
        val left = 1071f
        val top = 434f
        val right = 1113f
        val bottom = 488f
        val lm = frontalLandmarks(left, top, right, bottom)

        val strictDefault = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = left, bboxTop = top, bboxRight = right, bboxBottom = bottom,
            imageWidthPx = 1920f, imageHeightPx = 1080f,
            eulerY = -2.8f, eulerX = -1.0f,
            eyeA = lm[0], eyeB = lm[1], nose = lm[2], mouth = lm[3],
            hasClassification = true, minFacePx = 24f, isGroupPhoto = true,
            minRelSizeOverride = 0.022f,
            useAspectInvariantMinRel = false
        )
        assertFalse("Width-only floor drops 42x54 at 1920x1080", strictDefault)

        val invariantWide = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = left, bboxTop = top, bboxRight = right, bboxBottom = bottom,
            imageWidthPx = 1920f, imageHeightPx = 1080f,
            eulerY = -2.8f, eulerX = -1.0f,
            eyeA = lm[0], eyeB = lm[1], nose = lm[2], mouth = lm[3],
            hasClassification = true, minFacePx = 24f, isGroupPhoto = true,
            minRelSizeOverride = 0.022f,
            useAspectInvariantMinRel = true
        )
        assertTrue("Area-equivalent floor accepts 42x54 at 1920x1080", invariantWide)

        // Distant crowd face (20x25 at 1920x1080) MUST stay blocked even with aspect invariance.
        val tinyLm = frontalLandmarks(500f, 500f, 520f, 525f)
        val tinyBlocked = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 500f, bboxTop = 500f, bboxRight = 520f, bboxBottom = 525f,
            imageWidthPx = 1920f, imageHeightPx = 1080f,
            eulerY = 0f, eulerX = 0f,
            eyeA = tinyLm[0], eyeB = tinyLm[1], nose = tinyLm[2], mouth = tinyLm[3],
            hasClassification = true, minFacePx = 18f, isGroupPhoto = true,
            minRelSizeOverride = 0.022f,
            useAspectInvariantMinRel = true
        )
        assertFalse("Tiny 20x25 distant face must stay blocked", tinyBlocked)

        // Portrait 1080x1920 is unaffected (ratio 1080/1920 < 1.35).
        val pLm = frontalLandmarks(500f, 500f, 523f, 530f) // relW = 23/1080 = 0.0213 < 0.022
        val portraitNoChange = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 500f, bboxTop = 500f, bboxRight = 523f, bboxBottom = 530f,
            imageWidthPx = 1080f, imageHeightPx = 1920f,
            eulerY = 0f, eulerX = 0f,
            eyeA = pLm[0], eyeB = pLm[1], nose = pLm[2], mouth = pLm[3],
            hasClassification = true, minFacePx = 20f, isGroupPhoto = true,
            minRelSizeOverride = 0.022f,
            useAspectInvariantMinRel = true
        )
        assertFalse("Portrait photo width floor must remain unchanged", portraitNoChange)
    }

    @Test
    fun sideProfileRecoverySupportsAspectInvariantWideFrame() {
        val left = 1071f
        val top = 434f
        val right = 1113f
        val bottom = 488f
        val lm = frontalLandmarks(left, top, right, bottom)
        val withoutInv = FaceClusteringEngine.isSideProfileRecoveryValid(
            bboxLeft = left, bboxTop = top, bboxRight = right, bboxBottom = bottom,
            imageWidthPx = 1920f, imageHeightPx = 1080f,
            eulerY = 44f, eulerX = 2f,
            eyeA = lm[0], eyeB = lm[1], nose = lm[2], mouth = lm[3],
            minFacePx = 24f, minRelSizeOverride = 0.022f,
            useAspectInvariantMinRel = false
        )
        val withInv = FaceClusteringEngine.isSideProfileRecoveryValid(
            bboxLeft = left, bboxTop = top, bboxRight = right, bboxBottom = bottom,
            imageWidthPx = 1920f, imageHeightPx = 1080f,
            eulerY = 44f, eulerX = 2f,
            eyeA = lm[0], eyeB = lm[1], nose = lm[2], mouth = lm[3],
            minFacePx = 24f, minRelSizeOverride = 0.022f,
            useAspectInvariantMinRel = true
        )
        assertFalse(withoutInv)
        assertTrue(withInv)
    }

    @Test
    fun sparseSceneBackgroundMemoryRescuesTreeClimberButBlocksCrowdsAndTinyArtifacts() {
        val lm = frontalLandmarks(415f, 559f, 430f, 584f)
        // Exact geometry from case2_tree.jpg trace: 15x25 at 920x1229, yaw=-53.5, scrfd=0.62, yolo=0.80, pH=0.18
        assertTrue(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 415f, bboxTop = 559f, bboxRight = 430f, bboxBottom = 584f,
                imageWidthPx = 920f, imageHeightPx = 1229f,
                eulerY = -53.5f, eulerX = 0f,
                eyeA = lm[0], eyeB = lm[1],
                scrfdConfidence = 0.62f, landmarkCount = 4,
                yoloPersonScore = 0.80f, matchedPersonHeight = 0.18f,
                preGateScenePersonCount = 2, totalCandidateCount = 2
            )
        )
        // Crowd scene blocked
        assertFalse(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 415f, bboxTop = 559f, bboxRight = 430f, bboxBottom = 584f,
                imageWidthPx = 920f, imageHeightPx = 1229f,
                eulerY = -53.5f, eulerX = 0f,
                eyeA = lm[0], eyeB = lm[1],
                scrfdConfidence = 0.62f, landmarkCount = 4,
                yoloPersonScore = 0.80f, matchedPersonHeight = 0.18f,
                preGateScenePersonCount = 8, totalCandidateCount = 4
            )
        )
        // Low YOLO blocked
        assertFalse(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 415f, bboxTop = 559f, bboxRight = 430f, bboxBottom = 584f,
                imageWidthPx = 920f, imageHeightPx = 1229f,
                eulerY = -53.5f, eulerX = 0f,
                eyeA = lm[0], eyeB = lm[1],
                scrfdConfidence = 0.62f, landmarkCount = 4,
                yoloPersonScore = 0.40f, matchedPersonHeight = 0.18f,
                preGateScenePersonCount = 2, totalCandidateCount = 2
            )
        )
        // Tiny 10x12 artifact blocked
        val tinyLm = frontalLandmarks(415f, 559f, 425f, 571f)
        assertFalse(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 415f, bboxTop = 559f, bboxRight = 425f, bboxBottom = 571f,
                imageWidthPx = 920f, imageHeightPx = 1229f,
                eulerY = -10f, eulerX = 0f,
                eyeA = tinyLm[0], eyeB = tinyLm[1],
                scrfdConfidence = 0.80f, landmarkCount = 4,
                yoloPersonScore = 0.85f, matchedPersonHeight = 0.25f,
                preGateScenePersonCount = 2, totalCandidateCount = 2
            )
        )
    }

    @Test
    fun borderlineMemberMatchingSurfacesSideProfileAndEnforcesCoreSanityAndNegatives() {
        val core = unitVec(mapOf(0 to 1f))
        // Side-profile query: cosine to frontal centroid = 0.35 (below 0.37 bystander floor)
        val queryProfile = vecWithCosine(core, 0.35f, orthoIdx = 1)
        // One side-profile member photo inside the 10-photo cluster shares axis 1 with query (cos = 0.56!)
        val memberProfile = unitVec(mapOf(0 to 0.35f, 1 to 0.26f, 2 to 0.0f)).let {
            // Craft exact 0.56 cosine to queryProfile while staying plausible to core
            val q = queryProfile
            val alpha = 0.56f
            val ortho = unitVec(mapOf(2 to 1f))
            FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                q[i] * alpha + ortho[i] * sqrt(1f - alpha * alpha)
            })
        }
        val target = ClusterCandidate(
            personId = "dad",
            centroid = core,
            sampleCount = 10,
            isNamed = false,
            photoIds = setOf("p1", "p2", "p3"),
            memberReviewEmbeddings = listOf(core, memberProfile)
        )
        val queryFace = RetroactiveFaceCandidate(
            faceId = "tree_bg1",
            itemId = "tree_photo",
            sourcePersonId = "",
            embedding = queryProfile,
            qualityScore = 0.35f,
            ageBand = FaceAgeBand.STANDARD
        )

        val surfaced = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = target,
            allClusters = listOf(target),
            candidateFaces = listOf(queryFace)
        )
        assertEquals("Per-photo side-profile member must surface query in review", 1, surfaced.size)
        assertTrue(surfaced[0].rawVisualSimilarity >= 0.55f)

        // Anti-poisoning: unrelated stranger (centroidSim = 0.12) matching one noisy member at 0.48 stays blocked
        val strangerQuery = vecWithCosine(core, 0.12f, orthoIdx = 3)
        val noisyMember = vecWithCosine(strangerQuery, 0.48f, orthoIdx = 4)
        val targetNoisy = target.copy(memberReviewEmbeddings = listOf(core, noisyMember))
        val strangerFace = queryFace.copy(faceId = "stranger_bg", itemId = "stranger_img", embedding = strangerQuery)
        val blockedStranger = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = targetNoisy,
            allClusters = listOf(targetNoisy),
            candidateFaces = listOf(strangerFace)
        )
        assertTrue("Stranger with centroidSim=0.12 must be blocked", blockedStranger.isEmpty())

        // Negative prototype hard veto still blocks even with strong member match
        val targetVetoed = target.copy(negativePrototypes = listOf(queryProfile))
        val vetoed = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = targetVetoed,
            allClusters = listOf(targetVetoed),
            candidateFaces = listOf(queryFace)
        )
        assertTrue("Hard-negative prototype must veto even with member match", vetoed.isEmpty())
    }

    @Test
    fun borderlineCompanionBoostSurfacesBackgroundSightingWithRecurringCompanion() {
        val core = unitVec(mapOf(0 to 1f))
        val query = vecWithCosine(core, 0.36f, orthoIdx = 1)
        val target = ClusterCandidate(
            personId = "dad",
            centroid = core,
            sampleCount = 10,
            isNamed = false,
            photoIds = setOf("p1", "p2"),
            companionAdultCounts = mapOf("mom" to 3)
        )
        val withMom = RetroactiveFaceCandidate(
            faceId = "tree_bg1",
            itemId = "tree_photo",
            sourcePersonId = "",
            embedding = query,
            qualityScore = 0.35f,
            ageBand = FaceAgeBand.STANDARD,
            coOccurringAdultIds = setOf("mom")
        )
        val withoutMom = withMom.copy(coOccurringAdultIds = emptySet())

        val surfaced = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = target,
            allClusters = listOf(target),
            candidateFaces = listOf(withMom)
        )
        assertEquals("Recurring companion must surface 0.36 background sighting", 1, surfaced.size)

        val blockedAlone = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = target,
            allClusters = listOf(target),
            candidateFaces = listOf(withoutMom)
        )
        assertTrue("Without companion or member match, 0.36 background sighting stays below 0.37 floor", blockedAlone.isEmpty())
    }

    @Test
    fun rankCandidateClustersForFaceUsesMemberReviewEmbeddings() {
        val coreA = unitVec(mapOf(0 to 1f))
        val coreB = unitVec(mapOf(5 to 1f))
        val query = vecWithCosine(coreA, 0.41f, orthoIdx = 6)
        val sideMemberB = vecWithCosine(query, 0.58f, orthoIdx = 7)

        val clusterA = ClusterCandidate(personId = "a", centroid = coreA, sampleCount = 5)
        val clusterB = ClusterCandidate(
            personId = "b",
            centroid = coreB,
            sampleCount = 10,
            memberReviewEmbeddings = listOf(sideMemberB)
        )
        val ranked = FaceClusteringEngine.rankCandidateClustersForFace(
            embedding = query,
            candidates = listOf(clusterA, clusterB),
            limit = 2,
            sourceEntityKind = "HUMAN"
        )
        assertEquals("b", ranked.first().personId)
        assertTrue(ranked.first().similarity > 0.57f)
    }

    @Test
    fun selectDiverseMemberFaceIdsIncludesSideProfilesForTenPhotoCluster() {
        val bytes = 512 * Float.SIZE_BYTES
        val rows = (0 until 8).map { i ->
            ClusterFaceRow(
                faceId = "front_$i",
                itemId = "item_$i",
                personId = "dad",
                qualityScore = 0.85f - i * 0.02f,
                photoEpochMs = 1_700_000_000_000L + i * 86_400_000L,
                ageBand = "STANDARD",
                embeddingSize = bytes,
                isNoDrift = false,
                isUserConfirmed = false
            )
        } + listOf(
            ClusterFaceRow(
                faceId = "profile_8",
                itemId = "item_8",
                personId = "dad",
                qualityScore = 0.38f,
                photoEpochMs = 1_700_000_000_000L + 9 * 86_400_000L,
                ageBand = "STANDARD",
                embeddingSize = bytes,
                isNoDrift = true,
                isUserConfirmed = false
            ),
            ClusterFaceRow(
                faceId = "profile_9",
                itemId = "item_9",
                personId = "dad",
                qualityScore = 0.32f,
                photoEpochMs = 1_700_000_000_000L + 10 * 86_400_000L,
                ageBand = "STANDARD",
                embeddingSize = bytes,
                isNoDrift = true,
                isUserConfirmed = false
            )
        )
        val picked = SmartRecognitionManager.selectDiverseMemberFaceIds(rows, bytes, "STANDARD", maxCount = 12)
        assertEquals(10, picked.size)
        assertTrue("profile_8 must be kept", "profile_8" in picked)
        assertTrue("profile_9 must be kept", "profile_9" in picked)
    }
}
