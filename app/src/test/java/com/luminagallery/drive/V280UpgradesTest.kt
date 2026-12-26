package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.DogProfileMetric
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceGazeScorer
import com.luminagallery.drive.data.repository.ai.PersonalLibraryCalibrator
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerEngine
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SparseKnnClusterIndex
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

class V280UpgradesTest {

    private fun unitVec(dim: Int, hotIdx: Int, noise: Float = 0f): FloatArray {
        val v = FloatArray(dim) { i -> if (i == hotIdx) 1f else noise }
        return FaceClusteringEngine.l2Normalize(v)
    }

    @Test
    fun `CURRENT_FACE_SCAN_REVISION is strictly even for SigLIP2 +1 parity`() {
        val src = File("src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt")
            .takeIf { it.isFile }
            ?: File("app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt")
        val match = Regex("CURRENT_FACE_SCAN_REVISION\\s*=\\s*(\\d+)").find(src.readText())
        assertNotNull("CURRENT_FACE_SCAN_REVISION constant missing", match)
        val rev = match!!.groupValues[1].toInt()
        assertTrue("Expected CURRENT_FACE_SCAN_REVISION >= 26, got $rev", rev >= 26)
        assertEquals("CURRENT_FACE_SCAN_REVISION MUST be even!", 0, rev % 2)
    }

    @Test
    fun `DogProfileMetric DMV2 header decoder rejects bad magic and accepts valid 512x128 payload`() {
        val dim = 512
        val rank = 128
        val bad = ByteArray(16 + (rank * dim + dim) * 4)
        assertNull(DogProfileMetric.decodeV2Model(bad))

        val buf = ByteBuffer.allocate(bad.size).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(0x32564D44) // "DMV2"
        buf.putInt(dim)
        buf.putInt(rank)
        buf.putInt(0)
        repeat(rank * dim + dim) { buf.putFloat(0.01f) }
        val decoded = DogProfileMetric.decodeV2Model(buf.array())
        assertNotNull(decoded)
        assertEquals(dim, decoded!!.dim)
        assertEquals(rank, decoded.rank)
    }

    @Test
    fun `SparseKnnClusterIndex INT8 exact shortlist achieves symmetric recall and alpha-QE smooths`() {
        val dim = 512
        val nodes = (0 until 40).map { i ->
            val v = if (i < 2) unitVec(dim, 0, if (i == 0) 0.00f else 0.01f)
            else unitVec(dim, (i % 60) + 1)
            FaceClusteringEngine.ClusterCandidate(
                personId = "p$i",
                entityKind = PersonClusterEntity.KIND_HUMAN,
                centroid = v,
                sampleCount = 2
            )
        }
        val idx = SparseKnnClusterIndex.buildIndex(nodes, topK = 8)
        assertTrue("Node 0 must find exact near-twin Node 1", idx.neighbors[0].contains(1))
        assertTrue("Node 1 must symmetrically find Node 0", idx.neighbors[1].contains(0))

        val base = unitVec(dim, 0)
        val expanded = SparseKnnClusterIndex.expandQueryEmbedding(
            base,
            listOf(FaceClusteringEngine.l2Normalize(FloatArray(dim) { if (it == 0) 0.9f else if (it == 1) 0.43f else 0f }) to 0.90f)
        )
        assertTrue(expanded[1] > 0.05f)
        assertTrue(abs(FaceClusteringEngine.computeInvNorm(expanded) - 1f) < 1e-3f)
    }

    @Test
    fun `60-day infant bridge succeeds with adult parent cannotLink but blocks youth sibling cannotLink`() {
        val dim = 512
        val day = 86_400_000L
        val baseEpoch = 1_700_000_000_000L
        val vec = unitVec(dim, 5)
        val inv = FaceClusteringEngine.computeInvNorm(vec)
        val babyA = FaceClusteringEngine.ClusterCandidate(
            personId = "babyA", entityKind = PersonClusterEntity.KIND_HUMAN,
            centroid = vec, sampleCount = 3,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = baseEpoch, maxPhotoEpochMs = baseEpoch + 5 * day,
            cannotLinkPersonIds = setOf("mom", "dad")
        )
        val babyB = FaceClusteringEngine.ClusterCandidate(
            personId = "babyB", entityKind = PersonClusterEntity.KIND_HUMAN,
            centroid = vec, sampleCount = 3,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = baseEpoch + 35 * day, maxPhotoEpochMs = baseEpoch + 40 * day,
            cannotLinkPersonIds = setOf("mom")
        )
        assertTrue(
            "Adult parent cannotLink must NOT block 60-day infant bridge!",
            FaceClusteringEngine.isAutoConsolidationPairEligible(babyA, babyB, emptySet(), youthPersonIds = setOf("twin"))
        )
        val babyWithTwin = babyB.copy(cannotLinkPersonIds = setOf("mom", "twin"))
        assertFalse(
            "Sibling youth cannotLink MUST block 60-day infant bridge!",
            FaceClusteringEngine.isAutoConsolidationPairEligible(babyA, babyWithTwin, emptySet(), youthPersonIds = setOf("twin"))
        )
    }

    @Test
    fun `retroactive negative feedback detaches unconfirmed lookalikes while protecting confirmed faces`() {
        val pos = unitVec(512, 0)
        val neg = unitVec(512, 1)
        val faces = listOf(
            Triple("f_real", unitVec(512, 0, 0.001f), false),
            Triple("f_lookalike", unitVec(512, 1, 0.001f), false),
            Triple("f_confirmed_keep", unitVec(512, 1, 0.001f), true)
        )
        val detached = FaceClusteringEngine.findNegativeFeedbackOutlierFaceIds(pos, listOf(neg), faces)
        assertEquals(listOf("f_lookalike"), detached)
    }

    @Test
    fun `PersonalLibraryCalibrator role offset requires 5 corrections and stays bounded within 0_55`() {
        assertEquals(0f, PersonalLibraryCalibrator.computePersonalRoleLogitOffset(2, 1), 1e-6f)
        val high = PersonalLibraryCalibrator.computePersonalRoleLogitOffset(50, 0)
        val low = PersonalLibraryCalibrator.computePersonalRoleLogitOffset(0, 50)
        assertTrue("Expected positive offset in (0, 0.55], got $high", high in 0.1f..0.55f)
        assertTrue("Expected negative offset in [-0.55, 0), got $low", low in -0.55f..-0.1f)
    }

    @Test
    fun `QwenRoleReasonerCore dual-polarity Platt balances biased answers and honors seedStd gate`() {
        val balanced = QwenRoleReasonerCore.combineDualPolarityPlatt(pV1 = 0.80f, pV4b = 0.25f)
        assertTrue("Expected balanced probability in (0.25, 0.75), got $balanced", balanced in 0.25f..0.75f)
        val gateUncertainStd = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = true, isPosedGroup = false, isDistantBystander = false,
            relW = 0.06f, aiSaliency = 0.60f, aiDepth = 0.50f, sharpness = 12f,
            matchedPersonHeight = 0.30f, hasNoFg = false, posterCue = false,
            setTransformerProb = 0.96f, seedStd = 1.25f
        )
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, gateUncertainStd)
        val gatePosterB = QwenRoleReasonerCore.classifyFaceGate(
            beforePrimary = false, isPosedGroup = false, isDistantBystander = false,
            relW = 0.08f, aiSaliency = 0.40f, aiDepth = 0.40f, sharpness = 14f,
            matchedPersonHeight = 0.30f, hasNoFg = false, posterCue = false,
            setTransformerProb = 0.01f, seedStd = 0.10f, scenePrintedDepictionProb = 0.45f
        )
        assertEquals(QwenRoleReasonerCore.VlmFaceGate.UNCERTAIN, gatePosterB)
    }

    @Test
    fun `QwenRoleReasonerEngine prefers 4B tier only on 12GB+ RAM devices with both files`() {
        assertFalse(QwenRoleReasonerCore.shouldPrefer4BTier(8_000_000_000L, true, true))
        assertFalse(QwenRoleReasonerCore.shouldPrefer4BTier(12_000_000_000L, true, false))
        assertTrue(QwenRoleReasonerCore.shouldPrefer4BTier(12_000_000_000L, true, true))
    }

    @Test
    fun `SemanticSegmentationEngine splits vertically stacked cuddling pets and slices sub-masks`() {
        val mw = 16
        val mh = 24
        val mask = FloatArray(mw * mh)
        for (y in 0 until mh) {
            val valRow = if (y in 2..8 || y in 15..21) 0.95f else 0.05f
            for (x in 2 until 14) mask[y * mw + x] = valRow
        }
        val tallBox = PersonMemoryEngine.FaceBox(0.20f, 0.10f, 0.50f, 0.80f)
        val split = SemanticSegmentationEngine.detectMergedTwoLobePetSplit(mask, mw, mh, tallBox)
        assertNotNull("Expected vertical two-lobe cuddling split", split)
        val subA = SemanticSegmentationEngine.sliceSubMaskForBox(mask, mw, mh, tallBox, split!!.first)
        assertNotNull(subA)
        assertTrue(subA!!.any { it >= 0.90f })
    }

    @Test
    fun `SceneRoleSetTransformer suppresses crowd contact boost and 3D-protruding poster veto`() {
        val base = 0.50f
        val normalContact = SceneRoleSetTransformer.applyContextPriorShift(
            base, 0f, 0, inDominantContactComponent = true, isDenseCrowdScene = false
        )
        val crowdContact = SceneRoleSetTransformer.applyContextPriorShift(
            base, 0f, 0, inDominantContactComponent = true, isDenseCrowdScene = true
        )
        assertTrue("Dense crowd must suppress +0.35 contact boost!", crowdContact < normalContact)
        assertEquals(base, crowdContact, 1e-4f)

        val flatPoster = SceneRoleSetTransformer.applyContextPriorShift(
            0.70f, 0f, 0, scenePrintedDepictionProb = 0.75f, hasLive3DFaceDepth = false
        )
        val live3D = SceneRoleSetTransformer.applyContextPriorShift(
            0.70f, 0f, 0, scenePrintedDepictionProb = 0.75f, hasLive3DFaceDepth = true
        )
        assertTrue("Flat poster must be suppressed < 0.30, got $flatPoster", flatPoster < 0.30f)
        assertTrue("3D protruding face must resist poster penalty, got $live3D", live3D >= 0.65f)
    }

    @Test
    fun `FaceGazeScorer reciprocal gaze ignores single peer looking away while keeping NaN compat`() {
        val left = FaceClusteringEngine.FaceSalienceInput(
            index = 0, box = PersonMemoryEngine.FaceBox(0.15f, 0.30f, 0.25f, 0.45f),
            inForegroundDepthPlane = true, cameraGazeYawDeg = -30f
        )
        val rightLookingAway = FaceClusteringEngine.FaceSalienceInput(
            index = 1, box = PersonMemoryEngine.FaceBox(0.65f, 0.30f, 0.75f, 0.45f),
            inForegroundDepthPlane = true, cameraGazeYawDeg = -30f
        )
        val rightReciprocal = rightLookingAway.copy(cameraGazeYawDeg = +30f)
        val scoreAway = FaceGazeScorer.computeMutualOrFocalGazeScore(0, left.box, -30f, 0.9f, listOf(left, rightLookingAway))
        val scoreRecip = FaceGazeScorer.computeMutualOrFocalGazeScore(0, left.box, -30f, 0.9f, listOf(left, rightReciprocal))
        assertEquals(0f, scoreAway, 1e-4f)
        assertTrue("Reciprocal pair must score >= 0.75, got $scoreRecip", scoreRecip >= 0.75f)
    }

    @Test
    fun `SRS5 binary loads and matches Python parity fixture if exported`() {
        val fixtureFile = File("build/eval/srs5_parity_fixture.json").takeIf { it.isFile }
            ?: File("../build/eval/srs5_parity_fixture.json").takeIf { it.isFile }
            ?: return
        val stream = SceneRoleSetTransformer::class.java
            .getResourceAsStream("/lumina/scene_role_set_transformer_v5.bin") ?: return
        val w = SceneRoleSetTransformer.decodeWeights(stream.use { it.readBytes() })!!
        assertEquals(SceneRoleSetTransformer.MAGIC_SRS5, w.magic)
        val doc = kotlinx.serialization.json.Json.parseToJsonElement(fixtureFile.readText()) as kotlinx.serialization.json.JsonObject
        val xFaceRows = doc["X_face"] as kotlinx.serialization.json.JsonArray
        val xSceneRow = doc["X_scene"] as kotlinx.serialization.json.JsonArray
        val eEdgeRows = doc["E_edge"] as kotlinx.serialization.json.JsonArray
        val expected = (doc["logits"] as kotlinx.serialization.json.JsonArray).map {
            (it as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
        }
        val n = expected.size
        val xf = FloatArray(xFaceRows.size * w.dFace)
        for (r in xFaceRows.indices) {
            val row = xFaceRows[r] as kotlinx.serialization.json.JsonArray
            for (c in 0 until w.dFace) xf[r * w.dFace + c] = (row[c] as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
        }
        val xs = FloatArray(w.dScene) { c -> (xSceneRow[c] as kotlinx.serialization.json.JsonPrimitive).content.toFloat() }
        val ee = FloatArray(n * n * w.dEdge)
        for (i in 0 until n) {
            val ri = eEdgeRows[i] as kotlinx.serialization.json.JsonArray
            for (j in 0 until n) {
                val cell = ri[j] as kotlinx.serialization.json.JsonArray
                for (d in 0 until w.dEdge) ee[(i * n + j) * w.dEdge + d] = (cell[d] as kotlinx.serialization.json.JsonPrimitive).content.toFloat()
            }
        }
        val (actual, stds) = SceneRoleSetTransformer.forwardEnsembleLogitsAndStd(w, xf, xs, ee, n)
        for (i in 0 until n) {
            assertTrue("SRS5 logit[$i] mismatch: expected=${expected[i]} actual=${actual[i]}", abs(expected[i] - actual[i]) < 2e-3f)
            assertTrue("SRS5 std[$i] must be finite and >= 0", stds[i].isFinite() && stds[i] >= 0f)
        }
    }
}
