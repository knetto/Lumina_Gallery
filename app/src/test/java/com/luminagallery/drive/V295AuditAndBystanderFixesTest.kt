package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.CloudPersonFaceAnchor
import com.luminagallery.drive.data.repository.CloudProfileSnapshot
import com.luminagallery.drive.data.repository.CloudProfileSyncManager
import com.luminagallery.drive.data.repository.CloudRejectedPersonPair
import com.luminagallery.drive.data.repository.CloudSavedPerson
import com.luminagallery.drive.data.repository.StoryCurator
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.BodyPoseOrientationScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonalLibraryCalibrator
import com.luminagallery.drive.data.repository.ai.PetFaceAlignmentEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SocialCoOccurrenceGraph
import com.luminagallery.drive.data.repository.ai.SparseKnnClusterIndex
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.model.StoryKind
import com.luminagallery.drive.domain.model.StoryPersonInput
import com.luminagallery.drive.ui.screens.people.PeopleReviewDeckEngine
import com.luminagallery.drive.ui.screens.people.PeopleReviewDeckItem
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Comprehensive regression test suite verifying the v2.9.5 merged audit fixes and the
 * Europa-Park scenic-landmark walking-away crowd & phone-at-ear bystander fix.
 */
class V295AuditAndBystanderFixesTest {

    private fun unitVec(dim: Int, hotIdx: Int, extraIdx: Int = -1, extraWeight: Float = 0f): FloatArray {
        val v = FloatArray(dim)
        v[hotIdx] = 1f
        if (extraIdx in 0 until dim) v[extraIdx] = extraWeight
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun denseDistributedVec(dim: Int, seed: Int): FloatArray {
        val v = FloatArray(dim)
        var s = seed * 2654435761L + 1013904223L
        for (i in 0 until dim) {
            s = s * 6364136223846793005L + 1442695040888963407L
            val bits = ((s ushr 33) and 0xFFFFL).toFloat() / 32768f - 1f
            v[i] = bits
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun mixUnit(a: FloatArray, b: FloatArray, wA: Float, wB: Float): FloatArray {
        val out = FloatArray(a.size) { i -> a[i] * wA + b[i] * wB }
        return FaceClusteringEngine.l2Normalize(out)
    }

    // -------------------------------------------------------------------------
    // 1. Scenic landmark walking-away crowd & phone-at-ear bystander fix
    // -------------------------------------------------------------------------

    @Test
    fun `phone-at-ear affordance flags bystander on phone call while sparing mirror selfie and camera-looking pose`() {
        val faceBox = PersonMemoryEngine.FaceBox(0.68f, 0.50f, 0.79f, 0.59f)
        val personBox = PersonMemoryEngine.FaceBox(0.63f, 0.49f, 0.85f, 0.75f)
        val phoneAtCheek = SemanticSegmentationEngine.AffordanceObject(
            cocoClassId = 67,
            label = "cell phone",
            score = 0.62f,
            box = PersonMemoryEngine.FaceBox(0.69f, 0.53f, 0.73f, 0.58f)
        )

        // Side-profile bystander holding phone to ear while NOT looking at camera -> flagged
        val resBystander = SemanticSegmentationEngine.computePersonObjectAffordances(
            faceBoxes = listOf(faceBox),
            matchedPersonBoxes = listOf(personBox),
            affordanceObjects = listOf(phoneAtCheek),
            petBoxes = emptyList(),
            eulerXs = floatArrayOf(0f),
            gazePitches = floatArrayOf(Float.NaN),
            isMirrorScene = false,
            absEulerYs = floatArrayOf(48f),
            cameraEyeContacts = floatArrayOf(0.05f)
        )
        assertTrue("Expected holdingPhoneAtEar=true on side-profile phone call", resBystander[0].holdingPhoneAtEar)
        assertTrue("Expected holdingPhoneDisengaged=true on phone call", resBystander[0].holdingPhoneDisengaged)

        // Mirror selfie MUST NEVER be flagged as phone-disengaged
        val resMirror = SemanticSegmentationEngine.computePersonObjectAffordances(
            faceBoxes = listOf(faceBox),
            matchedPersonBoxes = listOf(personBox),
            affordanceObjects = listOf(phoneAtCheek),
            petBoxes = emptyList(),
            eulerXs = floatArrayOf(0f),
            gazePitches = floatArrayOf(Float.NaN),
            isMirrorScene = true,
            absEulerYs = floatArrayOf(48f),
            cameraEyeContacts = floatArrayOf(0.05f)
        )
        assertFalse("Mirror selfie must not be flagged", resMirror[0].holdingPhoneAtEar)
        assertFalse("Mirror selfie must not be disengaged", resMirror[0].holdingPhoneDisengaged)

        // Frontal person looking directly into camera with phone nearby -> NOT flagged
        val resLooking = SemanticSegmentationEngine.computePersonObjectAffordances(
            faceBoxes = listOf(faceBox),
            matchedPersonBoxes = listOf(personBox),
            affordanceObjects = listOf(phoneAtCheek),
            petBoxes = emptyList(),
            eulerXs = floatArrayOf(0f),
            gazePitches = floatArrayOf(0f),
            isMirrorScene = false,
            absEulerYs = floatArrayOf(6f),
            cameraEyeContacts = floatArrayOf(0.85f)
        )
        assertFalse("Frontal camera-looking person must not be flagged as phone-at-ear bystander", resLooking[0].holdingPhoneAtEar)
    }

    @Test
    fun `walking-away scenic landmark crowd with zero camera-facing subjects demotes averted passersby while keeping posed portraits`() {
        // Exact Europa-Park archway geometry: 9+ scene people walking through a wooden arch,
        // 3 detected faces (left cap guy profile, center boy walking away, right man on phone),
        // ZERO camera-looking faces!
        val leftCapGuy = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.18f, 0.50f, 0.27f, 0.58f),
            absEulerY = 58f,
            cameraEyeContactScore = 0.05f,
            aiSubjectSaliency = 0.28f,
            aiDepthScore = 0.70f,
            matchedPersonHeight = 0.30f,
            torsoEngagementScore = 0.30f,
            scenePersonCount = 9,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val centerBoy = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.46f, 0.54f, 0.51f, 0.59f),
            absEulerY = 52f,
            cameraEyeContactScore = 0.08f,
            aiSubjectSaliency = 0.20f,
            aiDepthScore = 0.45f,
            matchedPersonHeight = 0.20f,
            torsoEngagementScore = 0.25f,
            scenePersonCount = 9,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val rightPhoneMan = FaceClusteringEngine.FaceSalienceInput(
            index = 2,
            box = PersonMemoryEngine.FaceBox(0.69f, 0.51f, 0.78f, 0.59f),
            absEulerY = 46f,
            cameraEyeContactScore = 0.06f,
            aiSubjectSaliency = 0.65f,
            aiDepthScore = 0.78f,
            matchedPersonHeight = 0.34f,
            torsoEngagementScore = 0.32f,
            scenePersonCount = 9,
            isLandmarkOrScenicNonPortraitScene = true,
            soloDownwardDisengaged = true
        )
        val detailedCrowd = FaceClusteringEngine.classifyFaceSalienceDetailed(
            faces = listOf(leftCapGuy, centerBoy, rightPhoneMan)
        )
        for (i in 0..2) {
            assertEquals(
                "Face $i in walking-away landmark crowd with zero camera-looking subjects must be BACKGROUND_PASSERBY",
                FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
                detailedCrowd[i]?.tier
            )
        }

        // Positive control 1: Posed couple in front of the exact same landmark (looking at camera!) MUST stay PRIMARY!
        val posedA = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.32f, 0.46f, 0.43f, 0.58f),
            absEulerY = 8f,
            cameraEyeContactScore = 0.88f,
            aiSubjectSaliency = 0.86f,
            aiDepthScore = 0.85f,
            matchedPersonHeight = 0.45f,
            torsoEngagementScore = 0.90f,
            scenePersonCount = 9,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val posedB = FaceClusteringEngine.FaceSalienceInput(
            index = 1,
            box = PersonMemoryEngine.FaceBox(0.49f, 0.47f, 0.60f, 0.59f),
            absEulerY = 10f,
            cameraEyeContactScore = 0.84f,
            aiSubjectSaliency = 0.88f,
            aiDepthScore = 0.86f,
            matchedPersonHeight = 0.44f,
            torsoEngagementScore = 0.88f,
            scenePersonCount = 9,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val detailedPosed = FaceClusteringEngine.classifyFaceSalienceDetailed(
            faces = listOf(posedA, posedB)
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, detailedPosed[0]?.tier)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, detailedPosed[1]?.tier)

        // Positive control 2: Single artistic side-profile portrait (only 1 person in scene, no walking queue!) MUST stay PRIMARY!
        val soloArtProfile = FaceClusteringEngine.FaceSalienceInput(
            index = 0,
            box = PersonMemoryEngine.FaceBox(0.40f, 0.32f, 0.56f, 0.52f),
            absEulerY = 58f,
            cameraEyeContactScore = 0.05f,
            aiSubjectSaliency = 0.92f,
            aiDepthScore = 0.85f,
            matchedPersonHeight = 0.55f,
            torsoEngagementScore = 0.55f,
            scenePersonCount = 1,
            isLandmarkOrScenicNonPortraitScene = false
        )
        val detailedSolo = FaceClusteringEngine.classifyFaceSalienceDetailed(
            faces = listOf(soloArtProfile)
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, detailedSolo[0]?.tier)
    }

    // -------------------------------------------------------------------------
    // 2. MoveNet inward lean, SRS5 NaN resilience, Qwen RAM threshold
    // -------------------------------------------------------------------------

    @Test
    fun `MoveNet computeLimbContactAndLeanPairs detects close couple leaning inward`() {
        val poseLeft = BodyPoseOrientationScorer.BodyPosePrediction(
            signedShoulderSpan = 1.4f,
            shoulderConfidence = 0.8f,
            torsoEngagementScore = 0.9f,
            headLeanX = +0.35f // leaning right toward partner
        )
        val poseRight = BodyPoseOrientationScorer.BodyPosePrediction(
            signedShoulderSpan = 1.4f,
            shoulderConfidence = 0.8f,
            torsoEngagementScore = 0.9f,
            headLeanX = -0.35f // leaning left toward partner
        )
        // Adjacent faces only 0.14 apart (would have FAILED the old raw `(cxj - cxi) * lean` bug: 0.14 * 0.35 = 0.049 < 0.06!)
        val res = BodyPoseOrientationScorer.computeLimbContactAndLeanPairs(
            poses = mapOf(0 to poseLeft, 1 to poseRight),
            faceCentersX = mapOf(0 to 0.43f, 1 to 0.57f),
            faceDepths = mapOf(0 to 0.80f, 1 to 0.82f)
        )
        assertEquals("Left partner must count 1 inward lean", 1, res[0]?.inwardLeanPairCount)
        assertEquals("Right partner must count 1 inward lean", 1, res[1]?.inwardLeanPairCount)
    }

    @Test
    fun `SceneRoleSetTransformer sanitizes NaN and Inf inputs without poisoning attention`() {
        val stream = SceneRoleSetTransformer::class.java
            .getResourceAsStream("/lumina/scene_role_set_transformer_v5.bin") ?: return
        val weights = SceneRoleSetTransformer.decodeWeights(stream.use { it.readBytes() })!!
        val n = 2
        val xf = FloatArray(n * weights.dFace) { 0f }
        xf[0] = Float.NaN
        xf[1] = Float.POSITIVE_INFINITY
        val xs = FloatArray(weights.dScene) { 0f }
        xs[0] = Float.NEGATIVE_INFINITY
        val ee = FloatArray(n * n * weights.dEdge) { 0f }
        ee[0] = Float.NaN

        val (logits, stds) = SceneRoleSetTransformer.forwardEnsembleLogitsAndStd(weights, xf, xs, ee, n)
        for (i in 0 until n) {
            assertTrue("Logit[$i] must remain finite despite NaN input, got ${logits[i]}", logits[i].isFinite())
            assertTrue("Std[$i] must remain finite despite NaN input, got ${stds[i]}", stds[i].isFinite())
        }
    }

    @Test
    fun `QwenRoleReasonerCore requires 7_5GB+ total RAM and 2_2GB+ free RAM for 2-slot parallel server`() {
        assertEquals(1, QwenRoleReasonerCore.recommendedParallelSlots(6_000_000_000L, 4_000_000_000L, true))
        assertEquals(1, QwenRoleReasonerCore.recommendedParallelSlots(12_000_000_000L, 1_500_000_000L, true))
        assertEquals(2, QwenRoleReasonerCore.recommendedParallelSlots(12_000_000_000L, 4_000_000_000L, true))
    }

    // -------------------------------------------------------------------------
    // 3. Clustering, Calibration, Sparse SQ8, Outliers & Social Graph
    // -------------------------------------------------------------------------

    @Test
    fun `evaluateFaceAgainstCandidate populates requiredThreshold on near-miss so PersonalLibraryCalibrator rescue can fire`() {
        val dim = 512
        val baseA = unitVec(dim, 0)
        val orth = unitVec(dim, 1)
        // Exact cosine = 0.448 (strictly orthogonal basis -> guaranteed below 0.46 cluster threshold!)
        val candA = FaceClusteringEngine.ClusterCandidate(
            personId = "pA",
            entityKind = PersonClusterEntity.KIND_HUMAN,
            centroid = baseA,
            sampleCount = 8,
            isNamed = true
        )
        val probe = mixUnit(baseA, orth, 0.448f, sqrt(1f - 0.448f * 0.448f))
        val eval = FaceClusteringEngine.evaluateFaceAgainstCandidate(
            embedding = probe,
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            faceQuality = 0.85f,
            context = FaceClusteringEngine.PhotoMatchContext(),
            candidate = candA
        )
        assertFalse("Near-miss probe should not pass base eligibility", eval.eligible)
        assertTrue(
            "Near-miss CandidateEval MUST populate requiredThreshold > 0f (got ${eval.requiredThreshold})",
            eval.requiredThreshold > 0.35f
        )
    }

    @Test
    fun `SparseKnnClusterIndex dynamic SQ8 eliminates downward cosine quantization bias`() {
        val dim = 512
        val a = denseDistributedVec(dim, 101)
        val b = mixUnit(a, denseDistributedVec(dim, 202), 0.56f, sqrt(1f - 0.56f * 0.56f))
        val exactCos = FaceClusteringEngine.cosineSimilarity(a, b)
        val (qa, sa) = SparseKnnClusterIndex.quantizeUnitInt8Dynamic(a, FaceClusteringEngine.computeInvNorm(a))
        val (qb, sb) = SparseKnnClusterIndex.quantizeUnitInt8Dynamic(b, FaceClusteringEngine.computeInvNorm(b))
        val approxCos = SparseKnnClusterIndex.dotInt8(qa, qb) * sa * sb
        assertTrue(
            "Dynamic SQ8 approxCos=$approxCos must match exactCos=$exactCos within 0.015",
            abs(approxCos - exactCos) < 0.015f
        )
    }

    @Test
    fun `findUncertainFacesInCluster protects genuine 40 percent style sub-cluster from early-break truncation`() {
        val dim = 512
        val core = denseDistributedVec(dim, 7)
        val cosplay = mixUnit(core, denseDistributedVec(dim, 19), 0.16f, sqrt(1f - 0.16f * 0.16f))
        val members = ArrayList<FaceClusteringEngine.ClusterMemberFace>(10)
        // 6 core faces + 4 cohesive cosplay faces (40% >= 35% -> genuine style sub-cluster!)
        for (i in 0 until 6) {
            members.add(
                FaceClusteringEngine.ClusterMemberFace(
                    faceId = "core_$i",
                    itemId = "item_c_$i",
                    embedding = mixUnit(core, denseDistributedVec(dim, 50 + i), 0.96f, 0.28f),
                    qualityScore = 0.85f
                )
            )
        }
        for (i in 0 until 4) {
            members.add(
                FaceClusteringEngine.ClusterMemberFace(
                    faceId = "cos_$i",
                    itemId = "item_s_$i",
                    embedding = mixUnit(cosplay, denseDistributedVec(dim, 80 + i), 0.96f, 0.28f),
                    qualityScore = 0.85f
                )
            )
        }
        val uncertain = FaceClusteringEngine.findUncertainFacesInCluster(members)
        val flaggedCosplay = uncertain.count { it.faceId.startsWith("cos_") }
        assertEquals(
            "40% cohesive cosplay sub-cluster must NOT be falsely flagged by early-break strongPeerCount=2 bug",
            0,
            flaggedCosplay
        )
    }

    @Test
    fun `SocialCoOccurrenceGraph requires positive PMI and actual photo or session co-presence`() {
        val day = 86_400_000L
        // Two strangers photographed 14 hours apart on the same day or on undated (0L) photos must NOT link!
        val appsSeparate = listOf(
            Triple("p1", "ego", 1L * day + 1L * 3_600_000L),
            Triple("p2", "stranger", 1L * day + 15L * 3_600_000L),
            Triple("p3", "ego", 3L * day + 1L * 3_600_000L),
            Triple("p4", "stranger", 3L * day + 15L * 3_600_000L),
            Triple("p5", "ego", 0L),
            Triple("p6", "stranger", 0L)
        )
        val gSep = SocialCoOccurrenceGraph.buildFromAppearances(appsSeparate)
        assertEquals(0f, gSep.pairAffinity("ego", "stranger"), 1e-4f)

        // Independent frequent people with negative PMI (shared=2, totalDays=10, da=8, db=8 -> pAB=0.2 < pA*pB=0.64) -> 0f!
        val appsNegPmi = ArrayList<Triple<String, String, Long>>()
        for (d in 1L..10L) {
            if (d <= 2L) {
                appsNegPmi.add(Triple("shared_$d", "A", d * day))
                appsNegPmi.add(Triple("shared_$d", "B", d * day))
            } else if (d <= 8L) {
                appsNegPmi.add(Triple("onlyA_$d", "A", d * day))
                appsNegPmi.add(Triple("onlyB_$d", "B", (d + 20L) * day))
            }
        }
        val gNeg = SocialCoOccurrenceGraph.buildFromAppearances(appsNegPmi)
        assertEquals("Negative PMI pair must return 0f affinity", 0f, gNeg.pairAffinity("A", "B"), 1e-4f)
    }

    // -------------------------------------------------------------------------
    // 4. Pet Re-ID, Alignment, Species Consensus & Livestock Deferral
    // -------------------------------------------------------------------------

    @Test
    fun `PetRecognitionEngine petAwareCosineSimilarity recovers shared prefix score for zero-padded MegaB vectors`() {
        val base736 = denseDistributedVec(PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM, 77)
        // Build a full 1,760-d cat vector (non-zero OpenNoodle prefix + non-zero MegaB tail)
        val full1760 = FloatArray(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM)
        val onScale = sqrt(0.50f)
        for (i in 0 until PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM) full1760[i] = base736[i] * onScale
        val tail = denseDistributedVec(1024, 99)
        for (i in 0 until 1024) full1760[PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM + i] = tail[i] * onScale
        val unitFull = FaceClusteringEngine.l2Normalize(full1760)
        // Build a zero-padded 1,760-d vector (as produced by padOrAlignToTargetDim after DOG->CAT correction)
        val padded1760 = FloatArray(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM)
        for (i in 0 until PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM) padded1760[i] = base736[i]
        val unitPadded = FaceClusteringEngine.l2Normalize(padded1760)

        val rawFullCos = FaceClusteringEngine.cosineSimilarity(unitFull, unitPadded)
        val petAwareCos = PetRecognitionEngine.petAwareCosineSimilarity(
            unitFull, FaceClusteringEngine.computeInvNorm(unitFull),
            unitPadded, FaceClusteringEngine.computeInvNorm(unitPadded),
            PetRecognitionEngine.computePetSliceInvNorms(unitFull),
            PetRecognitionEngine.computePetSliceInvNorms(unitPadded)
        )
        assertTrue("Raw full cosine drops to ~0.707 ($rawFullCos)", rawFullCos < 0.75f)
        assertTrue("petAwareCosineSimilarity must recover ~1.0 over shared prefix (got $petAwareCos)", petAwareCos > 0.99f)
    }

    @Test
    fun `PetRecognitionEngine defers farm livestock ML labels to Jury on high-confidence localized YOLO dog`() {
        val probs = FloatArray(1000)
        probs[207] = 0.85f // Golden retriever (ImageNet dog index 207)
        val analysis = AnimalTaxonomy.analyze(probs)
        val cowLabel = listOf("Cow" to 0.65f, "Dog" to 0.72f)
        // Localized YOLO dog crop with SigLIP 2 Jury enabled -> must NOT hard-kill on whole-photo "Cow" label!
        val det = PetRecognitionEngine.detectDomesticPet(
            probs = probs,
            analysis = analysis,
            mlKitLabels = cowLabel,
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
            semanticScore = 0.82f,
            deferWildToJury = true
        )
        assertNotNull("Dog beside background cow must defer to Jury rather than hard-veto", det)
        assertEquals(PetRecognitionEngine.PetSpecies.DOG, det?.species)

        // Pig/swine MUST STILL hard-veto even with strong labels!
        val pigDet = PetRecognitionEngine.detectDomesticPet(
            probs = probs,
            analysis = analysis,
            mlKitLabels = listOf("Pig" to 0.75f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
            semanticScore = 0.82f,
            deferWildToJury = true
        )
        assertNull("Unmistakable swine label must still hard-veto", pigDet)
    }

    @Test
    fun `PetFaceAlignmentEngine uses min(maxX, maxY) SimCC confidence and unclamped profile cropSpan`() {
        val bins = 16
        val sx = FloatArray(4 * bins) { 0f }
        val sy = FloatArray(4 * bins) { 0f }
        // Keypoint 0: strong X peak (0.98) but garbage Y peak (0.04) -> min=0.04 (NOT mean=0.51!)
        sx[5] = 0.98f
        sy[5] = 0.04f
        val decoded = PetFaceAlignmentEngine.decodeSimCcLandmarks(sx, sy, bins, scale = 1f, dx = 0, dy = 0)
        assertNotNull(decoded)
        assertEquals(0.04f, decoded!!.leftEye.confidence, 1e-4f)

        // Side-profile landmark near image border: cropSpan must be 2*half (unclamped), not clipped border width!
        val borderLandmarks = PetFaceAlignmentEngine.PetFaceLandmarks(
            leftEye = PetFaceAlignmentEngine.PetLandmarkPoint(12f, 80f, 0.90f),
            rightEye = PetFaceAlignmentEngine.PetLandmarkPoint(10f, 80f, 0.10f),
            nose = PetFaceAlignmentEngine.PetLandmarkPoint(36f, 92f, 0.90f),
            neck = PetFaceAlignmentEngine.PetLandmarkPoint(40f, 130f, 0.80f)
        )
        val tf = PetFaceAlignmentEngine.computeAlignedFaceTransform(borderLandmarks, imageWidth = 200, imageHeight = 200)
        assertNotNull(tf)
        assertTrue("Profile fallback expected", tf!!.isProfileFallback)
        val clampedWidth = tf.profileRight - tf.profileLeft
        assertTrue(
            "Unclamped cropSpan (${tf.cropSpan}) must exceed clipped border span ($clampedWidth)",
            tf.cropSpan > clampedWidth + 5f
        )
    }

    // -------------------------------------------------------------------------
    // 5. Cloud Sync, Stories & Review Deck Fixes
    // -------------------------------------------------------------------------

    @Test
    fun `CloudProfileSyncManager resolves contradictory positive and excluded anchors on same face`() {
        val ancPos = CloudPersonFaceAnchor(itemId = "local_1", bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.4f, bboxBottom = 0.4f, isExcluded = false, isUserAssigned = true)
        val ancExcl = ancPos.copy(isExcluded = true)
        val p1 = CloudSavedPerson(memoryId = "mem_alex_1", name = "Alex", anchors = listOf(ancPos))

        // Contradictory positive vs excluded anchor at same face location: primary wins, no duplicate pair!
        val localSnap = CloudProfileSnapshot(savedPeople = listOf(p1.copy(anchors = listOf(ancExcl))))
        val remoteSnap = CloudProfileSnapshot(savedPeople = listOf(p1.copy(anchors = listOf(ancPos))))
        val merged = CloudProfileSyncManager.mergeSnapshots(localSnap, remoteSnap, preferLocalConflicts = true)
        val anchors = merged.savedPeople.single().anchors
        assertEquals("Contradictory positive/excluded anchors on same face must collapse to 1", 1, anchors.size)
        assertTrue("Primary (local excluded) must win conflict", anchors.single().isExcluded)
    }

    @Test
    fun `StoryCurator reserves named pet slots in Together stories even with 10 named humans`() {
        val baseTime = 1_710_000_000_000L
        val media = (0 until 60).map { idx ->
            MediaItem(
                id = "m_$idx",
                parentId = "local_bucket_1",
                name = "IMG_$idx.jpg",
                mimeType = "image/jpeg",
                mediaType = MediaType.PHOTO,
                sizeBytes = 100_000L,
                createdTimeEpochMs = baseTime + idx * 86_400_000L,
                monthYearLabel = "March 2024",
                fullDateLabel = "March ${(idx % 28) + 1}, 2024",
                thumbnailLink = null,
                width = 1600,
                height = 1200,
                rotation = 0,
                durationMillis = null,
                exif = ExifMetadata(null, null, null, null, null, null, null, null),
                isLocal = true,
                localContentUri = "content://media/external/images/media/$idx"
            )
        }
        val people = ArrayList<StoryPersonInput>()
        // 10 named humans with disjoint solo photos (so humans don't produce 36 unrelated 10-photo duos),
        // with Human0 sharing 5 photos with Milo. Previously `.take(8)` cut off ALL pets when >= 8 named humans existed!
        for (h in 0 until 10) {
            val start = h * 5
            val ids = (start until start + 5).map { "m_$it" }.toSet()
            people.add(StoryPersonInput(personId = "h_$h", name = "Human$h", isPet = false, isFavorite = h == 0, photoIds = ids))
        }
        // Named pet sharing 5 photos with Human0 + 4 photos with Luna
        people.add(
            StoryPersonInput(
                personId = "pet_milo",
                name = "Milo",
                isPet = true,
                speciesLabel = "Dog",
                photoIds = setOf("m_0", "m_1", "m_2", "m_3", "m_4")
            )
        )
        people.add(
            StoryPersonInput(
                personId = "pet_luna",
                name = "Luna",
                isPet = true,
                speciesLabel = "Cat",
                photoIds = setOf("m_0", "m_1", "m_2", "m_3")
            )
        )
        val feed = StoryCurator.curateFeed(
            allMedia = media,
            locations = emptyList(),
            favoriteStoryIds = emptySet(),
            people = people
        )
        val hasPetTogether = feed.stories.any { it.kind == StoryKind.TOGETHER && ("Milo" in it.title || "Luna" in it.title) }
        assertTrue("Named pets must be eligible for Together stories even with 10 named humans", hasPetTogether)
    }

    @Test
    fun `PeopleReviewDeckEngine pruneAfterMergeAccepted preserves collage-only shared pairs`() {
        val target = PersonSummary(
            personId = "t", name = "Alice", isHidden = false, isFavorite = false,
            coverCropPath = null, coverPhotoId = null, photoCount = 2, photoIds = setOf("p1", "collage_1")
        )
        val source = PersonSummary(
            personId = "s", name = "", isHidden = false, isFavorite = false,
            coverCropPath = null, coverPhotoId = null, photoCount = 1, photoIds = setOf("p2")
        )
        val third = PersonSummary(
            personId = "c", name = "", isHidden = false, isFavorite = false,
            coverCropPath = null, coverPhotoId = null, photoCount = 1, photoIds = setOf("collage_1")
        )
        val accepted = PersonMergeSuggestionUi(target = target, source = source, similarity = 0.55f)
        val otherCard = PeopleReviewDeckItem.Merge(
            PersonMergeSuggestionUi(target = target, source = third, similarity = 0.52f)
        )
        val kept = PeopleReviewDeckEngine.pruneAfterMergeAccepted(
            remaining = listOf(otherCard),
            accepted = accepted,
            verifiedCollageIds = setOf("collage_1")
        )
        assertEquals("Collage-only shared photo must NOT drop valid sibling suggestion", 1, kept.size)
    }
}
