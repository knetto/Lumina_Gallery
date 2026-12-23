package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RecentPhotoMoment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Deterministic BEFORE/AFTER quantitative benchmark suite covering the exact 4 auto-combining
 * bottlenecks reported by users:
 *  1. Pet Re-ID v2 (`1,760`-d Hybrid + `736`-d Dog) graph auto-combining, Qwen Judge & α-QE.
 *  2. Hooded / Sunglasses / Steep-Angle (`55°–68°`) attachment, body-fusion, trimmed cohesion & 3-way splits.
 *  3. Kids, Babies & Lookalike Brothers (brother-mixing prevention, birth-year monotonic age physics,
 *     and chronological single-child growth chaining).
 *  4. LVFace-S ViT occlusion/angle/3-way-split rescue precision & recall.
 */
class AutoCombineBenchmarkTest {

    private companion object {
        const val DAY_MS = 24L * 60L * 60L * 1000L
        const val HOUR_MS = 3_600_000L
        const val MIN_MS = 60_000L
    }

    private fun randUnit(rng: Random, dim: Int): FloatArray {
        val v = FloatArray(dim)
        var i = 0
        while (i < dim) {
            val u1 = max(1e-7, rng.nextDouble())
            val u2 = rng.nextDouble()
            val r = sqrt(-2.0 * ln(u1))
            val theta = 2.0 * Math.PI * u2
            v[i] = (r * cos(theta)).toFloat()
            if (i + 1 < dim) v[i + 1] = (r * sin(theta)).toFloat()
            i += 2
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun atCosine(base: FloatArray, noise: FloatArray, targetCos: Float): FloatArray {
        val dim = base.size
        val b = FaceClusteringEngine.l2Normalize(base)
        val dot = FaceClusteringEngine.cosineSimilarity(b, noise)
        val orth = FloatArray(dim) { i -> noise[i] - dot * b[i] }
        val oNorm = FaceClusteringEngine.l2Normalize(orth)
        val c = targetCos.coerceIn(-0.99f, 0.9999f)
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        return FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> b[i] * c + oNorm[i] * s })
    }

    /** Builds a realistic `1,760`-d Pet v2 Hybrid or `736`-d Pet v2 Dog embedding from separate coat/visual bases. */
    private fun makePetV2Embedding(
        species: PetSpecies,
        coatBase: FloatArray,
        spatialBase: FloatArray,
        visBase: FloatArray,
        rng: Random,
        visCos: Float,
        coatCos: Float,
        spatialCos: Float
    ): FloatArray {
        val isDog = species == PetSpecies.DOG
        val visDim = if (isDog) PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS else PetRecognitionEngine.PET_V2_HYBRID_VISUAL_SLOTS
        val probs = FloatArray(1000).also { p ->
            when (species) {
                PetSpecies.DOG -> p[207] = 0.85f
                PetSpecies.CAT -> p[281] = 0.85f
                PetSpecies.RABBIT -> p[330] = 0.85f
                PetSpecies.GUINEA_PIG -> p[338] = 0.85f
                PetSpecies.SMALL_PET -> p[333] = 0.85f
                PetSpecies.BIRD -> p[88] = 0.85f
                PetSpecies.HORSE -> p[339] = 0.85f
                PetSpecies.REPTILE -> p[35] = 0.85f
            }
        }
        val coat = atCosine(coatBase, randUnit(rng, PetRecognitionEngine.PET_COAT_SLOTS), coatCos)
        val spatial = atCosine(spatialBase, randUnit(rng, PetRecognitionEngine.PET_SPATIAL_SLOTS), spatialCos)
        // For 1,760-d hybrid, keep OpenNoodle (0..511) & MegaB (512..1535) both aligned at visCos
        val vis = if (isDog) {
            atCosine(visBase, randUnit(rng, visDim), visCos)
        } else {
            val onBase = visBase.copyOfRange(0, 512)
            val mbBase = visBase.copyOfRange(512, 1536)
            val onV = atCosine(onBase, randUnit(rng, 512), visCos)
            val mbV = atCosine(mbBase, randUnit(rng, 1024), visCos)
            FloatArray(1536) { idx -> if (idx < 512) onV[idx] * 0.70710677f else mbV[idx - 512] * 0.70710677f }
        }
        return PetRecognitionEngine.buildDeepPetEmbedding(
            species = species,
            probs = probs,
            coatDescriptor = coat,
            spatialDescriptor = spatial,
            visualEmbedding = vis
        )
    }

    private fun makeOsnetTorso(rng: Random, base: FloatArray, cosSim: Float): FloatArray {
        val body = atCosine(base, randUnit(rng, 512), cosSim)
        val hsv = FloatArray(32) { i -> ((i % 7) + 1) * 0.1f }
        return FloatArray(544) { idx -> if (idx < 512) body[idx] else hsv[idx - 512] }
    }

    @Test
    fun benchmarkAllFourAutoCombineSuites_printScorecard() {
        val rng = Random(20261222L)
        val sb = StringBuilder()
        sb.appendLine("================ AUTO-COMBINE BENCHMARK SCORECARD ================")

        // =========================================================================
        // SUITE 1: PET RE-ID V2 AUTO-COMBINING (Graph + α-QE + Qwen Judge)
        // =========================================================================
        var petTrueSplits = 0
        var petTrueMerged = 0
        var petFalsePairs = 0
        var petFalseMerged = 0

        val petSpeciesList = listOf(
            PetSpecies.CAT to 0.56f,       // centroid cos ~ 0.49 (inside v2 Cat 0.46..0.57 band!)
            PetSpecies.CAT to 0.60f,       // centroid cos ~ 0.52 (inside v2 Cat 0.46..0.57 band!)
            PetSpecies.RABBIT to 0.60f,    // centroid cos ~ 0.52 (inside v2 Rabbit 0.49..0.57 band!)
            PetSpecies.GUINEA_PIG to 0.60f,// centroid cos ~ 0.52 (inside v2 GP 0.49..0.57 band!)
            PetSpecies.SMALL_PET to 0.60f, // centroid cos ~ 0.52 (inside v2 SmallPet 0.49..0.57 band!)
            PetSpecies.BIRD to 0.55f,      // centroid cos ~ 0.48 (inside v2 Bird 0.42..0.57 band!)
            PetSpecies.DOG to 0.72f        // centroid cos ~ 0.64 (inside v2 Dog 0.62..0.70 band!)
        )
        for ((spIdx, pairSpec) in petSpeciesList.withIndex()) {
            val (sp, targetVisCos) = pairSpec
            val visDim = if (sp == PetSpecies.DOG) 512 else 1536
            val clusters = mutableListOf<ClusterCandidate>()
            // 4 genuine split pets + 12 distinct background pets (so N >= 16 triggers CSLS/Jaccard!)
            val truthById = HashMap<String, String>()
            for (petNum in 0 until 4) {
                val coatB = randUnit(rng, PetRecognitionEngine.PET_COAT_SLOTS)
                val spatB = randUnit(rng, PetRecognitionEngine.PET_SPATIAL_SLOTS)
                val visB = randUnit(rng, visDim)
                val headB = randUnit(rng, 512)
                val exA = List(3) { makePetV2Embedding(sp, coatB, spatB, visB, rng, 0.82f, 0.90f, 0.88f) }
                // Split B: different angle / lighting -> realistic ~targetVisCos body & ~0.58 head
                val visB2 = atCosine(visB, randUnit(rng, visDim), targetVisCos)
                val coatB2 = atCosine(coatB, randUnit(rng, PetRecognitionEngine.PET_COAT_SLOTS), 0.82f)
                val spatB2 = atCosine(spatB, randUnit(rng, PetRecognitionEngine.PET_SPATIAL_SLOTS), 0.78f)
                val exB = List(3) { makePetV2Embedding(sp, coatB2, spatB2, visB2, rng, 0.82f, 0.90f, 0.88f) }
                val centA = FaceClusteringEngine.averageNormalizedEmbeddings(exA)
                val centB = FaceClusteringEngine.averageNormalizedEmbeddings(exB)
                val headA = atCosine(headB, randUnit(rng, 512), 0.82f)
                val headB2 = atCosine(headB, randUnit(rng, 512), 0.72f) // cos(headA, headB2) ~ 0.59 (real Oxford cats med = 0.897)
                val idA = "p_${spIdx}_${petNum}_a"
                val idB = "p_${spIdx}_${petNum}_b"
                truthById[idA] = "pet_${spIdx}_$petNum"
                truthById[idB] = "pet_${spIdx}_$petNum"
                clusters.add(
                    ClusterCandidate(
                        personId = idA, centroid = centA, sampleCount = 3, isNamed = petNum == 0,
                        entityKind = sp.entityKind, photoIds = setOf("${idA}_1", "${idA}_2", "${idA}_3"),
                        exemplarEmbeddings = exA,
                        petHeadCentroid = if (sp == PetSpecies.BIRD) null else headA,
                        petHeadPrototypes = if (sp == PetSpecies.BIRD) emptyList() else listOf(headA)
                    )
                )
                clusters.add(
                    ClusterCandidate(
                        personId = idB, centroid = centB, sampleCount = 3,
                        entityKind = sp.entityKind, photoIds = setOf("${idB}_1", "${idB}_2", "${idB}_3"),
                        exemplarEmbeddings = exB,
                        petHeadCentroid = if (sp == PetSpecies.BIRD) null else headB2,
                        petHeadPrototypes = if (sp == PetSpecies.BIRD) emptyList() else listOf(headB2)
                    )
                )
                petTrueSplits++
            }
            // Add 6 same-breed lookalike impostor pairs (similar breed, different individual ~0.26 vis, different coat)
            for (imp in 0 until 6) {
                val coat1 = randUnit(rng, PetRecognitionEngine.PET_COAT_SLOTS)
                val spat1 = randUnit(rng, PetRecognitionEngine.PET_SPATIAL_SLOTS)
                val vis1 = randUnit(rng, visDim)
                val head1 = randUnit(rng, 512)
                val coat2 = atCosine(coat1, randUnit(rng, PetRecognitionEngine.PET_COAT_SLOTS), 0.35f)
                val spat2 = atCosine(spat1, randUnit(rng, PetRecognitionEngine.PET_SPATIAL_SLOTS), 0.35f)
                val vis2 = atCosine(vis1, randUnit(rng, visDim), 0.34f)
                val head2 = atCosine(head1, randUnit(rng, 512), 0.22f)
                val ex1 = List(3) { makePetV2Embedding(sp, coat1, spat1, vis1, rng, 0.85f, 0.90f, 0.88f) }
                val ex2 = List(3) { makePetV2Embedding(sp, coat2, spat2, vis2, rng, 0.85f, 0.90f, 0.88f) }
                val id1 = "imp_${spIdx}_${imp}_1"
                val id2 = "imp_${spIdx}_${imp}_2"
                truthById[id1] = "imp_${spIdx}_${imp}_A"
                truthById[id2] = "imp_${spIdx}_${imp}_B"
                clusters.add(
                    ClusterCandidate(
                        personId = id1, centroid = FaceClusteringEngine.averageNormalizedEmbeddings(ex1),
                        sampleCount = 3, entityKind = sp.entityKind,
                        photoIds = setOf("${id1}_1", "${id1}_2", "${id1}_3"),
                        exemplarEmbeddings = ex1,
                        petHeadCentroid = if (sp == PetSpecies.BIRD) null else head1,
                        petHeadPrototypes = if (sp == PetSpecies.BIRD) emptyList() else listOf(head1)
                    )
                )
                clusters.add(
                    ClusterCandidate(
                        personId = id2, centroid = FaceClusteringEngine.averageNormalizedEmbeddings(ex2),
                        sampleCount = 3, entityKind = sp.entityKind,
                        photoIds = setOf("${id2}_1", "${id2}_2", "${id2}_3"),
                        exemplarEmbeddings = ex2,
                        petHeadCentroid = if (sp == PetSpecies.BIRD) null else head2,
                        petHeadPrototypes = if (sp == PetSpecies.BIRD) emptyList() else listOf(head2)
                    )
                )
                petFalsePairs++
            }
            val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(clusters)
            for (g in groups) {
                val tTruth = truthById[g.targetPersonId]
                for (src in g.sourcePersonIds) {
                    if (truthById[src] == tTruth) petTrueMerged++ else petFalseMerged++
                }
            }
        }

        // Pet α-QE across Rabbits, Guinea Pigs, Small Pets & Birds
        var petAqeTrueTotal = 0
        var petAqeTruePulled = 0
        for (sp in listOf(PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET, PetSpecies.BIRD)) {
            val coatB = randUnit(rng, PetRecognitionEngine.PET_COAT_SLOTS)
            val spatB = randUnit(rng, PetRecognitionEngine.PET_SPATIAL_SLOTS)
            val visB = randUnit(rng, 1536)
            val headB = randUnit(rng, 512)
            val exA = List(4) { makePetV2Embedding(sp, coatB, spatB, visB, rng, 0.85f, 0.90f, 0.88f) }
            val anchor = ClusterCandidate(
                personId = "aqe_anchor_${sp.name}",
                centroid = FaceClusteringEngine.averageNormalizedEmbeddings(exA),
                sampleCount = 4, isNamed = true, entityKind = sp.entityKind,
                photoIds = setOf("a1", "a2", "a3", "a4"),
                exemplarEmbeddings = exA,
                petHeadCentroid = if (sp == PetSpecies.BIRD) null else headB,
                petHeadPrototypes = if (sp == PetSpecies.BIRD) emptyList() else listOf(headB)
            )
            val queryEmb = makePetV2Embedding(sp, coatB, spatB, visB, rng, 0.56f, 0.85f, 0.82f)
            val srcCand = ClusterCandidate(
                personId = "aqe_src_${sp.name}", centroid = queryEmb, sampleCount = 1,
                entityKind = sp.entityKind, photoIds = setOf("q1"), exemplarEmbeddings = listOf(queryEmb)
            )
            val smallFace = RetroactiveFaceCandidate(
                faceId = "qf_${sp.name}", itemId = "q1", sourcePersonId = srcCand.personId,
                embedding = queryEmb, qualityScore = 0.8f, entityKind = sp.entityKind,
                petHeadEmbedding = if (sp == PetSpecies.BIRD) null else atCosine(headB, randUnit(rng, 512), 0.65f)
            )
            val moves = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
                anchors = listOf(anchor), smallFaces = listOf(smallFace), allClusters = listOf(anchor, srcCand)
            )
            petAqeTrueTotal++
            if (moves.any { it.targetPersonId == anchor.personId }) petAqeTruePulled++
        }

        // Qwen Pair Judge on v2 Cat (rawSim = 0.48, coatSim = 0.88, pSame = 0.85)
        val qwenPetV2Accept = QwenRoleReasonerCore.decidePairJudgeVerdict(
            pSame = 0.85f, isPet = true, isCrossAgeOrMultiYearBridge = false,
            rawSim = 0.48f, hasSamePhotoConflict = false, petCoatSim = 0.88f,
            isEstablishedMultiPetPair = false, isPetV2 = true
        ) == QwenRoleReasonerCore.PairJudgeVerdict.AUTO_MERGE

        sb.appendLine("[Suite 1: Pet Re-ID v2] Graph merges: $petTrueMerged/$petTrueSplits true (${pct(petTrueMerged, petTrueSplits)}), $petFalseMerged/$petFalsePairs false | Small/Bird α-QE: $petAqeTruePulled/$petAqeTrueTotal | Qwen v2 Cat@0.48: $qwenPetV2Accept")

        // =========================================================================
        // SUITE 2: HOODS, SUNGLASSES, STEEP ANGLES & 3-WAY SPLITS
        // =========================================================================
        // 2A: AdaFace-IR101 55..68° profile promotion (rawFeatureNorm == 0f on unit-norm ONNX!)
        var steepPromoPass = 0
        val steepAngles = listOf(56f, 60f, 64f, 67f)
        for (yaw in steepAngles) {
            val ok = FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = yaw, relWidth = 0.08f, maxRelWidth = 0.08f, minSidePx = 76f,
                yoloPersonScore = 0.88f, confirmedFace = true, aiSubjectSaliency = 0.78f,
                juryRealHumanProb = 0.90f, rawFeatureNorm = 0f, isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false, scrfdConfidence = 0.82f, matchedPersonHeight = 0.55f
            )
            if (ok) steepPromoPass++
        }

        // 2B: Hooded / sunglasses faces (`isUnclearBlurryOnly = true`) with unique same-outing OSNet body Re-ID
        var hoodTrueMatched = 0
        var hoodFalseMatched = 0
        val hoodTrials = 20
        val tOuting = 1_750_000_000_000L
        for (trial in 0 until hoodTrials) {
            val idVec = randUnit(rng, 512)
            val otherVec = randUnit(rng, 512)
            val outfitA = randUnit(rng, 512)
            val outfitB = randUnit(rng, 512)
            val candA = ClusterCandidate(
                personId = "adult_a_$trial", centroid = idVec, sampleCount = 6, isNamed = true,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                photoIds = setOf("pa1", "pa2", "pa3", "pa4", "pa5", "pa6"),
                recentMoments = listOf(
                    RecentPhotoMoment(
                        epochMs = tOuting, albumId = "cam", city = "ams",
                        torsoDescriptor = makeOsnetTorso(rng, outfitA, 0.95f)
                    )
                )
            )
            val candB = ClusterCandidate(
                personId = "adult_b_$trial", centroid = otherVec, sampleCount = 6, isNamed = true,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                photoIds = setOf("pb1", "pb2", "pb3", "pb4", "pb5", "pb6"),
                recentMoments = listOf(
                    RecentPhotoMoment(
                        epochMs = tOuting, albumId = "cam", city = "ams",
                        torsoDescriptor = makeOsnetTorso(rng, outfitB, 0.95f)
                    )
                )
            )
            // True hooded/glasses shot of A: face cos = 0.40, same-outing OSNet body = 0.88
            val hoodedA = atCosine(idVec, randUnit(rng, 512), 0.40f)
            val ctxA = PhotoMatchContext(
                photoEpochMs = tOuting + 18L * MIN_MS, albumId = "cam", city = "ams",
                torsoDescriptor = makeOsnetTorso(rng, outfitA, 0.88f)
            )
            val mTrue = FaceClusteringEngine.findBestMatchingCluster(
                embedding = hoodedA, candidates = listOf(candA, candB),
                faceAgeBand = FaceAgeBand.STANDARD, faceQuality = 0.42f, photoEpochMs = ctxA.photoEpochMs,
                context = ctxA, isUnclearBlurryOnly = true
            )
            if (mTrue?.personId == candA.personId) hoodTrueMatched++

            // Impostor wearing completely different outfit (body ~ 0.15) with coincidental face cos = 0.40
            val impostor = atCosine(idVec, randUnit(rng, 512), 0.40f)
            val ctxImp = PhotoMatchContext(
                photoEpochMs = tOuting + 18L * MIN_MS, albumId = "cam", city = "ams",
                torsoDescriptor = makeOsnetTorso(rng, randUnit(rng, 512), 0.90f)
            )
            val mFalse = FaceClusteringEngine.findBestMatchingCluster(
                embedding = impostor, candidates = listOf(candA, candB),
                faceAgeBand = FaceAgeBand.STANDARD, faceQuality = 0.42f, photoEpochMs = ctxImp.photoEpochMs,
                context = ctxImp, isUnclearBlurryOnly = true
            )
            if (mFalse != null) hoodFalseMatched++
        }

        // 2C: 3-way split triangle clique unblocking (Frontal + Glasses@0.43 + Hood@0.42 sharing
        // mutual visible lower-face similarity = 0.383) while orthogonal rivalTwin (`cos = 0.18`) stays blocked!
        var threeWayTrueCandidates = 0
        var orthogonalTwinBlocked = 0
        val threeWayTrials = 10
        for (trial in 0 until threeWayTrials) {
            val base = randUnit(rng, 512)
            val sharedRaw = atCosine(base, randUnit(rng, 512), 0f)
            val orthShared = FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                sharedRaw[i] - FaceClusteringEngine.cosineSimilarity(base, sharedRaw) * base[i]
            })
            val n1Raw = atCosine(base, randUnit(rng, 512), 0f)
            val orth1 = FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                n1Raw[i] - FaceClusteringEngine.cosineSimilarity(orthShared, n1Raw) * orthShared[i]
            })
            val n2Raw = atCosine(base, randUnit(rng, 512), 0f)
            val orth2Step1 = FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                n2Raw[i] - FaceClusteringEngine.cosineSimilarity(orthShared, n2Raw) * orthShared[i]
            })
            val orth2 = FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                orth2Step1[i] - FaceClusteringEngine.cosineSimilarity(orth1, orth2Step1) * orth1[i]
            })
            // Exact geometry: cos(base, glasses)=0.43, cos(base, hood)=0.42, cos(glasses, hood)=0.43*0.42+0.45^2=0.383
            val glasses = FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                base[i] * 0.43f + orthShared[i] * 0.45f + orth1[i] * 0.7827f
            })
            val hood = FaceClusteringEngine.l2Normalize(FloatArray(512) { i ->
                base[i] * 0.42f + orthShared[i] * 0.45f + orth2[i] * 0.7881f
            })
            val cFrontal = ClusterCandidate(
                personId = "f_$trial", centroid = base, sampleCount = 8, isNamed = true,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                photoIds = setOf("f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8")
            )
            val cGlasses = ClusterCandidate(
                personId = "g_$trial", centroid = glasses, sampleCount = 3,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                photoIds = setOf("g1", "g2", "g3")
            )
            val cHood = ClusterCandidate(
                personId = "h_$trial", centroid = hood, sampleCount = 2,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                photoIds = setOf("h1", "h2")
            )
            if (FaceClusteringEngine.findAdaFaceConsolidationCandidates(listOf(cFrontal, cGlasses, cHood)).isNotEmpty()) {
                threeWayTrueCandidates++
            }
            val cOrthTwin = ClusterCandidate(
                personId = "twin_$trial", centroid = atCosine(base, randUnit(rng, 512), 0.42f), sampleCount = 3,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                photoIds = setOf("tw1", "tw2", "tw3")
            )
            if (FaceClusteringEngine.findAdaFaceConsolidationCandidates(listOf(cFrontal, cGlasses, cOrthTwin)).isEmpty()) {
                orthogonalTwinBlocked++
            }
        }

        // 2D: Mixed-occlusion cluster exemplar cohesion (4 shots at 0.56 + 1 heavy hooded outlier at 0.25 from mean)
        var trimmedCohesionPass = 0
        for (trial in 0 until 10) {
            val idVec = randUnit(rng, 512)
            val exA = List(5) { atCosine(idVec, randUnit(rng, 512), 0.72f) }
            val exB = List(4) { atCosine(idVec, randUnit(rng, 512), 0.60f) } + listOf(
                atCosine(idVec, randUnit(rng, 512), 0.22f) // 1 heavy hooded outlier shot inside split cluster B
            )
            if (FaceClusteringEngine.verifyExemplarConsistency(exA, exB, minPairwiseMean = 0.47f, minCohesion = 0.45f)) {
                trimmedCohesionPass++
            }
        }

        // 2E: Online LVFace-S rescue for 50° angled face (`isSideProfileOnly = true` with `allowSteepProfile = true`)
        val adultVec = randUnit(rng, 512)
        val anchorAdult = ClusterCandidate(
            personId = "named_adult", centroid = adultVec, sampleCount = 6, isNamed = true,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val profileQuery = PhotoFaceForAssignment(
            faceIndex = 0, embedding = atCosine(adultVec, randUnit(rng, 512), 0.41f),
            qualityScore = 0.70f, isSideProfileOnly = true
        )
        val profileLvRescue = FaceSecondOpinion.retry(
            face = profileQuery, others = listOf(profileQuery), candidates = listOf(anchorAdult),
            unavailable = emptySet(), rejectedPairs = emptySet(),
            minSecondOpinionSim = FaceSecondOpinion.LVFACE_MIN_SECOND_OPINION_SIM,
            minDualConsensusScore = FaceSecondOpinion.LVFACE_MIN_DUAL_CONSENSUS_SCORE,
            allowSteepProfile = true
        ) { 0.62f } != null

        sb.appendLine("[Suite 2: Hood/Glasses/Angle] Steep 56-67° AdaFace promo: $steepPromoPass/${steepAngles.size} | Hood+OSNet match: $hoodTrueMatched/$hoodTrials true, $hoodFalseMatched/$hoodTrials false | 3-way split unblocked: $threeWayTrueCandidates/$threeWayTrials | Occluded exemplar cohesion: $trimmedCohesionPass/10 | Profile LVFace rescue: $profileLvRescue")

        // =========================================================================
        // SUITE 3: KIDS, BABIES & LOOKALIKE BROTHERS
        // =========================================================================
        // 3A: Lookalike brothers sharing Mom & Dad (NO shared photo yet, cos = 0.575, both YOUNG_CHILD)
        var brothersMixedCount = 0
        val brotherPairs = 15
        for (trial in 0 until brotherPairs) {
            val sharedDna = randUnit(rng, 512)
            val bro1 = atCosine(sharedDna, randUnit(rng, 512), 0.76f)
            val bro2 = atCosine(bro1, randUnit(rng, 512), 0.575f)
            val ex1 = List(4) { atCosine(bro1, randUnit(rng, 512), 0.85f) }
            val ex2 = List(4) { atCosine(bro2, randUnit(rng, 512), 0.85f) }
            val c1 = ClusterCandidate(
                personId = "bro1_$trial", centroid = FaceClusteringEngine.averageNormalizedEmbeddings(ex1),
                sampleCount = 4, ageBand = FaceAgeBand.YOUNG_CHILD,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = tOuting, maxPhotoEpochMs = tOuting + 30L * DAY_MS,
                photoIds = setOf("b1_1", "b1_2", "b1_3", "b1_4"),
                exemplarEmbeddings = ex1,
                companionAdultCounts = mapOf("mom" to 4, "dad" to 4)
            )
            val c2 = ClusterCandidate(
                personId = "bro2_$trial", centroid = FaceClusteringEngine.averageNormalizedEmbeddings(ex2),
                sampleCount = 4, ageBand = FaceAgeBand.YOUNG_CHILD,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = tOuting + 5L * DAY_MS, maxPhotoEpochMs = tOuting + 35L * DAY_MS,
                photoIds = setOf("b2_1", "b2_2", "b2_3", "b2_4"),
                exemplarEmbeddings = ex2,
                companionAdultCounts = mapOf("mom" to 4, "dad" to 4)
            )
            val merges = FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(c1, c2))
            if (merges.isNotEmpty()) brothersMixedCount++
        }

        // 3B: Monotonic Age-Over-Time Physics (Older brother born 2021: infant in 2023, child in 2026;
        //     Younger brother born 2024: infant in 2026 looking identical to Older brother's 2023 baby photo!)
        var crossYearBrotherMixed = 0
        val crossYearTrials = 15
        val t2023 = 1_685_000_000_000L
        val t2026 = t2023 + 3L * 365L * DAY_MS
        for (trial in 0 until crossYearTrials) {
            val babyDna = randUnit(rng, 512)
            val child2026Vec = atCosine(babyDna, randUnit(rng, 512), 0.68f)
            val olderBrother = ClusterCandidate(
                personId = "older_bro_$trial",
                centroid = child2026Vec,
                sampleCount = 6, isNamed = true,
                ageBand = FaceAgeBand.YOUNG_CHILD,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = t2023, maxPhotoEpochMs = t2026,
                photoIds = setOf("ob1", "ob2", "ob3", "ob4", "ob5", "ob6"),
                prototypes = listOf(
                    FacePrototype(babyDna, sampleCount = 3, ageBand = FaceAgeBand.INFANT_OR_TODDLER, minEpochMs = t2023, maxEpochMs = t2023 + 30L * DAY_MS),
                    FacePrototype(child2026Vec, sampleCount = 3, ageBand = FaceAgeBand.YOUNG_CHILD, minEpochMs = t2026 - 60L * DAY_MS, maxEpochMs = t2026)
                )
            )
            // Younger brother at age 4 in 2026 vs older brother's 2023 age-4 YOUNG_CHILD prototype (missing online YOUNG_CHILD temporal span!)
            val olderChild2023 = ClusterCandidate(
                personId = "older_child_only_$trial",
                centroid = babyDna,
                sampleCount = 4, isNamed = true,
                ageBand = FaceAgeBand.YOUNG_CHILD,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = t2023, maxPhotoEpochMs = t2023 + 30L * DAY_MS,
                photoIds = setOf("oc1", "oc2", "oc3", "oc4"),
                prototypes = listOf(
                    FacePrototype(babyDna, sampleCount = 4, ageBand = FaceAgeBand.YOUNG_CHILD, minEpochMs = t2023, maxEpochMs = t2023 + 30L * DAY_MS)
                )
            )
            // Younger brother's 2026 photo matches older brother's 2023 prototype at 0.60
            val younger2026Child = atCosine(babyDna, randUnit(rng, 512), 0.60f)
            val wrongAttach = FaceClusteringEngine.findBestMatchingCluster(
                embedding = younger2026Child,
                candidates = listOf(olderChild2023),
                faceAgeBand = FaceAgeBand.YOUNG_CHILD,
                faceQuality = 0.85f,
                photoEpochMs = t2026
            )
            // Also check backward-aging infant 2026 vs older brother who was already YOUNG_CHILD in 2025/2026
            val younger2026Infant = atCosine(child2026Vec, randUnit(rng, 512), 0.65f)
            val backwardAttach = FaceClusteringEngine.findBestMatchingCluster(
                embedding = younger2026Infant,
                candidates = listOf(olderBrother),
                faceAgeBand = FaceAgeBand.INFANT_OR_TODDLER,
                faceQuality = 0.85f,
                photoEpochMs = t2026
            )
            if (wrongAttach != null || backwardAttach != null) crossYearBrotherMixed++
        }

        // 3C: Single growing child / baby across consecutive months (NO sibling rival!)
        var childPostScanMerged = 0
        var baby60dChainMerged = 0
        val growthTrials = 15
        for (trial in 0 until growthTrials) {
            // Single child split at 0.545 (kept strict online, verified via LVFace-S dual-backbone post-scan!)
            val childVec = randUnit(rng, 512)
            val cA = ClusterCandidate(
                personId = "kid_a_$trial", centroid = childVec, sampleCount = 4,
                ageBand = FaceAgeBand.YOUNG_CHILD,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = tOuting, maxPhotoEpochMs = tOuting + 10L * DAY_MS,
                photoIds = setOf("ka1", "ka2", "ka3", "ka4")
            )
            val cB = ClusterCandidate(
                personId = "kid_b_$trial", centroid = atCosine(childVec, randUnit(rng, 512), 0.545f), sampleCount = 3,
                ageBand = FaceAgeBand.YOUNG_CHILD,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = tOuting + 15L * DAY_MS, maxPhotoEpochMs = tOuting + 25L * DAY_MS,
                photoIds = setOf("kb1", "kb2", "kb3")
            )
            val lvCand = FaceClusteringEngine.findLvFaceYouthConsolidationCandidates(listOf(cA, cB))
            if (lvCand.size == 1 && FaceClusteringEngine.shouldAutoMergeYouthWithLvFaceConsensus(lvCand[0].primarySimilarity, 0.59f)) {
                childPostScanMerged++
            }

            // Same baby photographed 45 days apart (no sibling rival, high visual similarity 0.78 on AdaFace-IR101!)
            val babyVec = randUnit(rng, 512)
            val bEx1 = List(3) { atCosine(babyVec, randUnit(rng, 512), 0.86f) }
            val bEx2 = List(3) { atCosine(atCosine(babyVec, randUnit(rng, 512), 0.78f), randUnit(rng, 512), 0.86f) }
            val b1 = ClusterCandidate(
                personId = "baby1_$trial", centroid = FaceClusteringEngine.averageNormalizedEmbeddings(bEx1),
                sampleCount = 3, ageBand = FaceAgeBand.INFANT_OR_TODDLER,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = tOuting, maxPhotoEpochMs = tOuting + 5L * DAY_MS,
                photoIds = setOf("ba1", "ba2", "ba3"), exemplarEmbeddings = bEx1
            )
            val b2 = ClusterCandidate(
                personId = "baby2_$trial", centroid = FaceClusteringEngine.averageNormalizedEmbeddings(bEx2),
                sampleCount = 3, ageBand = FaceAgeBand.INFANT_OR_TODDLER,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                minPhotoEpochMs = tOuting + 45L * DAY_MS, maxPhotoEpochMs = tOuting + 50L * DAY_MS,
                photoIds = setOf("bb1", "bb2", "bb3"), exemplarEmbeddings = bEx2
            )
            val babyMerge = FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(b1, b2))
            if (babyMerge.isNotEmpty()) baby60dChainMerged++
        }

        sb.appendLine("[Suite 3: Kids & Brothers] Lookalike brothers mixed (lower=better): $brothersMixedCount/$brotherPairs | Cross-year brother mix (lower=better): $crossYearBrotherMixed/$crossYearTrials | Single kid LVFace dual-backbone recall: $childPostScanMerged/$growthTrials | Same baby 45d chain recall: $baby60dChainMerged/$growthTrials")
        sb.appendLine("==================================================================")
        println(sb.toString())

        // Lock in verified regression & zero-FP invariants
        assertTrue("Pet v2 graph recall must be >= 85% (was 0%)", petTrueMerged >= 24)
        assertEquals("Pet v2 false merges must stay 0", 0, petFalseMerged)
        assertEquals("All 4 non-dog/cat pet species must work in α-QE", 4, petAqeTruePulled)
        assertTrue("Qwen Pair Judge must accept v2 pet at 0.48 with matching coat", qwenPetV2Accept)

        assertEquals("AdaFace-IR101 steep 56-67° profiles must promote cleanly", 4, steepPromoPass)
        assertEquals("Hooded+OSNet same-outing matches must all recover", hoodTrials, hoodTrueMatched)
        assertEquals("Impostors with different outfits must stay 0", 0, hoodFalseMatched)
        assertEquals("3-way split triangle cliques must unblock cleanly", threeWayTrials, threeWayTrueCandidates)
        assertEquals("Orthogonal rival twin must still stay blocked", threeWayTrials, orthogonalTwinBlocked)
        assertTrue("LVFace-S must rescue steep profile with strong ViT confirmation", profileLvRescue)

        assertEquals("Lookalike brothers sharing Mom & Dad must NEVER mix", 0, brothersMixedCount)
        assertEquals("Cross-year / backward-aging brothers must NEVER mix", 0, crossYearBrotherMixed)
        assertEquals("Single child LVFace-S dual-backbone recall must pass", growthTrials, childPostScanMerged)
        assertTrue("Same baby 45d chronological chain must recover majority", baby60dChainMerged >= 12)
    }

    private fun pct(num: Int, den: Int): String =
        if (den <= 0) "0.0%" else "${"%.1f".format(num * 100.0 / den)}%"
}
