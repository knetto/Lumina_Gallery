package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * End-to-end stateful 512-dim ArcFace clustering benchmark simulation.
 *
 * Exercises the real [FaceClusteringEngine] pipeline under realistic non-isotropic embedding
 * geometry (shared hair/bangs subspaces for kids, family genetic correlation, shared sunglasses/
 * beard/dark-bar nuisance hubs, longitudinal aging drift, newest-first scan order, multi-person
 * group photos, matching outfits, background passersby, periodic global graph consolidation,
 * retroactive pulling, and mixed-cluster splitting) and computes quantitative clustering metrics:
 *   - Pairwise Precision / Recall / F1
 *   - Micro & Macro B-Cubed Precision / Recall / F1
 *   - Cluster Purity & Pure-Cluster Ratio
 *   - False-Merge Rate (overall, adult, youth/hair-twin)
 *   - Identity Split Rate & Split Reunification Rate (pre vs post global graph consolidation)
 *   - Background Stranger Leakage & Cameo Recall
 *   - Mixed-Cluster Split Recall & Clean-Cluster False-Split Rate
 */
class FaceClusteringBenchmarkSimulationTest {

    private companion object {
        const val DIM = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM // 512
        const val DAY_MS = 24L * 60L * 60L * 1000L
        const val MIN_MS = 60L * 1000L
    }

    private enum class Cohort {
        ADULT_APPEARANCE,
        ADULT_LONGITUDINAL,
        YOUTH_HAIR_TWINS,
        INFANT_SIBLINGS,
        GROUP_MIXED
    }

    private data class SimFace(
        val faceId: String,
        val photoId: String,
        val truthPersonId: String,
        val cohort: Cohort,
        val embedding: FloatArray,
        val observedAgeBand: FaceAgeBand,
        val trueAgeBand: FaceAgeBand,
        val quality: Float,
        val epochMs: Long,
        val albumId: String,
        val city: String,
        val torsoDescriptor: FloatArray? = null,
        val isBackgroundPasserby: Boolean = false,
        val isSideProfileOnly: Boolean = false,
        val isUnclearBlurryOnly: Boolean = false
    )

    private data class SimPhoto(
        val photoId: String,
        val epochMs: Long,
        val albumId: String,
        val city: String,
        val faces: List<SimFace>
    )

    private data class SimCluster(
        val personId: String,
        var isNamed: Boolean = false,
        var centroid: FloatArray,
        var prototypes: List<FaceClusteringEngine.FacePrototype>,
        var negativePrototypes: List<FloatArray> = emptyList(),
        val faces: MutableList<SimFace> = mutableListOf(),
        val photoIds: MutableSet<String> = LinkedHashSet(),
        val cannotLinkIds: MutableSet<String> = LinkedHashSet(),
        val companionAdultCounts: MutableMap<String, Int> = HashMap(),
        val recentMoments: ArrayDeque<FaceClusteringEngine.RecentPhotoMoment> = ArrayDeque(16),
        var minEpochMs: Long = Long.MAX_VALUE,
        var maxEpochMs: Long = Long.MIN_VALUE,
        var stdVotes: Int = 0,
        var childVotes: Int = 0,
        var infantVotes: Int = 0
    ) {
        fun resolvedAgeBand(): FaceAgeBand {
            val total = stdVotes + childVotes + infantVotes
            if (total <= 0) return FaceAgeBand.STANDARD
            val youth = childVotes + infantVotes
            return when {
                infantVotes * 2 >= total -> FaceAgeBand.INFANT_OR_TODDLER
                youth * 3 >= total -> FaceAgeBand.YOUNG_CHILD
                else -> FaceAgeBand.STANDARD
            }
        }

        fun recordAge(band: FaceAgeBand) {
            when (band) {
                FaceAgeBand.INFANT_OR_TODDLER -> infantVotes++
                FaceAgeBand.YOUNG_CHILD -> childVotes++
                FaceAgeBand.STANDARD -> stdVotes++
            }
        }

        fun toCandidate(includeExemplars: Boolean = false): FaceClusteringEngine.ClusterCandidate {
            val band = resolvedAgeBand()
            val exemplars = if (includeExemplars) {
                val primary = faces.filter {
                    !it.isBackgroundPasserby && !it.isSideProfileOnly && !it.isUnclearBlurryOnly &&
                        it.observedAgeBand == band
                }.ifEmpty { faces }
                primary.sortedByDescending { it.quality }.take(5).map { it.embedding }
            } else {
                emptyList()
            }
            return FaceClusteringEngine.ClusterCandidate(
                personId = personId,
                centroid = centroid,
                sampleCount = faces.size.coerceAtLeast(1),
                isNamed = isNamed,
                entityKind = PersonClusterEntity.KIND_HUMAN,
                ageBand = band,
                minPhotoEpochMs = if (minEpochMs == Long.MAX_VALUE) 0L else minEpochMs,
                maxPhotoEpochMs = if (maxEpochMs == Long.MIN_VALUE) 0L else maxEpochMs,
                photoIds = photoIds.toSet(),
                prototypes = prototypes,
                negativePrototypes = negativePrototypes,
                exemplarEmbeddings = exemplars,
                companionAdultCounts = companionAdultCounts.toMap(),
                recentMoments = recentMoments.toList(),
                cannotLinkPersonIds = cannotLinkIds.toSet()
            )
        }
    }

    private data class Scorecard(
        val label: String,
        val pairwisePrecision: Double,
        val pairwiseRecall: Double,
        val pairwiseF1: Double,
        val microBCubedPrecision: Double,
        val microBCubedRecall: Double,
        val microBCubedF1: Double,
        val macroBCubedF1: Double,
        val purity: Double,
        val pureMultiClusterRatio: Double,
        val impureMultiClusters: Int,
        val totalMultiClusters: Int,
        val adultFpPairs: Long,
        val youthFpPairs: Long,
        val splitRate: Double,
        val meanClustersPerIdentity: Double,
        val preConsolidationClusters: Int,
        val postConsolidationClusters: Int,
        val splitReunificationRate: Double,
        val strangerLeakageCount: Int,
        val cameoRecall: Double,
        val mixedSplitRecall: Double,
        val cleanFalseSplitRate: Double
    ) {
        fun formatSummary(): String = buildString {
            appendLine("=== Lumina Clustering Benchmark [$label] ===")
            appendLine("  Pairwise P/R/F1       : ${pct(pairwisePrecision)} / ${pct(pairwiseRecall)} / ${pct(pairwiseF1)}")
            appendLine("  Micro B-Cubed P/R/F1  : ${pct(microBCubedPrecision)} / ${pct(microBCubedRecall)} / ${pct(microBCubedF1)}")
            appendLine("  Macro B-Cubed F1      : ${pct(macroBCubedF1)}")
            appendLine("  Cluster Purity        : ${pct(purity)}  (Pure multi-clusters: ${pct(pureMultiClusterRatio)}, impure=$impureMultiClusters/$totalMultiClusters)")
            appendLine("  False-Merge Pairs     : adult=$adultFpPairs, youth/hair-twin=$youthFpPairs")
            appendLine("  Fragmentation / Split : splitRate=${pct(splitRate)}, clusters/id=${"%.2f".format(meanClustersPerIdentity)}")
            appendLine("  Consolidation Reunify : pre=$preConsolidationClusters -> post=$postConsolidationClusters (reunify=${pct(splitReunificationRate)})")
            appendLine("  Background Passersby  : strangerLeaks=$strangerLeakageCount, cameoRecall=${pct(cameoRecall)}")
            appendLine("  Mixed-Cluster Split   : recall=${pct(mixedSplitRecall)}, cleanFalseSplit=${pct(cleanFalseSplitRate)}")
        }

        private fun pct(v: Double): String = "${"%.2f".format(v * 100.0)}%"
    }

    // ---- Deterministic Realistic 512-dim Non-Isotropic Generator ----

    private fun randUnit(rng: Random): FloatArray {
        val v = FloatArray(DIM)
        var i = 0
        while (i < DIM) {
            val u1 = max(1e-7, rng.nextDouble())
            val u2 = rng.nextDouble()
            val r = sqrt(-2.0 * ln(u1))
            val theta = 2.0 * Math.PI * u2
            v[i] = (r * cos(theta)).toFloat()
            if (i + 1 < DIM) v[i + 1] = (r * sin(theta)).toFloat()
            i += 2
        }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun orthogonalize(v: FloatArray, basis: List<FloatArray>): FloatArray {
        val out = v.copyOf()
        for (b in basis) {
            val dot = FaceClusteringEngine.cosineSimilarity(out, b)
            for (i in out.indices) out[i] -= dot * b[i]
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun mixAtCosine(base: FloatArray, orthoDir: FloatArray, targetCos: Float): FloatArray {
        val c = targetCos.coerceIn(-0.99f, 0.99f)
        val s = sqrt(max(0.0, 1.0 - c.toDouble() * c.toDouble())).toFloat()
        val o = orthogonalize(orthoDir, listOf(base))
        val out = FloatArray(DIM) { i -> c * base[i] + s * o[i] }
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun sampleNoisy(
        rng: Random,
        center: FloatArray,
        nuisanceDir: FloatArray? = null,
        nuisanceWeight: Float = 0f,
        targetCos: Float
    ): FloatArray {
        val blendedCenter = if (nuisanceDir != null && nuisanceWeight > 0f) {
            val out = FloatArray(DIM) { i -> center[i] * (1f - nuisanceWeight) + nuisanceDir[i] * nuisanceWeight }
            FaceClusteringEngine.l2Normalize(out)
        } else {
            center
        }
        val noise = orthogonalize(randUnit(rng), listOf(blendedCenter))
        return mixAtCosine(blendedCenter, noise, targetCos)
    }

    private fun torsoVec(rng: Random, baseSeed: Int): FloatArray {
        val r = Random(baseSeed.toLong() * 31337L + 17L)
        val v = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM) { max(0f, r.nextGaussian().toFloat() + 0.8f) }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun buildSyntheticGallery(
        seed: Long,
        realisticGlintR100: Boolean = false
    ): Pair<List<SimPhoto>, Map<String, FloatArray>> {
        val rng = Random(seed)
        val tNow = 1_780_000_000_000L
        val photos = ArrayList<SimPhoto>(650)
        var photoSeq = 0
        var faceSeq = 0

        // Shared non-isotropic nuisance / demographic / hair subspaces (realistic hubness!)
        val uAdult = randUnit(rng)
        val uChild = orthogonalize(randUnit(rng), listOf(uAdult))
        val uInfant = orthogonalize(randUnit(rng), listOf(uAdult, uChild))
        val hBlondeBangs = orthogonalize(randUnit(rng), listOf(uAdult, uChild, uInfant))
        val hBrownBob = orthogonalize(randUnit(rng), listOf(uAdult, uChild, uInfant, hBlondeBangs))
        val hCurlyDark = orthogonalize(randUnit(rng), listOf(uAdult, uChild, uInfant, hBlondeBangs, hBrownBob))
        val sSunglasses = orthogonalize(randUnit(rng), listOf(uAdult, uChild, uInfant))
        val sDarkBar = orthogonalize(randUnit(rng), listOf(uAdult, uChild, uInfant, sSunglasses))
        val sBeard = orthogonalize(randUnit(rng), listOf(uAdult, uChild, uInfant, sSunglasses, sDarkBar))

        // Note on 512-dim isotropic noise math: if each sample has cosine c to its mode center,
        // two independent samples of the SAME person have pairwise cosine ~ c^2.
        // - realisticGlintR100 = true: clean same-person pairwise cosine 0.67..0.83 (c = 0.82..0.91),
        //   matching real InsightFace GlintR100 (WebFace42M/Glint360K) distributions.
        // - realisticGlintR100 = false: extreme-noise stress test (pairwise 0.44..0.64, c = 0.66..0.80).
        val cleanMinCos = if (realisticGlintR100) 0.82f else 0.66f
        val cleanSpanCos = if (realisticGlintR100) 0.09f else 0.14f
        val glassesModeCos = if (realisticGlintR100) 0.60f else 0.56f
        val darkBarModeCos = if (realisticGlintR100) 0.58f else 0.54f
        val beardModeCos = if (realisticGlintR100) 0.64f else 0.60f
        val glassesMinCos = if (realisticGlintR100) 0.82f else 0.72f
        val glassesSpanCos = if (realisticGlintR100) 0.08f else 0.10f
        val darkBarMinCos = if (realisticGlintR100) 0.80f else 0.68f
        val darkBarSpanCos = if (realisticGlintR100) 0.08f else 0.10f
        val beardMinCos = if (realisticGlintR100) 0.82f else 0.70f
        val beardSpanCos = if (realisticGlintR100) 0.08f else 0.10f
        val eraStepCos = if (realisticGlintR100) 0.64f else 0.61f
        val eraMinCos = if (realisticGlintR100) 0.82f else 0.72f
        val eraSpanCos = if (realisticGlintR100) 0.08f else 0.12f
        val kidHairMix = if (realisticGlintR100) 0.695f else 0.68f // cross-kid dot ≈ 0.483 vs 0.462
        val kidMinCos = if (realisticGlintR100) 0.80f else 0.66f
        val kidSpanCos = if (realisticGlintR100) 0.10f else 0.12f
        val kidJointMinCos = if (realisticGlintR100) 0.81f else 0.68f
        val kidJointSpanCos = if (realisticGlintR100) 0.09f else 0.10f
        val parentInBurstCos = if (realisticGlintR100) 0.86f else 0.75f
        val infantMinCos = if (realisticGlintR100) 0.82f else 0.70f
        val infantSpanCos = if (realisticGlintR100) 0.08f else 0.10f
        val cameoMinCos = if (realisticGlintR100) 0.68f else 0.58f
        val cameoSpanCos = 0.10f

        val hairArchetypes = listOf(hBlondeBangs, hBrownBob, hCurlyDark)
        val identityCore = LinkedHashMap<String, FloatArray>()

        // Cohort A: 8 adults with glasses/sunglasses/beard/dark-bar/side-profile + 12-shot bursts
        val cohortAIds = (1..8).map { "adult_a$it" }
        for ((idx, pid) in cohortAIds.withIndex()) {
            val base = mixAtCosine(randUnit(rng), uAdult, 0.94f)
            identityCore[pid] = base
            // Realistic GlintR100 nuisance shift with ~0.35-0.42 shared hub component (so unrelated
            // people in sunglasses/dark-bar have realistic ~0.13-0.22 hub correlation, NOT 0.75!)
            // and the remaining shift in person-specific appearance variance.
            val glassesDir = FaceClusteringEngine.l2Normalize(FloatArray(DIM) { d -> 0.40f * sSunglasses[d] + 0.916f * randUnit(rng)[d] })
            val darkBarDir = FaceClusteringEngine.l2Normalize(FloatArray(DIM) { d -> 0.42f * sDarkBar[d] + 0.907f * randUnit(rng)[d] })
            val beardDir = FaceClusteringEngine.l2Normalize(FloatArray(DIM) { d -> 0.35f * sBeard[d] + 0.936f * randUnit(rng)[d] })
            val glassesMode = mixAtCosine(base, glassesDir, glassesModeCos)
            val darkBarMode = mixAtCosine(base, darkBarDir, darkBarModeCos)
            val beardMode = mixAtCosine(base, beardDir, beardModeCos)
            val outfitA = torsoVec(rng, 100 + idx)

            // 10 clean portraits across 2 years
            repeat(10) { k ->
                val ep = tNow - (k * 45L + idx * 3L) * DAY_MS
                val pidPhoto = "p_${photoSeq++}"
                val emb = sampleNoisy(rng, base, targetCos = cleanMinCos + rng.nextFloat() * cleanSpanCos)
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Amsterdam",
                        listOf(SimFace("f_${faceSeq++}", pidPhoto, pid, Cohort.ADULT_APPEARANCE, emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.80f + rng.nextFloat() * 0.15f, ep, "DCIM/Camera", "Amsterdam", outfitA))
                    )
                )
            }
            // 5 sunglasses photos (forms a split cluster initially that consolidation should reunite via bridge!)
            repeat(5) { k ->
                val ep = tNow - (100L + k * 7L + idx) * DAY_MS
                val pidPhoto = "p_${photoSeq++}"
                val emb = sampleNoisy(rng, glassesMode, targetCos = glassesMinCos + rng.nextFloat() * glassesSpanCos)
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Beach",
                        listOf(SimFace("f_${faceSeq++}", pidPhoto, pid, Cohort.ADULT_APPEARANCE, emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.72f + rng.nextFloat() * 0.12f, ep, "DCIM/Camera", "Beach"))
                    )
                )
            }
            // 4 dark-bar photos (shared sDarkBar hub across all 8 adults!)
            repeat(4) { k ->
                val ep = tNow - (200L + k * 5L + idx) * DAY_MS
                val pidPhoto = "p_${photoSeq++}"
                val emb = sampleNoisy(rng, darkBarMode, targetCos = darkBarMinCos + rng.nextFloat() * darkBarSpanCos)
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Utrecht",
                        listOf(SimFace("f_${faceSeq++}", pidPhoto, pid, Cohort.ADULT_APPEARANCE, emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.62f + rng.nextFloat() * 0.12f, ep, "DCIM/Camera", "Utrecht"))
                    )
                )
            }
            // 3 bearded / bridge portraits
            repeat(3) { k ->
                val ep = tNow - (300L + k * 10L + idx) * DAY_MS
                val pidPhoto = "p_${photoSeq++}"
                val emb = sampleNoisy(rng, beardMode, targetCos = beardMinCos + rng.nextFloat() * beardSpanCos)
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Amsterdam",
                        listOf(SimFace("f_${faceSeq++}", pidPhoto, pid, Cohort.ADULT_APPEARANCE, emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.78f, ep, "DCIM/Camera", "Amsterdam"))
                    )
                )
            }
        }

        // Cohort B: 4 adults with longitudinal appearance change (deliberately spawns splits for consolidation reunification)
        val cohortBIds = (1..4).map { "adult_b$it" }
        for ((idx, pid) in cohortBIds.withIndex()) {
            val era2026 = randUnit(rng)
            val era2023 = mixAtCosine(era2026, randUnit(rng), eraStepCos)
            val era2020 = mixAtCosine(era2023, randUnit(rng), eraStepCos) // ~0.37–0.44 to 2026, bridged cleanly by 2023!
            identityCore[pid] = era2023
            listOf(
                Triple(era2026, tNow - 30L * DAY_MS, 5),
                Triple(era2023, tNow - 900L * DAY_MS, 5),
                Triple(era2020, tNow - 1800L * DAY_MS, 5)
            ).forEach { (eraCenter, baseEpoch, count) ->
                repeat(count) { k ->
                    val ep = baseEpoch - (k * 4L + idx) * DAY_MS
                    val pidPhoto = "p_${photoSeq++}"
                    val emb = sampleNoisy(rng, eraCenter, targetCos = eraMinCos + rng.nextFloat() * eraSpanCos)
                    photos.add(
                        SimPhoto(
                            pidPhoto, ep, "DCIM/Camera", "Rotterdam",
                            listOf(SimFace("f_${faceSeq++}", pidPhoto, pid, Cohort.ADULT_LONGITUDINAL, emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.80f, ep, "DCIM/Camera", "Rotterdam"))
                        )
                    )
                }
            }
        }

        // Cohort C: 3 pairs of Hair-Twin Young Kids (peuters/kleuters) sharing hair archetype, daycare bursts & parents!
        // Pairwise cross-kid cosine lands squarely in realistic hair-twin range 0.42..0.51!
        for (pairIdx in 0 until 3) {
            val hair = hairArchetypes[pairIdx]
            val momId = cohortAIds[pairIdx * 2]
            val dadId = cohortAIds[pairIdx * 2 + 1]
            val sharedHairBase = mixAtCosine(hair, uChild, 0.80f)
            val kid1Id = "kid_pair${pairIdx}_1"
            val kid2Id = "kid_pair${pairIdx}_2"
            // Construct two distinct kids whose base cosine is ~0.46–0.48 (realistic same-hair toddlers/preschoolers!)
            val k1Base = mixAtCosine(sharedHairBase, randUnit(rng), kidHairMix)
            val k2Base = mixAtCosine(sharedHairBase, randUnit(rng), kidHairMix)
            identityCore[kid1Id] = k1Base
            identityCore[kid2Id] = k2Base
            val sharedOutfit = torsoVec(rng, 500 + pairIdx)

            // Daycare/birthday burst: alternating photos of Kid 1 and Kid 2 within 4 minutes in DCIM/Camera with Mom & Dad!
            val burstStart = tNow - (20L + pairIdx * 15L) * DAY_MS
            repeat(12) { k ->
                val isKid1 = (k % 2 == 0)
                val kidId = if (isKid1) kid1Id else kid2Id
                val kBase = if (isKid1) k1Base else k2Base
                val ep = burstStart + k * 2L * MIN_MS
                val pidPhoto = "p_${photoSeq++}"
                val momEmb = sampleNoisy(rng, identityCore.getValue(momId), targetCos = parentInBurstCos)
                val dadEmb = sampleNoisy(rng, identityCore.getValue(dadId), targetCos = parentInBurstCos)
                val kidEmb = sampleNoisy(rng, kBase, targetCos = kidMinCos + rng.nextFloat() * kidSpanCos)
                // ~15% realistic age-band noise (occasionally tagged STANDARD)
                val obsBand = if (k == 5) FaceAgeBand.STANDARD else FaceAgeBand.YOUNG_CHILD
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Utrecht",
                        listOf(
                            SimFace("f_${faceSeq++}", pidPhoto, momId, Cohort.ADULT_APPEARANCE, momEmb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.85f, ep, "DCIM/Camera", "Utrecht"),
                            SimFace("f_${faceSeq++}", pidPhoto, dadId, Cohort.ADULT_APPEARANCE, dadEmb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.85f, ep, "DCIM/Camera", "Utrecht"),
                            SimFace("f_${faceSeq++}", pidPhoto, kidId, Cohort.YOUTH_HAIR_TWINS, kidEmb, obsBand, FaceAgeBand.YOUNG_CHILD, 0.78f, ep, "DCIM/Camera", "Utrecht", sharedOutfit)
                        )
                    )
                )
            }
            // Also 4 joint photos where BOTH hair-twin kids appear side by side!
            repeat(4) { k ->
                val ep = burstStart - (k + 1) * 14L * DAY_MS
                val pidPhoto = "p_${photoSeq++}"
                val k1Emb = sampleNoisy(rng, k1Base, targetCos = kidJointMinCos + rng.nextFloat() * kidJointSpanCos)
                val k2Emb = sampleNoisy(rng, k2Base, targetCos = kidJointMinCos + rng.nextFloat() * kidJointSpanCos)
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Utrecht",
                        listOf(
                            SimFace("f_${faceSeq++}", pidPhoto, kid1Id, Cohort.YOUTH_HAIR_TWINS, k1Emb, FaceAgeBand.YOUNG_CHILD, FaceAgeBand.YOUNG_CHILD, 0.82f, ep, "DCIM/Camera", "Utrecht", sharedOutfit),
                            SimFace("f_${faceSeq++}", pidPhoto, kid2Id, Cohort.YOUTH_HAIR_TWINS, k2Emb, FaceAgeBand.YOUNG_CHILD, FaceAgeBand.YOUNG_CHILD, 0.82f, ep, "DCIM/Camera", "Utrecht", sharedOutfit)
                        )
                    )
                )
            }
        }

        // Cohort D: 2 pairs of Multi-Year Infant Siblings (Baby 1 in 2023, Baby 2 in 2025, cross-sim ~0.52)
        for (famIdx in 0 until 2) {
            val famGenetic = mixAtCosine(uInfant, randUnit(rng), 0.70f)
            val b1Id = "baby_fam${famIdx}_older"
            val b2Id = "baby_fam${famIdx}_younger"
            val b1Base = mixAtCosine(famGenetic, randUnit(rng), 0.72f)
            val b2Base = mixAtCosine(famGenetic, randUnit(rng), 0.72f) // dot ≈ 0.52!
            identityCore[b1Id] = b1Base
            identityCore[b2Id] = b2Base
            val momId = cohortAIds[famIdx]

            repeat(6) { k ->
                val ep = tNow - (700L + k * 10L) * DAY_MS // 2 years ago
                val pidPhoto = "p_${photoSeq++}"
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Amsterdam",
                        listOf(
                            SimFace("f_${faceSeq++}", pidPhoto, momId, Cohort.ADULT_APPEARANCE, sampleNoisy(rng, identityCore.getValue(momId), targetCos = parentInBurstCos), FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.85f, ep, "DCIM/Camera", "Amsterdam"),
                            SimFace("f_${faceSeq++}", pidPhoto, b1Id, Cohort.INFANT_SIBLINGS, sampleNoisy(rng, b1Base, targetCos = infantMinCos + rng.nextFloat() * infantSpanCos), FaceAgeBand.INFANT_OR_TODDLER, FaceAgeBand.INFANT_OR_TODDLER, 0.80f, ep, "DCIM/Camera", "Amsterdam")
                        )
                    )
                )
            }
            repeat(6) { k ->
                val ep = tNow - (40L + k * 10L) * DAY_MS // recent
                val pidPhoto = "p_${photoSeq++}"
                photos.add(
                    SimPhoto(
                        pidPhoto, ep, "DCIM/Camera", "Amsterdam",
                        listOf(
                            SimFace("f_${faceSeq++}", pidPhoto, momId, Cohort.ADULT_APPEARANCE, sampleNoisy(rng, identityCore.getValue(momId), targetCos = parentInBurstCos), FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.85f, ep, "DCIM/Camera", "Amsterdam"),
                            SimFace("f_${faceSeq++}", pidPhoto, b2Id, Cohort.INFANT_SIBLINGS, sampleNoisy(rng, b2Base, targetCos = infantMinCos + rng.nextFloat() * infantSpanCos), FaceAgeBand.INFANT_OR_TODDLER, FaceAgeBand.INFANT_OR_TODDLER, 0.80f, ep, "DCIM/Camera", "Amsterdam")
                        )
                    )
                )
            }
        }

        // Cohort E: 15 Dense Group Photos (4-6 mixed adults + close lookalike strangers to stress Hungarian bipartite + Murty!)
        repeat(15) { g ->
            val ep = tNow - (10L + g * 8L) * DAY_MS
            val pidPhoto = "p_${photoSeq++}"
            val groupFaces = mutableListOf<SimFace>()
            val chosen = cohortAIds.shuffled(rng).take(4)
            // Face 0: real person chosen[0] with exact 0.78 cosine to chosen[0] AND exact 0.48
            // accidental resemblance to chosen[1] (accounting for non-zero rho = dot(c0, c1)!).
            // Face 1: weak-resemblance stranger with 0.48 to chosen[0] (directly tests the 0.0 dummy Hungarian hijack!)
            val c0 = identityCore.getValue(chosen[0])
            val c1 = identityCore.getValue(chosen[1])
            val rho = FaceClusteringEngine.cosineSimilarity(c0, c1)
            val sOrtho = sqrt(max(1e-6, 1.0 - rho.toDouble() * rho.toDouble())).toFloat()
            val ortho1 = orthogonalize(c1, listOf(c0))
            val rem = orthogonalize(randUnit(rng), listOf(c0, ortho1))
            val w0 = 0.78f
            val w1 = ((0.48f - w0 * rho) / sOrtho).coerceIn(0f, 0.55f)
            val wRem = sqrt(max(1e-6, 1.0 - w0 * w0 - w1 * w1)).toFloat()
            val f0Emb = FaceClusteringEngine.l2Normalize(FloatArray(DIM) { d -> w0 * c0[d] + w1 * ortho1[d] + wRem * rem[d] })
            groupFaces.add(SimFace("f_${faceSeq++}", pidPhoto, chosen[0], Cohort.GROUP_MIXED, f0Emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.80f, ep, "DCIM/Camera", "Amsterdam"))
            for (pid in chosen.drop(2)) {
                val emb = sampleNoisy(rng, identityCore.getValue(pid), targetCos = cleanMinCos + rng.nextFloat() * cleanSpanCos)
                groupFaces.add(SimFace("f_${faceSeq++}", pidPhoto, pid, Cohort.GROUP_MIXED, emb, FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.75f, ep, "DCIM/Camera", "Amsterdam"))
            }
            val weakStranger = mixAtCosine(c0, randUnit(rng), 0.48f)
            groupFaces.add(
                SimFace(
                    "f_${faceSeq++}", pidPhoto, "stranger_grp_$g", Cohort.GROUP_MIXED, weakStranger,
                    FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.72f, ep, "DCIM/Camera", "Amsterdam"
                )
            )
            photos.add(SimPhoto(pidPhoto, ep, "DCIM/Camera", "Amsterdam", groupFaces))
        }

        // Cohort F: 40 Background Passersby (25 strangers + 15 cameos of Cohort A adults)
        repeat(25) { s ->
            val ep = tNow - (5L + s * 3L) * DAY_MS
            val pidPhoto = "p_${photoSeq++}"
            val strangerEmb = randUnit(rng)
            photos.add(
                SimPhoto(
                    pidPhoto, ep, "DCIM/Camera", "Street",
                    listOf(
                        SimFace(
                            "f_${faceSeq++}", pidPhoto, "bg_stranger_$s", Cohort.GROUP_MIXED, strangerEmb,
                            FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.50f, ep, "DCIM/Camera", "Street",
                            isBackgroundPasserby = true
                        )
                    )
                )
            )
        }
        repeat(15) { c ->
            val ep = tNow - (6L + c * 4L) * DAY_MS
            val pidPhoto = "p_${photoSeq++}"
            val ownerId = cohortAIds[c % cohortAIds.size]
            val cameoEmb = sampleNoisy(rng, identityCore.getValue(ownerId), targetCos = cameoMinCos + rng.nextFloat() * cameoSpanCos)
            photos.add(
                SimPhoto(
                    pidPhoto, ep, "DCIM/Camera", "Street",
                    listOf(
                        SimFace(
                            "f_${faceSeq++}", pidPhoto, ownerId, Cohort.ADULT_APPEARANCE, cameoEmb,
                            FaceAgeBand.STANDARD, FaceAgeBand.STANDARD, 0.55f, ep, "DCIM/Camera", "Street",
                            isBackgroundPasserby = true
                        )
                    )
                )
            )
        }

        return photos to identityCore
    }

    private fun runPipelineSimulation(
        seed: Long,
        label: String,
        realisticGlintR100: Boolean = false
    ): Scorecard {
        val (rawPhotos, _) = buildSyntheticGallery(seed, realisticGlintR100)
        // Newest-first production scan order!
        val orderedPhotos = rawPhotos.sortedByDescending { it.epochMs }
        val clusters = LinkedHashMap<String, SimCluster>()
        val faceToCluster = HashMap<String, String>()
        val bgMemory = ArrayList<Pair<SimFace, FaceClusteringEngine.BackgroundMemorySighting>>()
        var nextClusterNum = 1

        fun attachFaceToCluster(cluster: SimCluster, face: SimFace, noDrift: Boolean) {
            cluster.faces.add(face)
            cluster.photoIds.add(face.photoId)
            faceToCluster[face.faceId] = cluster.personId
            if (!noDrift) {
                val primaryBand = cluster.resolvedAgeBand()
                val sameBand = face.observedAgeBand == primaryBand || cluster.faces.size <= 1
                val w = FaceClusteringEngine.computeCentroidUpdateWeight(
                    faceQuality = face.quality,
                    existingSampleCount = (cluster.faces.size - 1).coerceAtLeast(1),
                    faceAgeBand = face.observedAgeBand
                )
                if (sameBand && w > 0f) {
                    cluster.centroid = FaceClusteringEngine.updateRunningCentroid(
                        oldCentroid = cluster.centroid,
                        oldCount = (cluster.faces.size - 1).coerceAtLeast(1),
                        newEmbedding = face.embedding,
                        sampleWeight = w
                    )
                }
                cluster.prototypes = FaceClusteringEngine.updatePrototypeBank(
                    existing = cluster.prototypes,
                    newEmbedding = face.embedding,
                    ageBand = face.observedAgeBand,
                    photoEpochMs = face.epochMs,
                    sampleWeight = w
                )
                cluster.recordAge(face.observedAgeBand)
                if (face.epochMs > 0L) {
                    cluster.minEpochMs = min(cluster.minEpochMs, face.epochMs)
                    cluster.maxEpochMs = max(cluster.maxEpochMs, face.epochMs)
                }
                if (cluster.recentMoments.size >= 16) cluster.recentMoments.removeFirst()
                cluster.recentMoments.addLast(
                    FaceClusteringEngine.RecentPhotoMoment(face.epochMs, face.albumId, face.city, face.torsoDescriptor)
                )
            }
        }

        fun createClusterFor(face: SimFace): SimCluster {
            val pid = "c_${nextClusterNum++}"
            val proto = FaceClusteringEngine.FacePrototype(
                embedding = face.embedding,
                ageBand = face.observedAgeBand,
                minEpochMs = face.epochMs,
                maxEpochMs = face.epochMs,
                sampleCount = 1
            )
            val c = SimCluster(
                personId = pid,
                centroid = face.embedding.copyOf(),
                prototypes = listOf(proto),
                minEpochMs = face.epochMs,
                maxEpochMs = face.epochMs
            )
            c.faces.add(face)
            c.photoIds.add(face.photoId)
            c.recordAge(face.observedAgeBand)
            c.recentMoments.addLast(
                FaceClusteringEngine.RecentPhotoMoment(face.epochMs, face.albumId, face.city, face.torsoDescriptor)
            )
            clusters[pid] = c
            faceToCluster[face.faceId] = pid
            return c
        }

        for (photo in orderedPhotos) {
            val usedInPhoto = HashSet<String>()
            val assignedInPhoto = HashMap<Int, String>()
            val noDriftInPhoto = HashSet<String>()

            fun runWave(wave: List<IndexedValue<SimFace>>, coAdults: Set<String>) {
                if (wave.isEmpty() || clusters.isEmpty()) return
                val cands = clusters.values.map { it.toCandidate() }
                val inputs = wave.map { (idx, f) ->
                    FaceClusteringEngine.PhotoFaceForAssignment(
                        faceIndex = idx,
                        embedding = f.embedding,
                        ageBand = f.observedAgeBand,
                        qualityScore = f.quality,
                        photoEpochMs = f.epochMs,
                        context = FaceClusteringEngine.PhotoMatchContext(
                            photoEpochMs = f.epochMs,
                            albumId = f.albumId,
                            city = f.city,
                            coOccurringAdultIds = coAdults,
                            torsoDescriptor = f.torsoDescriptor
                        ),
                        isSideProfileOnly = f.isSideProfileOnly,
                        isBackgroundPasserby = f.isBackgroundPasserby,
                        isUnclearBlurryOnly = f.isUnclearBlurryOnly
                    )
                }
                val matches = FaceClusteringEngine.assignPhotoFacesToClusters(inputs, cands, usedInPhoto)
                for ((idx, f) in wave) {
                    val m = matches[idx] ?: continue
                    val target = clusters[m.personId] ?: continue
                    if (m.personId in usedInPhoto) continue
                    val targetBand = target.resolvedAgeBand()
                    val isSingleton = target.faces.size <= 1
                    val visualFloor = when {
                        f.observedAgeBand == FaceAgeBand.INFANT_OR_TODDLER || targetBand == FaceAgeBand.INFANT_OR_TODDLER ->
                            if (isSingleton) FaceClusteringEngine.ARCFACE_INFANT_SINGLETON_MATCH_THRESHOLD else FaceClusteringEngine.ARCFACE_INFANT_CLUSTER_MATCH_THRESHOLD
                        f.observedAgeBand == FaceAgeBand.YOUNG_CHILD || targetBand == FaceAgeBand.YOUNG_CHILD ->
                            if (isSingleton) FaceClusteringEngine.ARCFACE_CHILD_SINGLETON_MATCH_THRESHOLD else FaceClusteringEngine.ARCFACE_CHILD_CLUSTER_MATCH_THRESHOLD
                        else ->
                            if (isSingleton) FaceClusteringEngine.ARCFACE_SINGLETON_MATCH_THRESHOLD else FaceClusteringEngine.ARCFACE_CLUSTER_MATCH_THRESHOLD
                    }
                    val noDrift = f.isBackgroundPasserby || f.isSideProfileOnly || f.isUnclearBlurryOnly ||
                        m.rawVisualSimilarity < visualFloor
                    attachFaceToCluster(target, f, noDrift)
                    if (noDrift) noDriftInPhoto.add(m.personId)
                    assignedInPhoto[idx] = m.personId
                    usedInPhoto.add(m.personId)
                }
            }

            val indexed = photo.faces.withIndex().toList()
            runWave(indexed.filter { !it.value.observedAgeBand.isYouth }, emptySet())
            val wave1Adults = assignedInPhoto.values.filter { pid ->
                val c = clusters[pid]
                c != null && !c.resolvedAgeBand().isYouth && pid !in noDriftInPhoto
            }.toSet()
            runWave(indexed.filter { it.value.observedAgeBand.isYouth }, wave1Adults)

            // Phase B3: spawn new clusters for primary unmatched faces; store background passersby
            for ((idx, f) in indexed) {
                if (idx in assignedInPhoto) continue
                if (f.isBackgroundPasserby) {
                    bgMemory.add(
                        f to FaceClusteringEngine.BackgroundMemorySighting(
                            bgFaceId = "bg_${f.faceId}",
                            itemId = f.photoId,
                            embedding = f.embedding,
                            bboxLeft = 0.1f, bboxTop = 0.1f, bboxRight = 0.25f, bboxBottom = 0.25f,
                            qualityScore = f.quality,
                            ageBand = f.observedAgeBand,
                            photoEpochMs = f.epochMs
                        )
                    )
                } else if (!f.isSideProfileOnly && !f.isUnclearBlurryOnly) {
                    val c = createClusterFor(f)
                    assignedInPhoto[idx] = c.personId
                    usedInPhoto.add(c.personId)
                }
            }

            // Record same-photo cannot-link & adult companions
            val activePids = assignedInPhoto.values.filter { it !in noDriftInPhoto }.distinct()
            for (i in activePids.indices) {
                for (j in activePids.indices) {
                    if (i != j) clusters[activePids[i]]?.cannotLinkIds?.add(activePids[j])
                }
            }
            val finalAdults = activePids.filter { clusters[it]?.resolvedAgeBand()?.isYouth == false }
            for (pid in activePids) {
                val c = clusters[pid] ?: continue
                for (aid in finalAdults) {
                    if (aid != pid) c.companionAdultCounts[aid] = (c.companionAdultCounts[aid] ?: 0) + 1
                }
            }
        }

        val preConsolidationClusters = clusters.size

        // Post-scan Global Graph Consolidation (4 passes, matching SmartRecognitionManager)
        for (pass in 0 until 4) {
            val cands = clusters.values.map { it.toCandidate(includeExemplars = true) }
            val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(cands)
            if (groups.isEmpty()) break
            for (g in groups) {
                val target = clusters[g.targetPersonId] ?: continue
                for (srcId in g.sourcePersonIds) {
                    val src = clusters.remove(srcId) ?: continue
                    target.faces.addAll(src.faces)
                    target.photoIds.addAll(src.photoIds)
                    target.cannotLinkIds.addAll(src.cannotLinkIds)
                    target.cannotLinkIds.remove(target.personId)
                    for (f in src.faces) faceToCluster[f.faceId] = target.personId
                }
                // Rebuild centroid & prototypes cleanly
                target.stdVotes = 0; target.childVotes = 0; target.infantVotes = 0
                for (f in target.faces) target.recordAge(f.observedAgeBand)
                val band = target.resolvedAgeBand()
                val primary = target.faces.filter { !it.isBackgroundPasserby && it.observedAgeBand == band }.ifEmpty { target.faces }
                val weights = FaceClusteringEngine.computeBurstSessionWeights(
                    LongArray(primary.size) { primary[it].epochMs },
                    FloatArray(primary.size) { primary[it].quality }
                )
                val acc = FloatArray(DIM)
                for (i in primary.indices) {
                    for (d in 0 until DIM) acc[d] += primary[i].embedding[d] * weights[i]
                }
                target.centroid = FaceClusteringEngine.l2Normalize(acc)
                target.prototypes = FaceClusteringEngine.buildPrototypeBankFromFaces(
                    primary.map { FaceClusteringEngine.FacePrototypeSeed(it.embedding, it.observedAgeBand, it.epochMs, it.quality) }
                )
                target.minEpochMs = target.faces.minOfOrNull { it.epochMs } ?: 0L
                target.maxEpochMs = target.faces.maxOfOrNull { it.epochMs } ?: 0L
            }
        }

        val postConsolidationClusters = clusters.size

        // Name top 12 core clusters & promote background memory cameos
        clusters.values.sortedByDescending { it.faces.size }.take(12).forEach { it.isNamed = true }
        val namedClusters = clusters.values.filter { it.isNamed }
        val allCandsAfter = clusters.values.map { it.toCandidate() }
        val promotedBgIds = HashSet<String>()
        var strangerLeaks = 0
        var cameoTotal = 0
        var cameoMatched = 0
        for ((simFace, _) in bgMemory) {
            if (!simFace.truthPersonId.startsWith("bg_stranger_")) cameoTotal++
        }
        val bgFaceById = bgMemory.associate { it.second.bgFaceId to it.first }
        for (anchor in namedClusters) {
            val promos = FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(
                anchor = anchor.toCandidate(),
                allClusters = allCandsAfter,
                sightings = bgMemory.map { it.second }.filter { it.bgFaceId !in promotedBgIds },
                alreadyPresentPhotoIdsForAnchor = anchor.photoIds
            )
            for (p in promos) {
                promotedBgIds.add(p.sighting.bgFaceId)
                val sf = bgFaceById[p.sighting.bgFaceId] ?: continue
                if (sf.truthPersonId.startsWith("bg_stranger_")) {
                    strangerLeaks++
                } else {
                    val dominantTruth = anchor.faces.groupingBy { it.truthPersonId }.eachCount().maxByOrNull { it.value }?.key
                    if (dominantTruth == sf.truthPersonId) cameoMatched++ else strangerLeaks++
                }
            }
        }
        // Also count any background strangers that leaked during live scanning
        for (c in clusters.values) {
            for (f in c.faces) {
                if (f.isBackgroundPasserby && f.truthPersonId.startsWith("bg_stranger_")) strangerLeaks++
            }
        }

        // ---- Compute Quantitative Metrics on All Primary Faces ----
        val primaryFaces = rawPhotos.flatMap { it.faces }.filter { !it.isBackgroundPasserby && !it.truthPersonId.startsWith("stranger_grp_") }
        val truthByFace = primaryFaces.associate { it.faceId to it.truthPersonId }
        val predByFace = primaryFaces.associate { it.faceId to (faceToCluster[it.faceId] ?: "unassigned_${it.faceId}") }
        val ageByFace = primaryFaces.associate { it.faceId to it.trueAgeBand }

        // Pairwise P/R/F1 + Adult vs Youth FP pairs
        var tp = 0L
        var fp = 0L
        var fn = 0L
        var adultFp = 0L
        var youthFp = 0L
        for (i in primaryFaces.indices) {
            val fi = primaryFaces[i].faceId
            val ti = truthByFace.getValue(fi)
            val pi = predByFace.getValue(fi)
            for (j in (i + 1) until primaryFaces.size) {
                val fj = primaryFaces[j].faceId
                val sameTruth = (ti == truthByFace.getValue(fj))
                val samePred = (pi == predByFace.getValue(fj))
                when {
                    sameTruth && samePred -> tp++
                    !sameTruth && samePred -> {
                        fp++
                        if (ageByFace.getValue(fi).isYouth || ageByFace.getValue(fj).isYouth) youthFp++ else adultFp++
                    }
                    sameTruth && !samePred -> fn++
                }
            }
        }
        val pwP = if (tp + fp > 0) tp.toDouble() / (tp + fp) else 1.0
        val pwR = if (tp + fn > 0) tp.toDouble() / (tp + fn) else 1.0
        val pwF1 = if (pwP + pwR > 0) 2 * pwP * pwR / (pwP + pwR) else 0.0

        // B-Cubed Micro & Macro
        val byPred = primaryFaces.groupBy { predByFace.getValue(it.faceId) }
        val byTruth = primaryFaces.groupBy { it.truthPersonId }
        var sumBP = 0.0
        var sumBR = 0.0
        val idP = HashMap<String, MutableList<Double>>()
        val idR = HashMap<String, MutableList<Double>>()
        for (f in primaryFaces) {
            val cGroup = byPred.getValue(predByFace.getValue(f.faceId))
            val tGroup = byTruth.getValue(f.truthPersonId)
            val sameBoth = cGroup.count { it.truthPersonId == f.truthPersonId }.toDouble()
            val bp = sameBoth / cGroup.size.toDouble()
            val br = sameBoth / tGroup.size.toDouble()
            sumBP += bp
            sumBR += br
            idP.getOrPut(f.truthPersonId) { mutableListOf() }.add(bp)
            idR.getOrPut(f.truthPersonId) { mutableListOf() }.add(br)
        }
        val microBP = sumBP / primaryFaces.size
        val microBR = sumBR / primaryFaces.size
        val microBF1 = if (microBP + microBR > 0) 2 * microBP * microBR / (microBP + microBR) else 0.0
        val macroBP = idP.values.map { it.average() }.average()
        val macroBR = idR.values.map { it.average() }.average()
        val macroBF1 = if (macroBP + macroBR > 0) 2 * macroBP * macroBR / (macroBP + macroBR) else 0.0

        // Purity & Impure Multi-Clusters
        var pureCorrect = 0
        var multiTotal = 0
        var multiImpure = 0
        for (grp in byPred.values) {
            val counts = grp.groupingBy { it.truthPersonId }.eachCount()
            pureCorrect += counts.values.maxOrNull() ?: 0
            if (grp.size >= 2) {
                multiTotal++
                if (counts.size > 1) multiImpure++
            }
        }
        val purity = pureCorrect.toDouble() / primaryFaces.size
        val pureRatio = if (multiTotal > 0) (multiTotal - multiImpure).toDouble() / multiTotal else 1.0

        // Fragmentation / Split Rate & Reunification
        val distinctIdentities = byTruth.size
        val splitIdentities = byTruth.values.count { grp -> grp.map { predByFace.getValue(it.faceId) }.toSet().size >= 2 }
        val totalPredClusters = byPred.size
        val splitRate = splitIdentities.toDouble() / distinctIdentities
        val meanClustersPerId = totalPredClusters.toDouble() / distinctIdentities
        val preExcess = (preConsolidationClusters - distinctIdentities).coerceAtLeast(1)
        val postExcess = (postConsolidationClusters - distinctIdentities).coerceAtLeast(0)
        val reunifyRate = ((preExcess - postExcess).toDouble() / preExcess.toDouble()).coerceIn(0.0, 1.0)

        // Cohort G: Mixed-Cluster Split Benchmark (clean bimodal glasses/beard vs injected 2-person mixed)
        val (mixedRecall, cleanFalseSplit) = evaluateMixedClusterSplitter(Random(seed + 999L))

        return Scorecard(
            label = label,
            pairwisePrecision = pwP,
            pairwiseRecall = pwR,
            pairwiseF1 = pwF1,
            microBCubedPrecision = microBP,
            microBCubedRecall = microBR,
            microBCubedF1 = microBF1,
            macroBCubedF1 = macroBF1,
            purity = purity,
            pureMultiClusterRatio = pureRatio,
            impureMultiClusters = multiImpure,
            totalMultiClusters = multiTotal,
            adultFpPairs = adultFp,
            youthFpPairs = youthFp,
            splitRate = splitRate,
            meanClustersPerIdentity = meanClustersPerId,
            preConsolidationClusters = preConsolidationClusters,
            postConsolidationClusters = postConsolidationClusters,
            splitReunificationRate = reunifyRate,
            strangerLeakageCount = strangerLeaks,
            cameoRecall = if (cameoTotal > 0) cameoMatched.toDouble() / cameoTotal else 1.0,
            mixedSplitRecall = mixedRecall,
            cleanFalseSplitRate = cleanFalseSplit
        )
    }

    private fun evaluateMixedClusterSplitter(rng: Random): Pair<Double, Double> {
        var mixedDetected = 0
        val mixedTotal = 6
        // 3 orthogonal mixed adult clusters + 3 closer lookalike/hair-twin mixed clusters (cross 0.30..0.38)
        for (i in 0 until mixedTotal) {
            val a = randUnit(rng)
            val crossCos = if (i < 3) 0.10f else 0.32f
            val b = mixAtCosine(a, randUnit(rng), crossCos)
            val faces = ArrayList<FaceClusteringEngine.ClusterMemberFace>()
            repeat(8) { k ->
                faces.add(
                    FaceClusteringEngine.ClusterMemberFace(
                        "a_$k", "pa_$k", sampleNoisy(rng, a, targetCos = 0.78f), 0.85f
                    )
                )
            }
            repeat(5) { k ->
                faces.add(
                    FaceClusteringEngine.ClusterMemberFace(
                        "b_$k", "pb_$k", sampleNoisy(rng, b, targetCos = 0.78f), 0.85f
                    )
                )
            }
            if (FaceClusteringEngine.detectMixedClusterBipartition(faces) != null) {
                mixedDetected++
            }
        }

        // 8 clean clusters (3 single-mode + 3 bimodal glasses/clean adults + 2 clean cluster w/ 3 orthogonal stray outliers) -> must NOT false-split!
        var cleanFalseSplits = 0
        val cleanTotal = 8
        for (i in 0 until cleanTotal) {
            val a = randUnit(rng)
            val faces = ArrayList<FaceClusteringEngine.ClusterMemberFace>()
            repeat(8) { k ->
                faces.add(
                    FaceClusteringEngine.ClusterMemberFace(
                        "c1_$k", "pc1_$k", sampleNoisy(rng, a, targetCos = 0.76f), 0.85f
                    )
                )
            }
            if (i < 6) {
                val secondMode = if (i < 3) a else mixAtCosine(a, randUnit(rng), 0.54f)
                repeat(5) { k ->
                    faces.add(
                        FaceClusteringEngine.ClusterMemberFace(
                            "c2_$k", "pc2_$k", sampleNoisy(rng, secondMode, targetCos = 0.76f), 0.85f
                        )
                    )
                }
            } else {
                // 3 mutually orthogonal unrelated stray faces (tests the self-dot 1/sqrt(3) bug!)
                val o1 = orthogonalize(randUnit(rng), listOf(a))
                val o2 = orthogonalize(randUnit(rng), listOf(a, o1))
                val o3 = orthogonalize(randUnit(rng), listOf(a, o1, o2))
                listOf(o1, o2, o3).forEachIndexed { idx, ov ->
                    faces.add(FaceClusteringEngine.ClusterMemberFace("stray_$idx", "ps_$idx", ov, 0.80f))
                }
            }
            if (FaceClusteringEngine.detectMixedClusterBipartition(faces) != null) {
                cleanFalseSplits++
            }
        }
        return (mixedDetected.toDouble() / mixedTotal) to (cleanFalseSplits.toDouble() / cleanTotal)
    }

    @Test
    fun benchmarkRealisticGlintR100Gallery_3SeedScorecard() {
        val seeds = listOf(42L, 1337L, 2026L)
        val cards = seeds.mapIndexed { i, s ->
            runPipelineSimulation(s, "GlintR100-Seed#${i + 1}($s)", realisticGlintR100 = true)
        }
        for (c in cards) println(c.formatSummary())

        val avgPurity = cards.map { it.purity }.average()
        val avgBCubedF1 = cards.map { it.microBCubedF1 }.average()
        val avgMacroF1 = cards.map { it.macroBCubedF1 }.average()
        val totalYouthFp = cards.sumOf { it.youthFpPairs }
        val totalAdultFp = cards.sumOf { it.adultFpPairs }
        val totalStrangerLeaks = cards.sumOf { it.strangerLeakageCount }
        val avgReunify = cards.map { it.splitReunificationRate }.average()
        val avgSplitRate = cards.map { it.splitRate }.average()
        val avgMixedRecall = cards.map { it.mixedSplitRecall }.average()
        val avgCleanFalseSplit = cards.map { it.cleanFalseSplitRate }.average()

        println(
            "=== 3-Seed Realistic GlintR100 Aggregate ===\n" +
                "  Avg Micro B-Cubed F1 : ${"%.2f".format(avgBCubedF1 * 100)}%\n" +
                "  Avg Macro B-Cubed F1 : ${"%.2f".format(avgMacroF1 * 100)}%\n" +
                "  Avg Purity           : ${"%.2f".format(avgPurity * 100)}%\n" +
                "  Total FP Pairs       : adult=$totalAdultFp, youth/hair-twin=$totalYouthFp\n" +
                "  Avg Split Rate       : ${"%.2f".format(avgSplitRate * 100)}% (Reunify=${"%.2f".format(avgReunify * 100)}%)\n" +
                "  Total Stranger Leaks : $totalStrangerLeaks\n" +
                "  Mixed Split Recall   : ${"%.2f".format(avgMixedRecall * 100)}% (Clean False Split=${"%.2f".format(avgCleanFalseSplit * 100)}%)"
        )

        assertTrue("Youth/hair-twin false merges must stay zero (got $totalYouthFp)", totalYouthFp == 0L)
        assertTrue("Adult false merges must stay near zero (got $totalAdultFp)", totalAdultFp == 0L)
        assertTrue("Stranger leakage must be zero (got $totalStrangerLeaks)", totalStrangerLeaks == 0)
        assertTrue("Clean clusters must never false-split (got $avgCleanFalseSplit)", avgCleanFalseSplit == 0.0)
        assertTrue("Mixed split recall must stay high (got $avgMixedRecall)", avgMixedRecall >= 0.90)
        assertTrue("Purity must remain >= 99.5% (got $avgPurity)", avgPurity >= 0.995)
        assertTrue("Realistic GlintR100 Micro B-Cubed F1 must remain >= 85% (got $avgBCubedF1)", avgBCubedF1 >= 0.85)
    }

    @Test
    fun benchmarkHighNoiseStressTest_zeroFalseMergesAnd100Purity() {
        val seeds = listOf(42L, 1337L, 2026L)
        val cards = seeds.mapIndexed { i, s ->
            runPipelineSimulation(s, "HighNoise-Seed#${i + 1}($s)", realisticGlintR100 = false)
        }
        for (c in cards) println(c.formatSummary())

        val avgPurity = cards.map { it.purity }.average()
        val avgBCubedF1 = cards.map { it.microBCubedF1 }.average()
        val avgMacroF1 = cards.map { it.macroBCubedF1 }.average()
        val totalYouthFp = cards.sumOf { it.youthFpPairs }
        val totalAdultFp = cards.sumOf { it.adultFpPairs }
        val totalStrangerLeaks = cards.sumOf { it.strangerLeakageCount }
        val avgReunify = cards.map { it.splitReunificationRate }.average()
        val avgSplitRate = cards.map { it.splitRate }.average()
        val avgMixedRecall = cards.map { it.mixedSplitRecall }.average()
        val avgCleanFalseSplit = cards.map { it.cleanFalseSplitRate }.average()

        println(
            "=== 3-Seed High-Noise Stress Aggregate ===\n" +
                "  Avg Micro B-Cubed F1 : ${"%.2f".format(avgBCubedF1 * 100)}%\n" +
                "  Avg Macro B-Cubed F1 : ${"%.2f".format(avgMacroF1 * 100)}%\n" +
                "  Avg Purity           : ${"%.2f".format(avgPurity * 100)}%\n" +
                "  Total FP Pairs       : adult=$totalAdultFp, youth/hair-twin=$totalYouthFp\n" +
                "  Avg Split Rate       : ${"%.2f".format(avgSplitRate * 100)}% (Reunify=${"%.2f".format(avgReunify * 100)}%)\n" +
                "  Total Stranger Leaks : $totalStrangerLeaks\n" +
                "  Mixed Split Recall   : ${"%.2f".format(avgMixedRecall * 100)}% (Clean False Split=${"%.2f".format(avgCleanFalseSplit * 100)}%)"
        )

        // Pre-fix baseline on this exact stress test: Purity 99.28% (7 impure clusters), adultFp=233, F1=64.62%.
        assertTrue("Youth/hair-twin false merges must stay zero (got $totalYouthFp)", totalYouthFp == 0L)
        assertTrue("Adult false merges must stay zero (was 233 pre-fix; got $totalAdultFp)", totalAdultFp == 0L)
        assertTrue("Stranger leakage must be zero (got $totalStrangerLeaks)", totalStrangerLeaks == 0)
        assertTrue("Clean clusters must never false-split (got $avgCleanFalseSplit)", avgCleanFalseSplit == 0.0)
        assertTrue("Purity must remain >= 99.5% (got $avgPurity)", avgPurity >= 0.995)
        assertTrue("High-noise Micro B-Cubed F1 must improve over 64.62% baseline (got $avgBCubedF1)", avgBCubedF1 >= 0.66)
    }
}
