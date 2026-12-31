package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

/**
 * Regression suite for v2.10.24 back-of-head unnamed cluster prevention and post-update auto-heal:
 *  1. Strong SigLIP-2 / MobileCLIP back-of-head score & ML Kit strict facial feature checks.
 *  2. Gate 2 back-of-head veto even when SCRFD >= 0.65 / corroborated (e.g. 20241025_112250.jpg),
 *     while strictly protecting frontal cosplayers with wigs and crisp visible 3/4 profiles.
 *  3. Gate-1 sparse rescue `_bg_sparse_` / `_bg_crowd_sparse_` tagging: still matches established
 *     known people, NEVER seeds brand-new unnamed clusters in background discovery.
 *  4. `discoverRecurringBackgroundClusters` embeddingModelVersion isolation & hubness cohesion guard.
 *  5. Visual crop rejection, discovered-cluster rejection, and post-update auto-heal cluster purge
 *     (protecting real human clusters while purging back-of-head junk clusters of any size).
 */
class LiveRebuildV21024BackOfHeadFixTest {

    private fun arcVec(vararg comps: Pair<Int, Float>): FloatArray {
        val v = FloatArray(512)
        for ((idx, value) in comps) v[idx] = value
        var sumSq = 0f
        for (x in v) sumSq += x * x
        val norm = sqrt(sumSq.toDouble()).toFloat().coerceAtLeast(1e-6f)
        for (i in v.indices) v[i] /= norm
        return v
    }

    @Test
    fun strongBackOfHeadScoreAndStrictMlFacialFeaturesDistinguishBackOfHeadFromRealFaces() {
        // SigLIP-2 strong back-of-head dominance
        assertTrue(
            SemanticEmbeddingCodec.isStrongBackOfHeadHairScore(
                realFaceScore = 0.070f,
                hairScore = 0.095f,
                isSigLip2 = true
            )
        )
        // Mild hair bump on a real face must NOT trip strong back-of-head
        assertFalse(
            SemanticEmbeddingCodec.isStrongBackOfHeadHairScore(
                realFaceScore = 0.090f,
                hairScore = 0.095f,
                isSigLip2 = true
            )
        )
        // MobileCLIP strong back-of-head vs real portrait
        assertTrue(
            SemanticEmbeddingCodec.isStrongBackOfHeadHairScore(
                realFaceScore = 0.180f,
                hairScore = 0.250f,
                isSigLip2 = false
            )
        )
        assertFalse(
            SemanticEmbeddingCodec.isStrongBackOfHeadHairScore(
                realFaceScore = 0.255f,
                hairScore = 0.220f,
                isSigLip2 = false
            )
        )

        // ML Kit labels on a back-of-head showing hair + neck skin + generic "Person" (no eyes/mouth/face!)
        val backOfHeadLabels = listOf("Hair" to 0.92f, "Person" to 0.78f, "Skin" to 0.56f, "Neck" to 0.51f)
        assertFalse(SmartObjectVocabulary.hasStrictFacialFeatureLabel(backOfHeadLabels))
        assertTrue(SmartObjectVocabulary.isHairWithoutStrictFacialFeatures(backOfHeadLabels))

        // Real portrait with hair + visible eyes/mouth must NOT trigger hair-without-facial-features
        val realPortraitLabels = listOf("Hair" to 0.91f, "Skin" to 0.95f, "Mouth" to 0.84f, "Eye" to 0.77f)
        assertTrue(SmartObjectVocabulary.hasStrictFacialFeatureLabel(realPortraitLabels))
        assertFalse(SmartObjectVocabulary.isHairWithoutStrictFacialFeatures(realPortraitLabels))
    }

    @Test
    fun gate2DropsBackOfHeadEvenAboveScrfd065WhileProtectingFrontalWigsAndCrispProfiles() {
        // Exact 20241025_112250.jpg failure: back-side of boy's head + ear + hair while facing away
        // (scrfd=0.705, yaw=58.2, juryReal=0.623) — previously leaked past `< 0.65` guard!
        assertTrue(
            "Turned back-of-head at scrfd=0.705 must be dropped at Gate 2",
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = true,
                isStrongBackOfHeadHair = false,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = true,
                hasStrictFacialFeature = false,
                scrfdConfidence = 0.705f,
                corroborated = true,
                detectedByMlKit = false,
                absEulerY = 58.2f,
                juryRealHumanProb = 0.623f,
                clearFaceOccProb = 0.40f
            )
        )

        // Even if SigLIP back-of-head prompt barely missed, steep yaw + hair-only + low juryReal drops
        assertTrue(
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = true,
                hasStrictFacialFeature = false,
                scrfdConfidence = 0.71f,
                corroborated = true,
                detectedByMlKit = false,
                absEulerY = 58.2f,
                juryRealHumanProb = 0.623f,
                clearFaceOccProb = 0.45f
            )
        )

        // Strong SigLIP-2 back-of-head dominance drops even when corroborated at high SCRFD
        assertTrue(
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = true,
                isStrongBackOfHeadHair = true,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = false,
                hasStrictFacialFeature = false,
                scrfdConfidence = 0.81f,
                corroborated = true,
                detectedByMlKit = true,
                absEulerY = 20f,
                juryRealHumanProb = 0.75f,
                clearFaceOccProb = 0.50f
            )
        )

        // Negative control 1: Frontal cosplayer wearing bright pink wig with clearly visible face
        assertFalse(
            "Frontal cosplayer with visible face & wig must NEVER be dropped",
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = true,
                isStrongBackOfHeadHair = false,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = false,
                hasStrictFacialFeature = true,
                scrfdConfidence = 0.86f,
                corroborated = true,
                detectedByMlKit = true,
                absEulerY = 12f,
                juryRealHumanProb = 0.92f,
                clearFaceOccProb = 0.85f
            )
        )

        // Negative control 2: Crisp 3/4 profile (DSCF8065-style) with visible facial features
        assertFalse(
            "Crisp 3/4 profile with visible eye/mouth must NOT be dropped",
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = false,
                hasStrictFacialFeature = true,
                scrfdConfidence = 0.82f,
                corroborated = true,
                detectedByMlKit = false,
                absEulerY = 46f,
                juryRealHumanProb = 0.90f,
                clearFaceOccProb = 0.80f
            )
        )

        // Negative control 3: Explicit user anchor and masked known bypass are always respected
        assertFalse(
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = true,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = true,
                isStrongBackOfHeadHair = true,
                isHairOnlyCrop = true,
                isHairWithoutStrictFacialFeatures = true,
                hasStrictFacialFeature = false,
                scrfdConfidence = 0.40f,
                corroborated = false,
                detectedByMlKit = false,
                absEulerY = 65f,
                juryRealHumanProb = 0.40f,
                clearFaceOccProb = 0.10f
            )
        )

        // Strong side-profile unnamed singleton guard also blocks low juryReal back-of-head crops
        assertFalse(
            SmartRecognitionManager.shouldAllowStrongSideProfileUnnamedSingleton(
                isBackgroundPasserby = false,
                isAnonymousCrowdSceneCue = false,
                isSideProfileOnly = true,
                confirmedFace = true,
                isYouth = false,
                scrfdConfidence = 0.80f,
                roleProb = 0.92f,
                juryRealHumanProb = 0.623f
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldAllowStrongSideProfileUnnamedSingleton(
                isBackgroundPasserby = false,
                isAnonymousCrowdSceneCue = false,
                isSideProfileOnly = true,
                confirmedFace = true,
                isYouth = false,
                scrfdConfidence = 0.80f,
                roleProb = 0.92f,
                juryRealHumanProb = 0.90f
            )
        )
    }

    @Test
    fun sparseGate1BgTagPromotesToEstablishedKnownPeopleButNeverSpawnsUnnamedClusters() {
        val t0 = 1_720_000_000_000L
        val vec = arcVec(0 to 1f)
        val namedKnown = FaceClusteringEngine.ClusterCandidate(
            personId = "p_named", centroid = vec, sampleCount = 5, isNamed = true,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 86_400_000L
        )
        val establishedUnnamed = FaceClusteringEngine.ClusterCandidate(
            personId = "p_est", centroid = vec, sampleCount = 6, isNamed = false,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0 + 86_400_000L
        )
        val ephemeralSingleton = FaceClusteringEngine.ClusterCandidate(
            personId = "p_one", centroid = vec, sampleCount = 1, isNamed = false,
            minPhotoEpochMs = t0, maxPhotoEpochMs = t0
        )

        assertTrue(SmartRecognitionManager.isSparseGate1BackgroundFaceId("item1_bg_sparse_0"))
        assertTrue(SmartRecognitionManager.isSparseGate1BackgroundFaceId("item1_bg_crowd_sparse_2"))
        assertFalse(SmartRecognitionManager.isSparseGate1BackgroundFaceId("item1_bg0"))

        // Sparse Gate-1 sightings promote into Named & established recurring people
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("item1_bg_sparse_0", namedKnown))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("item1_bg_crowd_sparse_1", namedKnown))
        assertTrue(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("item1_bg_sparse_0", establishedUnnamed))
        // Never promote into ephemeral 1-photo strangers
        assertFalse(SmartRecognitionManager.isAnonymousCrowdPromotionAllowed("item1_bg_sparse_0", ephemeralSingleton))

        // NEVER seed brand-new unnamed clusters via discoverRecurringBackgroundClusters
        val sparseGroup = (0 until 5).map { idx ->
            FaceClusteringEngine.BackgroundMemorySighting(
                bgFaceId = "img${idx}_bg_sparse_0",
                itemId = "img$idx",
                embedding = vec,
                bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.28f, bboxBottom = 0.30f,
                qualityScore = 0.55f,
                photoEpochMs = t0 + idx * 86_400_000L
            )
        }
        assertFalse(
            "Gate-1 _bg_sparse_ rows must NEVER spawn a brand-new unnamed cluster",
            SmartRecognitionManager.isAnonymousCrowdDiscoveryAllowed(sparseGroup)
        )
    }

    @Test
    fun discoverRecurringBackgroundClustersRejectsLowQualityHubBallsAndMixedModels() {
        val t0 = 1_720_000_000_000L
        // 1. Loose back-of-head hub ball: 5 sightings all around pairwise cosine ~0.56 (below 0.60 mean!)
        // Construct unit vectors with common hub axis sqrt(0.56) and orthogonal residuals sqrt(0.44)
        val hubWeight = sqrt(0.56)
        val orthWeight = sqrt(0.44)
        val hubSightings = (0 until 5).map { idx ->
            val v = FloatArray(512)
            v[0] = hubWeight.toFloat()
            v[idx + 1] = orthWeight.toFloat()
            FaceClusteringEngine.BackgroundMemorySighting(
                bgFaceId = "hub_$idx",
                itemId = "hub_img_$idx",
                embedding = v,
                bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.26f, bboxBottom = 0.28f,
                qualityScore = 0.48f,
                photoEpochMs = t0 + idx * 3_600_000L,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        }
        assertTrue(
            "Loose 0.56-pairwise back-of-head hub ball must NOT discover a new unnamed person",
            FaceClusteringEngine.discoverRecurringBackgroundClusters(hubSightings).isEmpty()
        )

        // 2. All-low-quality group (seed quality < 0.42) must NOT discover a new unnamed person
        val cleanVec = arcVec(0 to 1f)
        val allLowQuality = (0 until 4).map { idx ->
            FaceClusteringEngine.BackgroundMemorySighting(
                bgFaceId = "lq_$idx",
                itemId = "lq_img_$idx",
                embedding = cleanVec,
                bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.25f, bboxBottom = 0.27f,
                qualityScore = 0.37f,
                photoEpochMs = t0 + idx * 3_600_000L
            )
        }
        assertTrue(
            "All-low-quality background sightings without a clear anchor must NOT form a cluster",
            FaceClusteringEngine.discoverRecurringBackgroundClusters(allLowQuality).isEmpty()
        )

        // 3. Mixed embeddingModelVersion sightings must NOT be paired together
        val mixedModels = listOf(
            FaceClusteringEngine.BackgroundMemorySighting(
                "m1", "m_img_1", cleanVec, 0.2f, 0.2f, 0.28f, 0.30f, 0.55f,
                photoEpochMs = t0, embeddingModelVersion = 3
            ),
            FaceClusteringEngine.BackgroundMemorySighting(
                "m2", "m_img_2", cleanVec, 0.2f, 0.2f, 0.28f, 0.30f, 0.55f,
                photoEpochMs = t0 + 3_600_000L, embeddingModelVersion = 4
            ),
            FaceClusteringEngine.BackgroundMemorySighting(
                "m3", "m_img_3", cleanVec, 0.2f, 0.2f, 0.28f, 0.30f, 0.55f,
                photoEpochMs = t0 + 7_200_000L, embeddingModelVersion = 2
            )
        )
        assertTrue(
            "Sightings from incompatible embedding model versions must NOT cluster together",
            FaceClusteringEngine.discoverRecurringBackgroundClusters(mixedModels).isEmpty()
        )

        // 4. Positive control: genuine recurring companion with crisp quality & tight cohesion (~0.72 pairwise)
        val tightWeight = sqrt(0.72)
        val tightOrth = sqrt(0.28)
        val genuineCompanion = (0 until 4).map { idx ->
            val v = FloatArray(512)
            v[10] = tightWeight.toFloat()
            v[20 + idx] = tightOrth.toFloat()
            FaceClusteringEngine.BackgroundMemorySighting(
                bgFaceId = "real_$idx",
                itemId = "real_img_$idx",
                embedding = v,
                bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.28f, bboxBottom = 0.30f,
                qualityScore = 0.52f,
                photoEpochMs = t0 + idx * 3_600_000L,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        }
        val discovered = FaceClusteringEngine.discoverRecurringBackgroundClusters(genuineCompanion)
        assertEquals("Genuine cohesive companion must still be discovered", 1, discovered.size)
        assertEquals(4, discovered.first().size)
    }

    @Test
    fun visualVerificationAndPostUpdateAutoHealPurgeBackOfHeadClustersAndProtectRealPeople() {
        // Individual visual crop classifier
        assertTrue(
            SmartRecognitionManager.isVisualCropBackOfHeadOrInvalidFace(
                isBackOfHeadHair = true,
                juryRejected = false,
                juryRealHumanProb = 0.62f,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = true,
                hasStrictFacialFeature = false
            )
        )
        assertTrue(
            SmartRecognitionManager.isVisualCropBackOfHeadOrInvalidFace(
                isBackOfHeadHair = false,
                juryRejected = false,
                juryRealHumanProb = 0.80f,
                isHairOnlyCrop = true,
                isHairWithoutStrictFacialFeatures = true,
                hasStrictFacialFeature = false
            )
        )
        assertFalse(
            "Real frontal face with strict facial features must stay valid",
            SmartRecognitionManager.isVisualCropBackOfHeadOrInvalidFace(
                isBackOfHeadHair = false,
                juryRejected = false,
                juryRealHumanProb = 0.91f,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = false,
                hasStrictFacialFeature = true
            )
        )
        assertFalse(
            "Frontal cosplayer with visible face & strong realHumanProb stays valid even if hair prompt fired",
            SmartRecognitionManager.isVisualCropBackOfHeadOrInvalidFace(
                isBackOfHeadHair = true,
                juryRejected = false,
                juryRealHumanProb = 0.89f,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = false,
                hasStrictFacialFeature = true
            )
        )

        // Discovered BG cluster rejection (>= 40% bad crops rejects the whole discovered group)
        assertTrue(
            SmartRecognitionManager.shouldRejectDiscoveredBackgroundCluster(
                inspectedCount = 5, badCount = 3, survivingCount = 4, minRequired = 3
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldRejectDiscoveredBackgroundCluster(
                inspectedCount = 5, badCount = 2, survivingCount = 3, minRequired = 3
            )
        )
        assertFalse(
            "Genuine discovered person (0/5 bad) must be allowed",
            SmartRecognitionManager.shouldRejectDiscoveredBackgroundCluster(
                inspectedCount = 5, badCount = 0, survivingCount = 5, minRequired = 3
            )
        )
        assertFalse(
            "Genuine discovered person with 1 outlier stripped out of 5 (4 surviving) stays allowed",
            SmartRecognitionManager.shouldRejectDiscoveredBackgroundCluster(
                inspectedCount = 5, badCount = 1, survivingCount = 4, minRequired = 3
            )
        )

        // Post-update auto-heal purge policy for existing unnamed clusters
        assertTrue(
            "20-photo unnamed cluster with 7/8 back-of-head crops must be purged on update",
            SmartRecognitionManager.shouldPurgeUnnamedBackOfHeadCluster(
                inspectedCount = 8, badCount = 7, totalRealFaceCount = 20
            )
        )
        assertTrue(
            "5-photo unnamed cluster with 3/5 back-of-head crops (60%) must be purged on update",
            SmartRecognitionManager.shouldPurgeUnnamedBackOfHeadCluster(
                inspectedCount = 5, badCount = 3, totalRealFaceCount = 5
            )
        )
        assertTrue(
            "2-photo unnamed cluster with 2/2 back-of-head crops must be purged",
            SmartRecognitionManager.shouldPurgeUnnamedBackOfHeadCluster(
                inspectedCount = 2, badCount = 2, totalRealFaceCount = 2
            )
        )
        assertFalse(
            "Real unnamed person (1/8 bad crops) must NEVER be purged",
            SmartRecognitionManager.shouldPurgeUnnamedBackOfHeadCluster(
                inspectedCount = 8, badCount = 1, totalRealFaceCount = 15
            )
        )
        assertFalse(
            "Real unnamed person (2/8 bad crops = 25%) must NEVER be purged",
            SmartRecognitionManager.shouldPurgeUnnamedBackOfHeadCluster(
                inspectedCount = 8, badCount = 2, totalRealFaceCount = 10
            )
        )
        assertFalse(
            "Never purge a cluster when 0 crops could be visually inspected",
            SmartRecognitionManager.shouldPurgeUnnamedBackOfHeadCluster(
                inspectedCount = 0, badCount = 0, totalRealFaceCount = 10
            )
        )

        // Representative index sampling covers cover (0), middle, and tail evenly
        assertEquals(listOf(0, 1, 2), SmartRecognitionManager.pickRepresentativeIndices(3, 8))
        val sampled = SmartRecognitionManager.pickRepresentativeIndices(22, 8)
        assertEquals(8, sampled.size)
        assertEquals(0, sampled.first())
        assertEquals(21, sampled.last())
    }
}
