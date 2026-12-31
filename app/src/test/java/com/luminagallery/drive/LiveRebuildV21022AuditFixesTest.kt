package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.BackgroundMemorySighting
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterMemberFace
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RecentPhotoMoment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class LiveRebuildV21022AuditFixesTest {

    private fun unitVec(dim: Int, seed: Int): FloatArray {
        val out = FloatArray(dim)
        out[seed % dim] = 1f
        return out
    }

    private fun blendedVec(a: FloatArray, b: FloatArray, cosWithA: Float): FloatArray {
        val sinPart = sqrt((1f - cosWithA * cosWithA).coerceAtLeast(0f))
        return FloatArray(a.size) { i -> a[i] * cosWithA + b[i] * sinPart }
    }

    private fun animalAnalysis(vararg entries: Pair<Int, Float>): AnimalTaxonomy.Analysis {
        val probs = FloatArray(1000)
        for ((idx, v) in entries) probs[idx] = v
        return AnimalTaxonomy.analyze(probs)
    }

    @Test
    fun `batch background auto-promotion uses memberReviewEmbeddings for established people while respecting rival margin and negatives`() {
        val baseEpoch = 1_750_000_000_000L
        val e0 = unitVec(512, 0)
        val e1 = unitVec(512, 1)
        val e2 = unitVec(512, 2)
        val e3 = unitVec(512, 3)

        // Established 20-photo person whose angled/glasses member embedding matches the sighting at 0.78
        // while global centroid only sits at 0.36 (mirrors seq=8658 / 9343 / 9374!).
        val memberAngle = blendedVec(e0, e1, 0.45f)
        val sightingEmb = blendedVec(memberAngle, e2, 0.78f) // cos with e0 ≈ 0.351, cos with memberAngle = 0.78

        val established = ClusterCandidate(
            personId = "person_established_20",
            centroid = e0,
            sampleCount = 20,
            isNamed = false,
            minPhotoEpochMs = baseEpoch - 86_400_000L,
            maxPhotoEpochMs = baseEpoch,
            photoIds = (1..20).mapTo(HashSet()) { "p_$it" },
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            memberReviewEmbeddings = listOf(memberAngle)
        )
        val sighting = BackgroundMemorySighting(
            bgFaceId = "item_bg_1_bg0",
            itemId = "item_bg_1",
            embedding = sightingEmb,
            bboxLeft = 0.4f,
            bboxTop = 0.3f,
            bboxRight = 0.46f,
            bboxBottom = 0.38f,
            qualityScore = 0.62f,
            ageBand = FaceAgeBand.STANDARD,
            photoEpochMs = baseEpoch + 60_000L,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )

        val promoted = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(established),
            sightings = listOf(sighting)
        )
        assertEquals("Slam-dunk 0.78 member match must auto-promote in batch pass", 1, promoted.size)
        assertEquals("person_established_20", promoted.first().targetPersonId)

        // Negative Control 1: competing established rival with close member embedding (margin < 0.04) blocks promotion!
        val rivalMember = blendedVec(sightingEmb, e3, 0.76f)
        val rival = established.copy(
            personId = "person_rival_20",
            centroid = blendedVec(sightingEmb, e3, 0.32f),
            photoIds = (1..20).mapTo(HashSet()) { "r_$it" },
            memberReviewEmbeddings = listOf(rivalMember)
        )
        val blockedByRival = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(established, rival),
            sightings = listOf(sighting)
        )
        assertTrue("Competing rival with close member embedding must block auto-promotion", blockedByRival.isEmpty())

        // Negative Control 2: non-established 2-photo unnamed cluster does NOT receive memberReviewEmbeddings rescue!
        val nonEstablished = established.copy(
            personId = "person_2shot",
            sampleCount = 2,
            minPhotoEpochMs = baseEpoch,
            maxPhotoEpochMs = baseEpoch + 60_000L,
            photoIds = setOf("p_1", "p_2")
        )
        val blockedSmall = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(nonEstablished),
            sightings = listOf(sighting)
        )
        assertTrue("Non-established 2-photo cluster must NOT auto-promote via memberReviewEmbeddings", blockedSmall.isEmpty())

        // Negative Control 3: hard negative prototype vetoes memberReviewEmbeddings promotion!
        val negVetoed = established.copy(negativePrototypes = listOf(sightingEmb))
        val blockedByNeg = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(negVetoed),
            sightings = listOf(sighting)
        )
        assertTrue("Hard negative prototype must veto memberReviewEmbeddings promotion", blockedByNeg.isEmpty())
    }

    @Test
    fun `uncertain face audit uses AdaFace calibration and multi-peer era protection while still catching true impostors`() {
        val core = unitVec(512, 0)
        val e1 = unitVec(512, 1)
        val e2 = unitVec(512, 2)
        val e3 = unitVec(512, 3)

        val coreFaces = (1..8).map { i ->
            ClusterMemberFace(
                faceId = "core_$i",
                itemId = "item_core_$i",
                embedding = core,
                qualityScore = 0.85f,
                isUserConfirmed = i <= 2
            )
        }
        // Genuine AdaFace face at simToCore ≈ 0.435 (cleanly above AdaFace 0.43 threshold, 0.07 above neg max 0.361)
        val adaValidFace = ClusterMemberFace(
            faceId = "ada_valid",
            itemId = "item_ada_valid",
            embedding = blendedVec(core, e1, 0.435f),
            qualityScore = 0.75f,
            isUserConfirmed = false
        )
        // True impostor at simToCore ≈ 0.25 (zero peers)
        val impostorFace = ClusterMemberFace(
            faceId = "impostor",
            itemId = "item_impostor",
            embedding = blendedVec(core, e2, 0.25f),
            qualityScore = 0.70f,
            isUserConfirmed = false
        )

        val adaFlagged = FaceClusteringEngine.findUncertainFacesInCluster(
            faces = coreFaces + adaValidFace + impostorFace,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        assertFalse("AdaFace face at 0.435 must NOT be falsely flagged as uncertain", adaFlagged.any { it.faceId == "ada_valid" })
        assertTrue("True impostor at 0.25 MUST still be flagged on AdaFace", adaFlagged.any { it.faceId == "impostor" })

        // Control: GlintR100 (modelVersion = 0) keeps strict 0.45 threshold!
        val glintFlagged = FaceClusteringEngine.findUncertainFacesInCluster(
            faces = coreFaces + adaValidFace,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            embeddingModelVersion = 0
        )
        assertTrue("GlintR100 must retain strict 0.45 threshold", glintFlagged.any { it.faceId == "ada_valid" })

        // Multi-peer era protection: face at simToCore ≈ 0.40 corroborated by >= 2 moderate peers (>= 0.49) including a core-bridged peer
        val eraA = blendedVec(core, e3, 0.56f) // core-bridged (>= 0.43)
        val eraB = blendedVec(core, e3, 0.52f) // core-bridged
        val eraC = blendedVec(core, e3, 0.40f) // cos(eraC, eraA) = 0.40*0.56 + 0.9165*0.8285 = 0.98!
        // Make eraC have moderate peer sim (~0.51) rather than > 0.54 by adding orthogonal direction
        val e4 = unitVec(512, 4)
        val eraCMod = FloatArray(512) { i -> 0.40f * core[i] + 0.36f * e3[i] + sqrt(1f - 0.16f - 0.1296f) * e4[i] }
        val eraFaces = listOf(
            ClusterMemberFace("era_a", "item_era_a", eraA, 0.8f, false),
            ClusterMemberFace("era_b", "item_era_b", eraB, 0.8f, false),
            ClusterMemberFace("era_c", "item_era_c", eraCMod, 0.78f, false)
        )
        val eraFlagged = FaceClusteringEngine.findUncertainFacesInCluster(
            faces = coreFaces + eraFaces,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        assertFalse("Multi-peer core-bridged era member at 0.40 must NOT be flagged", eraFlagged.any { it.faceId == "era_c" })
    }

    @Test
    fun `same-outing singleton YOUNG_CHILD flicker and 60s pet bursts auto-consolidate while cross-day splits and distinct pets stay separate`() {
        val baseEpoch = 1_750_000_000_000L
        val e0 = unitVec(512, 0)
        val e1 = unitVec(512, 1)

        // Case 1: seq=8350 / 8351 — 25-photo STANDARD person + 1-photo YOUNG_CHILD same-outing flicker (sim=0.565, AdaFace)
        val embChildFlicker = blendedVec(e0, e1, 0.565f)
        val stdEstablished = ClusterCandidate(
            personId = "p_std_25",
            centroid = e0,
            sampleCount = 25,
            minPhotoEpochMs = baseEpoch - 3_600_000L,
            maxPhotoEpochMs = baseEpoch,
            photoIds = (1..25).mapTo(HashSet()) { "s_$it" },
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch, albumId = "album_vac")),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val childSingletonSameOuting = ClusterCandidate(
            personId = "p_child_1",
            centroid = embChildFlicker,
            sampleCount = 1,
            minPhotoEpochMs = baseEpoch + 60_000L,
            maxPhotoEpochMs = baseEpoch + 60_000L,
            photoIds = setOf("c_1"),
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch + 60_000L, albumId = "album_vac")),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val mergedFlicker = FaceClusteringEngine.findAutoConsolidationPairs(
            clusters = listOf(stdEstablished, childSingletonSameOuting)
        )
        assertEquals("Same-outing 1-photo YOUNG_CHILD flicker at 0.565 must auto-merge", 1, mergedFlicker.size)

        // Negative Control 1: cross-day (5 days apart) at 0.565 must NOT auto-merge!
        val childCrossDay = childSingletonSameOuting.copy(
            minPhotoEpochMs = baseEpoch + 5L * 86_400_000L,
            maxPhotoEpochMs = baseEpoch + 5L * 86_400_000L,
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch + 5L * 86_400_000L, albumId = "album_other"))
        )
        val blockedCrossDay = FaceClusteringEngine.findAutoConsolidationPairs(
            clusters = listOf(stdEstablished, childCrossDay)
        )
        assertTrue("Cross-day YOUNG_CHILD split at 0.565 must NOT auto-merge", blockedCrossDay.isEmpty())

        // Case 2: 3-second same-burst dog pair (Pet V2 Hybrid dim=1760, sim=0.45 vs base auto=0.47, burst=0.43)
        val petDim = PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM
        val p0 = unitVec(petDim, 0)
        val p1 = unitVec(petDim, 1)
        val dogBurstEmb = blendedVec(p0, p1, 0.45f)
        val dogA = ClusterCandidate(
            personId = "dog_a",
            centroid = p0,
            sampleCount = 1,
            minPhotoEpochMs = baseEpoch,
            maxPhotoEpochMs = baseEpoch,
            photoIds = setOf("d_1"),
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch, albumId = "album_walk")),
            entityKind = PersonClusterEntity.KIND_PET_DOG
        )
        val dogB = ClusterCandidate(
            personId = "dog_b",
            centroid = dogBurstEmb,
            sampleCount = 1,
            minPhotoEpochMs = baseEpoch + 3_000L,
            maxPhotoEpochMs = baseEpoch + 3_000L,
            photoIds = setOf("d_2"),
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch + 3_000L, albumId = "album_walk")),
            entityKind = PersonClusterEntity.KIND_PET_DOG
        )
        val mergedDogBurst = FaceClusteringEngine.findAutoConsolidationPairs(listOf(dogA, dogB))
        assertEquals("3-second same-burst dog pair at 0.45 must auto-consolidate", 1, mergedDogBurst.size)

        // Negative Control 2: different-day dog pair at 0.45 stays separate!
        val dogOtherDay = dogB.copy(
            minPhotoEpochMs = baseEpoch + 86_400_000L,
            maxPhotoEpochMs = baseEpoch + 86_400_000L,
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch + 86_400_000L, albumId = "album_other"))
        )
        val blockedDogOtherDay = FaceClusteringEngine.findAutoConsolidationPairs(listOf(dogA, dogOtherDay))
        assertTrue("Different-day pet pair below base threshold must NOT auto-consolidate", blockedDogOtherDay.isEmpty())
    }

    @Test
    fun `smooth-skin baby and soft corroborated foreground portraits survive blur gate while motion blur streaks stay blocked`() {
        val babyLabels = listOf("Skin" to 0.97f, "Mouth" to 0.86f, "Baby" to 0.85f, "Ear" to 0.84f)
        val adultLabels = listOf("Skin" to 0.95f, "Mouth" to 0.85f, "Ear" to 0.84f)

        // seq=6052 (20220629_161121.jpg): smooth baby skin, px=78x105, sharp=3.8, c=14.6, edge=13.3, minAx=6.1, maxAx=12.0
        assertTrue(
            SmartRecognitionManager.isCorroboratedForegroundSoftSkinBlurRescueEligible(
                corroborated = true,
                scrfdConfidence = 0.821f,
                landmarkCount = 4,
                yoloPersonScore = 0.648f,
                matchedPersonHeight = 0.256f,
                juryRealHumanProb = 0.92f,
                absEulerY = 12f,
                minSidePx = 78f,
                sharpnessScore = 3.8f,
                contrastScore = 14.6f,
                edgeAcuityScore = 13.3f,
                minAxisEdgeAcuity = 6.1f,
                maxAxisEdgeAcuity = 12.0f,
                cropMlLabels = babyLabels
            )
        )

        // seq=5849 (20221126_100759.jpg): soft foreground portrait, px=56x71, sharp=5.4, c=32.6, edge=14.1, minAx=8.6, maxAx=11.3
        assertTrue(
            SmartRecognitionManager.isCorroboratedForegroundSoftSkinBlurRescueEligible(
                corroborated = true,
                scrfdConfidence = 0.794f,
                landmarkCount = 4,
                yoloPersonScore = 0.902f,
                matchedPersonHeight = 0.374f,
                juryRealHumanProb = 0.94f,
                absEulerY = 10f,
                minSidePx = 56f,
                sharpnessScore = 5.4f,
                contrastScore = 32.6f,
                edgeAcuityScore = 14.1f,
                minAxisEdgeAcuity = 8.6f,
                maxAxisEdgeAcuity = 11.3f,
                cropMlLabels = adultLabels
            )
        )

        // Control 1: severe directional motion-blur streak (anisotropy 3.75x > 2.2x) stays blocked
        assertFalse(
            SmartRecognitionManager.isCorroboratedForegroundSoftSkinBlurRescueEligible(
                corroborated = true,
                scrfdConfidence = 0.82f,
                landmarkCount = 4,
                yoloPersonScore = 0.88f,
                matchedPersonHeight = 0.35f,
                juryRealHumanProb = 0.92f,
                absEulerY = 10f,
                minSidePx = 64f,
                sharpnessScore = 5.5f,
                contrastScore = 24.0f,
                edgeAcuityScore = 14.0f,
                minAxisEdgeAcuity = 4.0f,
                maxAxisEdgeAcuity = 15.0f,
                cropMlLabels = babyLabels
            )
        )

        // Control 2: uncorroborated single-detector blurry face stays blocked
        assertFalse(
            SmartRecognitionManager.isCorroboratedForegroundSoftSkinBlurRescueEligible(
                corroborated = false,
                scrfdConfidence = 0.82f,
                landmarkCount = 4,
                yoloPersonScore = 0.88f,
                matchedPersonHeight = 0.35f,
                juryRealHumanProb = 0.92f,
                absEulerY = 10f,
                minSidePx = 64f,
                sharpnessScore = 5.5f,
                contrastScore = 24.0f,
                edgeAcuityScore = 14.0f,
                minAxisEdgeAcuity = 8.5f,
                maxAxisEdgeAcuity = 11.0f,
                cropMlLabels = babyLabels
            )
        )
    }

    @Test
    fun `Gate 1 rescues hi-res tall turned profiles, sideways border heads, tilted foreground heads, and strong YOLO ML-Kit frontals`() {
        // seq=6525 (IMG_20190610_145738.jpg): px=47x82, relW=0.025, scrfd=0.78, ml=true, yolo=0.90
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.78f,
                faceWidthPx = 47f,
                faceHeightPx = 82f,
                imageWidthPx = 1880f,
                isConfirmedLargeGroup = false,
                isCorroborated = true,
                yoloPersonScore = 0.90f
            )
        )

        // seq=2513 (20241114_130328.jpg): right-edge sideways head 200x364 (aspect=0.549, roll=-68 deg, right=1.00)
        assertTrue(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 1720f,
                bboxTop = 1050f,
                bboxRight = 1920f,
                bboxBottom = 1414f,
                imageWidthPx = 1920f,
                eulerY = -18.6f,
                eulerX = -36.8f,
                eyeA = Point2D(1790f, 1170f),
                eyeB = Point2D(1800f, 1295f),
                nose = Point2D(1845f, 1232f),
                mouth = Point2D(1885f, 1232f),
                hasClassification = true,
                minFacePx = 24f,
                isGroupPhoto = true,
                allowLargeRoll = true,
                imageHeightPx = 1440f,
                allowNeuralProfileGeometry = true
            )
        )

        // seq=2511 (20241114_130328.jpg): moderately tilted large foreground 117x69 (aspect=1.696, roll=21 deg)
        assertTrue(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 288f,
                bboxTop = 706f,
                bboxRight = 405f,
                bboxBottom = 775f,
                imageWidthPx = 1920f,
                eulerY = 36.3f,
                eulerX = -21.0f,
                eyeA = Point2D(322f, 725f),
                eyeB = Point2D(364f, 740f),
                nose = Point2D(338f, 748f),
                mouth = Point2D(333f, 761f),
                hasClassification = true,
                minFacePx = 24f,
                isGroupPhoto = true,
                allowLargeRoll = false,
                imageHeightPx = 1440f,
                allowNeuralProfileGeometry = true
            )
        )

        // DSCF7791 / DSCF7661 / DSCF7656: strong YOLO-backed ML-Kit-only frontal face (px=42x59, yaw=0.5, yolo=0.93, pH=0.40)
        assertTrue(
            SmartRecognitionManager.isYoloBackedMlKitFrontalGate1(
                preGateScenePersonCount = 2,
                detectedByMlKit = true,
                landmarkCount = 4,
                yoloPersonScore = 0.93f,
                matchedPersonHeight = 0.40f,
                absEulerY = 0.5f,
                faceWidthPx = 42f,
                faceHeightPx = 59f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )
        // Control: 8-person crowd or weak YOLO stays blocked
        assertFalse(
            SmartRecognitionManager.isYoloBackedMlKitFrontalGate1(
                preGateScenePersonCount = 8,
                detectedByMlKit = true,
                landmarkCount = 4,
                yoloPersonScore = 0.93f,
                matchedPersonHeight = 0.40f,
                absEulerY = 0.5f,
                faceWidthPx = 42f,
                faceHeightPx = 59f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )
        assertFalse(
            SmartRecognitionManager.isYoloBackedMlKitFrontalGate1(
                preGateScenePersonCount = 2,
                detectedByMlKit = true,
                landmarkCount = 4,
                yoloPersonScore = 0.60f,
                matchedPersonHeight = 0.40f,
                absEulerY = 0.5f,
                faceWidthPx = 42f,
                faceHeightPx = 59f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )
    }

    @Test
    fun `slam-dunk side-profile adult match attaches cleanly to 1-photo unnamed cluster while borderline youth and background stay blocked`() {
        val e0 = unitVec(512, 0)
        val e1 = unitVec(512, 1)
        val singleton = ClusterCandidate(
            personId = "person_327effdc",
            centroid = e0,
            sampleCount = 1,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )

        // DSCF8065.JPG seq=8332: primary group subject side profile (roleProb=0.9718, scrfd=0.822) matching 1-photo unnamed person at 0.7935!
        val dscf8065Allowed = SmartRecognitionManager.shouldAllowStrongSideProfileUnnamedSingleton(
            isBackgroundPasserby = false,
            isAnonymousCrowdSceneCue = false,
            isSideProfileOnly = true,
            confirmedFace = true,
            isYouth = false,
            scrfdConfidence = 0.822f,
            roleProb = 0.9718f
        )
        assertTrue("High-role primary subject side profile must enable strong singleton matching", dscf8065Allowed)
        val slamDunk = FaceClusteringEngine.findBestMatchingCluster(
            embedding = blendedVec(e0, e1, 0.7935f),
            candidates = listOf(singleton),
            isSideProfileOnly = true,
            isBackgroundPasserby = false,
            allowStrongUnnamedSingleton = dscf8065Allowed
        )
        assertNotNull("Slam-dunk 0.7935 side-profile match must attach instead of becoming Tap to tag", slamDunk)
        assertEquals("person_327effdc", slamDunk!!.personId)

        // Control 1: borderline 0.58 side-profile match to 1-photo unnamed cluster stays blocked even when allowed
        val borderline = FaceClusteringEngine.findBestMatchingCluster(
            embedding = blendedVec(e0, e1, 0.58f),
            candidates = listOf(singleton),
            isSideProfileOnly = true,
            isBackgroundPasserby = false,
            allowStrongUnnamedSingleton = dscf8065Allowed
        )
        assertNull("Borderline 0.58 side-profile match to 1-photo unnamed cluster must stay blocked", borderline)

        // Control 2: youth, background passerby, anonymous crowd, or low-role bystander stay blocked
        assertFalse(
            SmartRecognitionManager.shouldAllowStrongSideProfileUnnamedSingleton(
                isBackgroundPasserby = false,
                isAnonymousCrowdSceneCue = false,
                isSideProfileOnly = true,
                confirmedFace = true,
                isYouth = true,
                scrfdConfidence = 0.85f,
                roleProb = 0.97f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldAllowStrongSideProfileUnnamedSingleton(
                isBackgroundPasserby = true,
                isAnonymousCrowdSceneCue = false,
                isSideProfileOnly = true,
                confirmedFace = true,
                isYouth = false,
                scrfdConfidence = 0.85f,
                roleProb = 0.97f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldAllowStrongSideProfileUnnamedSingleton(
                isBackgroundPasserby = false,
                isAnonymousCrowdSceneCue = false,
                isSideProfileOnly = true,
                confirmedFace = true,
                isYouth = false,
                scrfdConfidence = 0.85f,
                roleProb = 0.65f
            )
        )

        // Control 3: background passerby at 0.79 to 1-photo unnamed cluster stays blocked
        val bgBlocked = FaceClusteringEngine.findBestMatchingCluster(
            embedding = blendedVec(e0, e1, 0.7935f),
            candidates = listOf(singleton),
            isSideProfileOnly = true,
            isBackgroundPasserby = true,
            allowStrongUnnamedSingleton = false
        )
        assertNull("Background passerby must never attach to 1-photo unnamed cluster", bgBlocked)
    }

    @Test
    fun `dual-confirmed indoor pets propose to SigLIP jury while toys crocodiles and non-pet scenes stay blocked and fast-skipped`() {
        // seq=319: indoor cat YOLO cls=15 score=0.69 + ML Kit Cat=0.995, Pet=0.974, Fur=0.67
        val catProp = PetRecognitionEngine.dualConfirmedIndoorPetProposal(
            crop = animalAnalysis(), // ImageNet saw dark blanket -> 0.00
            labels = listOf("Cat" to 0.995f, "Pet" to 0.974f, "Room" to 0.680f, "Fur" to 0.670f),
            cocoClass = SemanticSegmentationEngine.COCO_CLASS_CAT,
            score = 0.69f
        )
        assertNotNull("Dual-confirmed indoor cat must be proposed to SigLIP-2 Pet Jury", catProp)
        assertEquals(PetSpecies.CAT, catProp!!.species)

        // seq=950: indoor dog YOLO cls=16 score=0.50 + ML Kit Dog=0.878, Ear=0.796, effDog=0.09
        val dogProp = PetRecognitionEngine.dualConfirmedIndoorPetProposal(
            crop = animalAnalysis(207 to 0.09f),
            labels = listOf("Dog" to 0.878f, "Ear" to 0.796f, "Fun" to 0.748f),
            cocoClass = SemanticSegmentationEngine.COCO_CLASS_DOG,
            score = 0.50f
        )
        assertNotNull("Dual-confirmed indoor dog must be proposed to SigLIP-2 Pet Jury", dogProp)
        assertEquals(PetSpecies.DOG, dogProp!!.species)

        // Control 1: stuffed toy cat stays blocked
        assertNull(
            PetRecognitionEngine.dualConfirmedIndoorPetProposal(
                crop = animalAnalysis(),
                labels = listOf("Cat" to 0.96f, "Pet" to 0.90f, "Toy" to 0.76f),
                cocoClass = SemanticSegmentationEngine.COCO_CLASS_CAT,
                score = 0.72f
            )
        )

        // Control 2: crocodile (seq=1857) stays blocked
        assertNull(
            PetRecognitionEngine.dualConfirmedIndoorPetProposal(
                crop = animalAnalysis(49 to 0.70f),
                labels = listOf("Insect" to 0.70f, "Bird" to 0.64f, "Crocodile" to 0.58f),
                cocoClass = SemanticSegmentationEngine.COCO_CLASS_DOG,
                score = 0.60f
            )
        )

        // Speedup Control 1: insect macro photo (seq=326) fast-skips multi-pet localization
        assertFalse(
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = animalAnalysis(323 to 0.45f), // monarch butterfly
                rawMlLabels = listOf("Wing" to 0.78f, "Insect" to 0.68f, "Space" to 0.68f),
                humanFaceCount = 0,
                hasSemanticAnimals = false
            )
        )

        // Speedup Control 2: beach photo with person and tiny 0.075 dog bleed (seq=298) fast-skips
        assertFalse(
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = animalAnalysis(207 to 0.075f),
                rawMlLabels = listOf("Beach" to 0.93f, "Standing" to 0.92f, "Outerwear" to 0.91f),
                humanFaceCount = 1,
                hasSemanticAnimals = false
            )
        )

        // Speedup Positive Control: person holding non-COCO bunny (RABBIT=0.08) STILL runs!
        assertTrue(
            PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = animalAnalysis(330 to 0.08f), // wood rabbit
                rawMlLabels = listOf("Room" to 0.85f),
                humanFaceCount = 1,
                hasSemanticAnimals = false
            )
        )

        // Speedup Control 3: weak unlocalized noise with an existing ML Kit box skips 5 blind quadrants
        val prunedRegions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 1080,
            imageHeight = 1920,
            mlKitObjectBoxes = listOf(FaceBox(0.20f, 0.30f, 0.60f, 0.70f)),
            humanFaceBoxes = emptyList(),
            wholeAnimal = animalAnalysis(207 to 0.11f),
            semanticAnimalBoxes = emptyList()
        )
        assertEquals("Weak unlocalized noise with ML Kit box must skip blind portrait quadrants", 1, prunedRegions.size)
    }
}
