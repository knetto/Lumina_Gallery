package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.MergeSuggestionReason
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RecentPhotoMoment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class GroupDetectionAndBorderlinePromptTest {

    private fun arcVec(x: Float, orthoIndex: Int = 1): FloatArray = FloatArray(512).apply {
        val clamped = x.coerceIn(-1f, 1f)
        this[0] = clamped
        this[orthoIndex] = sqrt((1f - clamped * clamped).coerceAtLeast(0f))
    }

    @Test
    fun borderClippedHalfFaceGeometryPassesAtAspect029() {
        // Simulates F3: 48x161 box clipped at x=0 on a 471x845 image (aspect = 0.298)
        val valid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 0f,
            bboxTop = 360f,
            bboxRight = 48f,
            bboxBottom = 521f,
            imageWidthPx = 471f,
            eulerY = -11f,
            eulerX = 4f,
            eyeA = Point2D(-2f, 415f),
            eyeB = Point2D(26f, 415f),
            nose = Point2D(10f, 455f),
            mouth = Point2D(14f, 492f),
            hasClassification = false,
            minFacePx = 28f,
            isGroupPhoto = true,
            allowPartialForegroundLandmarks = true,
            allowLargeRoll = false,
            imageHeightPx = 845f,
            allowNeuralProfileGeometry = true
        )
        assertTrue("Border-clipped half-face with clean 4 neural landmarks must pass Gate 1", valid)

        // Centered narrow non-face rectangle (not touching horizontal border) MUST still fail
        val centeredNarrow = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 200f,
            bboxTop = 360f,
            bboxRight = 248f,
            bboxBottom = 521f,
            imageWidthPx = 471f,
            eulerY = -11f,
            eulerX = 4f,
            eyeA = Point2D(212f, 415f),
            eyeB = Point2D(234f, 415f),
            nose = Point2D(223f, 455f),
            mouth = Point2D(223f, 492f),
            hasClassification = true,
            minFacePx = 28f,
            isGroupPhoto = true,
            allowPartialForegroundLandmarks = true,
            allowLargeRoll = false,
            imageHeightPx = 845f,
            allowNeuralProfileGeometry = true
        )
        assertFalse("Centered aspect=0.30 rectangle must still be rejected", centeredNarrow)
    }

    @Test
    fun wideAngleSelfieBackRowSalientCompanionStaysPrimary() {
        val f0TopRight = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.829f, 0.280f, 0.962f, 0.378f),
            sharpnessScore = 18.0f,
            edgeAcuityScore = 42.1f,
            matchedPersonHeight = 0.300f,
            absEulerY = 10.1f,
            aiSubjectSaliency = 0.97f,
            relMaxDim = 0.13f,
            scenePersonCount = 4,
            aiDepthScore = 0.27f,
            rawFeatureNorm = 23.59f,
            yoloPersonScore = 0.836f
        )
        val f1BackLeftSunglasses = FaceSalienceInput(
            index = 1,
            box = FaceBox(0.145f, 0.323f, 0.259f, 0.404f),
            sharpnessScore = 23.5f,
            edgeAcuityScore = 63.9f,
            matchedPersonHeight = 0.252f,
            absEulerY = 2.2f,
            aiSubjectSaliency = 0.46f,
            relMaxDim = 0.11f,
            scenePersonCount = 4,
            aiDepthScore = 0.19f,
            rawFeatureNorm = 22.71f,
            yoloPersonScore = 0.902f
        )
        val f2ForegroundSelfie = FaceSalienceInput(
            index = 2,
            box = FaceBox(0.758f, 0.436f, 1.000f, 0.727f),
            sharpnessScore = 35.6f,
            edgeAcuityScore = 69.0f,
            matchedPersonHeight = 0.617f,
            absEulerY = 24.8f,
            aiSubjectSaliency = 0.99f,
            relMaxDim = 0.29f,
            scenePersonCount = 4,
            aiDepthScore = 0.80f,
            rawFeatureNorm = 23.58f,
            yoloPersonScore = 0.934f
        )
        val distantLowSalBystander = FaceSalienceInput(
            index = 3,
            box = FaceBox(0.45f, 0.35f, 0.51f, 0.42f),
            sharpnessScore = 15.0f,
            edgeAcuityScore = 30.0f,
            matchedPersonHeight = 0.12f,
            absEulerY = 18.0f,
            aiSubjectSaliency = 0.15f,
            relMaxDim = 0.06f,
            scenePersonCount = 4,
            aiDepthScore = 0.15f,
            rawFeatureNorm = 21.0f,
            yoloPersonScore = 0.60f
        )

        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(
            listOf(f0TopRight, f1BackLeftSunglasses, f2ForegroundSelfie, distantLowSalBystander)
        )
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[0]?.tier)
        assertEquals(
            "Salient back-row companion in wide-angle boat selfie must stay PRIMARY_SUBJECT",
            FaceSalienceTier.PRIMARY_SUBJECT,
            decisions[1]?.tier
        )
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions[2]?.tier)
        assertEquals(
            "Low-saliency distant depth bystander must remain BACKGROUND_PASSERBY",
            FaceSalienceTier.BACKGROUND_PASSERBY,
            decisions[3]?.tier
        )
    }

    @Test
    fun realPhotoInsideScreenshotRescuedWhileUiScreenshotAndMemeStayClutter() {
        val realOutdoorLabels = listOf("Person" to 0.91f, "Watercraft" to 0.78f, "Tree" to 0.74f)
        assertTrue(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20250601_140000_Snapchat.jpg",
                relativePath = "Pictures/Screenshots/",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.0663f,
                wholePhotoMlLabels = realOutdoorLabels,
                hasLivingForegroundFace = true
            )
        )
        assertFalse(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20250601_140000.png",
                relativePath = "Pictures/Screenshots/",
                mimeType = "image/png",
                screenshotSceneScore = 0.22f,
                wholePhotoMlLabels = realOutdoorLabels,
                hasLivingForegroundFace = true
            )
        )
        assertFalse(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20250601.png",
                relativePath = "Pictures/Screenshots/",
                mimeType = "image/png",
                screenshotSceneScore = 0.07f,
                wholePhotoMlLabels = listOf("Text" to 0.82f, "Screenshot" to 0.76f),
                hasLivingForegroundFace = true
            )
        )
        assertFalse(
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "meme_01.jpg",
                relativePath = "Pictures/Memes/",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.05f,
                wholePhotoMlLabels = realOutdoorLabels,
                hasLivingForegroundFace = true
            )
        )
    }

    @Test
    fun backgroundIdentityFloorAllowsContextCorroboratedCuratedMatchAt046() {
        val friendId = "friend_curated"
        val baseTime = 1_700_000_000_000L
        val candidate = ClusterCandidate(
            personId = friendId,
            centroid = arcVec(1f),
            sampleCount = 6,
            isNamed = true,
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseTime, albumId = "trip")),
            companionAdultCounts = mapOf("companion_1" to 4)
        )
        val emb047 = arcVec(0.47f)

        // Without context: rawSim=0.47 is below 0.50 background floor -> must not attach silently
        val noContext = FaceClusteringEngine.findBestMatchingCluster(
            embedding = emb047,
            candidates = listOf(candidate),
            photoEpochMs = baseTime + 60_000L,
            isBackgroundPasserby = true
        )
        assertNull(noContext)

        // With strong burst + companion context lifting effectiveSim >= 0.52 -> attaches cleanly
        val withContext = FaceClusteringEngine.findBestMatchingCluster(
            embedding = emb047,
            candidates = listOf(candidate),
            context = PhotoMatchContext(
                photoEpochMs = baseTime + 60_000L,
                albumId = "trip",
                coOccurringAdultIds = setOf("companion_1")
            ),
            isBackgroundPasserby = true
        )
        assertNotNull("Curated person with strong context must match readable background face at 0.47", withContext)
        assertEquals(friendId, withContext?.personId)

        // Unnamed non-curated cluster must still be blocked at rawSim=0.47 even with context
        val unnamed = candidate.copy(personId = "unnamed_cluster", isNamed = false)
        val unnamedMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = emb047,
            candidates = listOf(unnamed),
            context = PhotoMatchContext(
                photoEpochMs = baseTime + 60_000L,
                albumId = "trip",
                coOccurringAdultIds = setOf("companion_1")
            ),
            isBackgroundPasserby = true
        )
        assertNull("Unnamed cluster must keep stricter 0.52 raw floor", unnamedMatch)
    }

    @Test
    fun findBorderlineMatchesForPersonIncludesUnclusteredBackgroundSightings() {
        val target = ClusterCandidate(
            personId = "named_friend",
            centroid = arcVec(1f),
            sampleCount = 4,
            isNamed = true,
            photoIds = setOf("p_existing")
        )
        val unclustered041 = RetroactiveFaceCandidate(
            faceId = "p_boat_bg0",
            itemId = "p_boat",
            sourcePersonId = "",
            embedding = arcVec(0.41f, orthoIndex = 2),
            qualityScore = 0.72f,
            bboxLeft = 0.145f,
            bboxTop = 0.323f,
            bboxRight = 0.259f,
            bboxBottom = 0.404f
        )
        val unclusteredTooLow = RetroactiveFaceCandidate(
            faceId = "p_other_bg1",
            itemId = "p_other",
            sourcePersonId = "",
            embedding = arcVec(0.35f, orthoIndex = 3),
            qualityScore = 0.72f
        )
        val excludedPhoto = RetroactiveFaceCandidate(
            faceId = "p_excl_bg0",
            itemId = "p_excl",
            sourcePersonId = "",
            embedding = arcVec(0.44f, orthoIndex = 4),
            qualityScore = 0.80f
        )

        val matches = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = target,
            allClusters = listOf(target),
            candidateFaces = listOf(unclustered041, unclusteredTooLow, excludedPhoto),
            excludedPhotoIdsForTarget = setOf("p_excl")
        )
        assertEquals(1, matches.size)
        assertEquals("p_boat_bg0", matches.first().faceId)
        assertEquals("", matches.first().sourcePersonId)
    }

    @Test
    fun shouldSurfaceMergeSuggestionLowersNamed1PhotoThresholdWithoutRelaxingSingletons() {
        val named = PersonSummary("named", "Tim", false, false, null, "p1", 8, setOf("p1"))
        val singleUnnamed = PersonSummary("single", "", false, false, null, "p2", 1, setOf("p2"))
        val otherSingle = PersonSummary("single2", "", false, false, null, "p3", 1, setOf("p3"))

        assertTrue(
            PeopleViewModel.shouldSurfaceMergeSuggestion(named, singleUnnamed, 0.38f, 512, MergeSuggestionReason.SIMILAR_FACE)
        )
        assertTrue(
            PeopleViewModel.shouldSurfaceMergeSuggestion(
                named, singleUnnamed, 0.36f, 512, MergeSuggestionReason.COMPANION_CONTEXT
            )
        )
        assertFalse(PeopleViewModel.shouldSurfaceMergeSuggestion(named, singleUnnamed, 0.33f, 512, MergeSuggestionReason.SIMILAR_FACE))
        assertFalse(PeopleViewModel.shouldSurfaceMergeSuggestion(singleUnnamed, otherSingle, 0.50f, 512))
        assertTrue(PeopleViewModel.shouldSurfaceMergeSuggestion(singleUnnamed, otherSingle, 0.56f, 512))
    }

    @Test
    fun faceSecondOpinionAllowsTwoPhotoNamedCluster() {
        val twoPhotoNamed = ClusterCandidate("person2", arcVec(1f), sampleCount = 2, isNamed = true)
        val face = PhotoFaceForAssignment(1, arcVec(0.44f), qualityScore = 0.85f)

        val recovered = FaceSecondOpinion.retry(
            face = face,
            others = listOf(face),
            candidates = listOf(twoPhotoNamed),
            unavailable = emptySet(),
            rejectedPairs = emptySet()
        ) { 0.55f }
        assertNotNull("2-photo named person must be eligible for AdaFace second opinion", recovered)
        assertEquals("person2", recovered?.personId)

        val onePhotoBlocked = FaceSecondOpinion.retry(
            face = face,
            others = listOf(face),
            candidates = listOf(twoPhotoNamed.copy(sampleCount = 1)),
            unavailable = emptySet(),
            rejectedPairs = emptySet()
        ) { 0.55f }
        assertNull("1-photo cluster must remain blocked", onePhotoBlocked)

        val bgAt044Blocked = FaceSecondOpinion.retry(
            face = face.copy(isBackgroundPasserby = true),
            others = listOf(face.copy(isBackgroundPasserby = true)),
            candidates = listOf(twoPhotoNamed),
            unavailable = emptySet(),
            rejectedPairs = emptySet()
        ) { 0.60f }
        assertNull("0.44 background passerby must remain below 0.445 band", bgAt044Blocked)
    }

    @Test
    fun darkClothingSunglassesCompanionStaysPrimaryEvenWhenSaliencyCollapses() {
        val f0TopRight = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.829f, 0.280f, 0.962f, 0.378f),
            sharpnessScore = 18.0f,
            edgeAcuityScore = 32.0f,
            matchedPersonHeight = 0.300f,
            absEulerY = 5.0f,
            aiSubjectSaliency = 0.97f,
            relMaxDim = 0.13f,
            scenePersonCount = 4,
            aiDepthScore = 0.26f,
            rawFeatureNorm = 23.0f,
            yoloPersonScore = 0.84f
        )
        val baseDarkSunglasses = FaceSalienceInput(
            index = 1,
            box = FaceBox(0.145f, 0.323f, 0.259f, 0.404f),
            sharpnessScore = 15.8f,
            edgeAcuityScore = 26.86f,
            matchedPersonHeight = 0.252f,
            absEulerY = 5.0f,
            aiSubjectSaliency = 0.16f,
            relMaxDim = 0.09f,
            scenePersonCount = 4,
            aiDepthScore = 0.186f,
            rawFeatureNorm = 22.66f,
            yoloPersonScore = 0.902f
        )
        val f2ForegroundSelfie = FaceSalienceInput(
            index = 2,
            box = FaceBox(0.758f, 0.436f, 1.000f, 0.727f),
            sharpnessScore = 22.0f,
            edgeAcuityScore = 38.0f,
            matchedPersonHeight = 0.617f,
            absEulerY = 10.0f,
            aiSubjectSaliency = 0.99f,
            relMaxDim = 0.26f,
            scenePersonCount = 4,
            aiDepthScore = 0.89f,
            rawFeatureNorm = 24.0f,
            yoloPersonScore = 0.93f
        )
        val f3LeftEdge = FaceSalienceInput(
            index = 3,
            box = FaceBox(0.000f, 0.426f, 0.102f, 0.617f),
            sharpnessScore = 16.0f,
            edgeAcuityScore = 30.0f,
            matchedPersonHeight = 0.639f,
            absEulerY = 18.0f,
            aiSubjectSaliency = 0.97f,
            relMaxDim = 0.15f,
            scenePersonCount = 4,
            aiDepthScore = 0.67f,
            rawFeatureNorm = 21.0f,
            yoloPersonScore = 0.95f
        )

        for (collapsedSal in listOf(0.16f, 0.025f)) {
            val d = FaceClusteringEngine.classifyFaceSalienceDetailed(
                listOf(f0TopRight, baseDarkSunglasses.copy(aiSubjectSaliency = collapsedSal), f2ForegroundSelfie, f3LeftEdge)
            )[1]
            assertEquals("Sal=$collapsedSal companion must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, d?.tier)
            assertFalse("Sal=$collapsedSal companion must not be marked distant bystander", d?.isDistantBystander == true)
        }

        val blurry = baseDarkSunglasses.copy(sharpnessScore = 6.7f)
        val turned = baseDarkSunglasses.copy(absEulerY = 32f)
        val small = baseDarkSunglasses.copy(box = FaceBox(0.15f, 0.32f, 0.21f, 0.39f))
        val weakYolo = baseDarkSunglasses.copy(yoloPersonScore = 0.50f)
        val denseCrowd = baseDarkSunglasses.copy(scenePersonCount = 8)
        for ((name, variant) in listOf(
            "blurry" to blurry,
            "turned" to turned,
            "small" to small,
            "weakYolo" to weakYolo,
            "denseCrowd" to denseCrowd
        )) {
            val d = FaceClusteringEngine.classifyFaceSalienceDetailed(
                listOf(f0TopRight, variant, f2ForegroundSelfie, f3LeftEdge)
            )[1]
            assertEquals("Variant '$name' must stay BACKGROUND_PASSERBY", FaceSalienceTier.BACKGROUND_PASSERBY, d?.tier)
        }
    }

    @Test
    fun semanticGroupRoleRescueCandidateAcceptsStrongYoloSupportAtLowSaliency() {
        val candidate = FaceSalienceInput(
            index = 1,
            box = FaceBox(0.145f, 0.323f, 0.259f, 0.404f),
            sharpnessScore = 15.8f,
            edgeAcuityScore = 26.86f,
            matchedPersonHeight = 0.24f,
            absEulerY = 5.0f,
            aiSubjectSaliency = 0.16f,
            scenePersonCount = 4,
            aiDepthScore = 0.186f,
            rawFeatureNorm = 22.66f,
            yoloPersonScore = 0.879f
        )
        val decision = FaceSalienceDecision(
            tier = FaceSalienceTier.BACKGROUND_PASSERBY,
            isPosedGroupMember = false,
            isDistantBystander = false,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertTrue(
            "Strong YOLO body support (0.88) + 0.24 height must qualify for SigLIP role tie-breaker rescue even when U2-Net dips to 0.16",
            FaceClusteringEngine.isSemanticGroupRoleRescueCandidate(candidate, decision, maxPhotoRelWidth = 0.242f)
        )
    }

    @Test
    fun manualRescanVisibilityKeepsLowSaliencyYoloBackedCompanionInClutterPhoto() {
        assertTrue(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = PhotoSceneType.STANDARD_OR_CROWD,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.16f,
                aiDepthScore = 0.186f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = true,
                isPrintedPortraitLayout = false,
                isManualUserRescan = true,
                yoloPersonScore = 0.90f,
                relWidth = 0.114f,
                absEulerY = 5.0f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = PhotoSceneType.STANDARD_OR_CROWD,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.16f,
                aiDepthScore = 0.186f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = true,
                isPrintedPortraitLayout = false,
                isManualUserRescan = false,
                yoloPersonScore = 0.90f,
                relWidth = 0.114f,
                absEulerY = 5.0f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = PhotoSceneType.STANDARD_OR_CROWD,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.16f,
                aiDepthScore = 0.186f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = true,
                isPrintedPortraitLayout = false,
                isManualUserRescan = true,
                yoloPersonScore = 0.50f,
                relWidth = 0.055f,
                absEulerY = 5.0f
            )
        )
    }

    @Test
    fun boatScreenshotWithVehicleLabelRescuedWithoutPosterCueWhilePostersStayBlocked() {
        val boatLabels = listOf("Person" to 0.92f, "Vehicle" to 0.82f, "Boat" to 0.78f, "Water" to 0.88f)
        assertTrue(
            "Screenshot-saved boat photo with Vehicle label and zero poster cues must be rescued",
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20250615_Snapchat.jpg",
                relativePath = "DCIM/Screenshots",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.0663f,
                wholePhotoMlLabels = boatLabels,
                hasLivingForegroundFace = true,
                isPrintedPortraitLayout = false,
                hasPosterCue = false
            )
        )
        assertFalse(
            "Explicit poster cue must continue blocking screenshot rescue",
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20250615_Snapchat.jpg",
                relativePath = "DCIM/Screenshots",
                mimeType = "image/jpeg",
                screenshotSceneScore = 0.0663f,
                wholePhotoMlLabels = boatLabels,
                hasLivingForegroundFace = true,
                isPrintedPortraitLayout = false,
                hasPosterCue = true
            )
        )
        assertFalse(
            "UI screenshot score >= 0.22 must stay blocked",
            FaceClusteringEngine.isRealPhotoInsideScreenshot(
                fileName = "Screenshot_20250615.png",
                relativePath = "DCIM/Screenshots",
                mimeType = "image/png",
                screenshotSceneScore = 0.22f,
                wholePhotoMlLabels = boatLabels,
                hasLivingForegroundFace = true,
                isPrintedPortraitLayout = false,
                hasPosterCue = false
            )
        )
    }

    @Test
    fun lorikeetDepthContradictedSaliencyBleedDropsBystanderWhilePetOwnerStaysPrimary() {
        val hoodedBgBehindBird = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.710f, 0.353f, 0.770f, 0.396f),
            sharpnessScore = 10.8f,
            edgeAcuityScore = 20.7f,
            matchedPersonHeight = 0f,
            absEulerY = 8.9f,
            aiSubjectSaliency = 0.918f,
            maskForegroundFraction = 0.142f,
            relMaxDim = 0.049f,
            scenePersonCount = 1,
            aiDepthScore = 0.198f,
            rawFeatureNorm = 18.07f,
            yoloPersonScore = 0f,
            sceneForegroundDepth = 0.768f,
            maxScenePersonHeight = 0.322f,
            hasLargerNonFaceForegroundPerson = true
        )
        val decision = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(hoodedBgBehindBird))[0]
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decision?.tier)
        assertTrue("Depth-contradicted saliency bleed without YOLO body must mark isDistantBystander", decision?.isDistantBystander == true)
        assertEquals(PhotoSceneType.NON_FACE_MAIN_SUBJECT, decision?.sceneType)
        assertFalse(
            "Distant bystander must never appear in viewer even on manual Rescan of a clutter photo",
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = decision?.isDistantBystander == true,
                sceneType = decision?.sceneType ?: PhotoSceneType.NON_FACE_MAIN_SUBJECT,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = hoodedBgBehindBird.aiSubjectSaliency,
                aiDepthScore = hoodedBgBehindBird.aiDepthScore,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = true,
                isPrintedPortraitLayout = false,
                isManualUserRescan = true,
                yoloPersonScore = 0f,
                relWidth = 0.060f,
                absEulerY = 8.9f
            )
        )

        // Counter-example: real owner holding a foreground pet (YOLO body + matching foreground depth) stays PRIMARY_SUBJECT
        val petOwner = hoodedBgBehindBird.copy(
            yoloPersonScore = 0.85f,
            matchedPersonHeight = 0.45f,
            aiSubjectSaliency = 0.90f,
            aiDepthScore = 0.72f
        )
        val ownerDecision = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(petOwner))[0]
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, ownerDecision?.tier)
        assertFalse(ownerDecision?.isDistantBystander == true)
    }

    @Test
    fun cosplayEdgeBlurredWalkerDropsAcrossWidthCliffWhileDriverAndHeldChildStayPrimary() {
        for (relW in listOf(0.074f, 0.076f, 0.085f, 0.095f, 0.110f)) {
            val edgeWalker = FaceSalienceInput(
                index = 0,
                box = FaceBox(0.005f, 0.379f, 0.005f + relW, 0.455f),
                sharpnessScore = 6.5f,
                edgeAcuityScore = 15.1f,
                matchedPersonHeight = 0.517f,
                absEulerY = 63.4f,
                aiSubjectSaliency = 0.000f,
                maskForegroundFraction = 0.204f,
                relMaxDim = relW,
                scenePersonCount = 13,
                aiDepthScore = 0.296f,
                rawFeatureNorm = 20.26f,
                yoloPersonScore = 0.902f,
                sceneForegroundDepth = 0.891f,
                maxScenePersonHeight = 0.643f,
                personMaskCoverage = 0.787f
            )
            val d = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(edgeWalker))[0]
            assertEquals("Cosplay edge walker at relW=$relW must stay BACKGROUND_PASSERBY", FaceSalienceTier.BACKGROUND_PASSERBY, d?.tier)
            assertTrue("Cosplay edge walker at relW=$relW must set isDistantBystander", d?.isDistantBystander == true)
            assertEquals(PhotoSceneType.NON_FACE_MAIN_SUBJECT, d?.sceneType)
            assertFalse(
                "Demoted cosplay edge walker at relW=$relW must not promote as 3/4 profile",
                FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                    absEulerY = 63.4f,
                    relWidth = relW,
                    maxRelWidth = relW,
                    minSidePx = 90f,
                    yoloPersonScore = 0.902f,
                    confirmedFace = true,
                    aiSubjectSaliency = 0f,
                    juryRealHumanProb = 0.573f,
                    rawFeatureNorm = 20.26f,
                    isFlagshipR50OrR100 = true,
                    isBackgroundPasserby = true,
                    scrfdConfidence = 0.713f,
                    relHeight = 0.076f,
                    matchedPersonHeight = 0.517f
                )
            )
        }

        // Counter-example 1: solo centered sharp frontal driver/subject beside a salient object
        val soloDriver = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.4375f, 0.30f, 0.5225f, 0.42f),
            sharpnessScore = 16.0f,
            edgeAcuityScore = 32.0f,
            matchedPersonHeight = 0.42f,
            absEulerY = 14.0f,
            aiSubjectSaliency = 0.08f,
            maskForegroundFraction = 0.25f,
            relMaxDim = 0.085f,
            scenePersonCount = 1,
            aiDepthScore = 0.62f,
            rawFeatureNorm = 22.0f,
            yoloPersonScore = 0.88f,
            sceneForegroundDepth = 0.76f
        )
        val driverDec = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(soloDriver))[0]
        assertEquals("Solo centered sharp driver must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, driverDec?.tier)
        assertFalse(driverDec?.isDistantBystander == true)

        // Counter-example 2: held child in foreground of non-face salient scene
        val heldChild = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.4075f, 0.32f, 0.4925f, 0.44f),
            sharpnessScore = 15.0f,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            edgeAcuityScore = 28.0f,
            matchedPersonHeight = 0.40f,
            absEulerY = 12.0f,
            aiSubjectSaliency = 0.08f,
            maskForegroundFraction = 0.25f,
            relMaxDim = 0.085f,
            scenePersonCount = 2,
            aiDepthScore = 0.35f,
            rawFeatureNorm = 21.0f,
            yoloPersonScore = 0.85f,
            sceneForegroundDepth = 0.78f
        )
        val childDec = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(heldChild))[0]
        assertEquals("Held child in foreground must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, childDec?.tier)
    }
}
