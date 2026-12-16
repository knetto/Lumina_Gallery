package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.MergeSuggestionReason
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RecentPhotoMoment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PersonSummary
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
}
