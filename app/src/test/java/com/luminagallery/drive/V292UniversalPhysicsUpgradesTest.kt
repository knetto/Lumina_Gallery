package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.BodyPoseOrientationScorer
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.PhotoExifSignals
import com.luminagallery.drive.data.repository.ai.SceneRoleSetTransformer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class V292UniversalPhysicsUpgradesTest {

    private fun unitVec512(hotIdx: Int, secondaryIdx: Int = -1, secondaryWeight: Float = 0f): FloatArray {
        val v = FloatArray(512)
        v[hotIdx] = 1f
        if (secondaryIdx >= 0 && secondaryWeight > 0f) {
            v[secondaryIdx] = secondaryWeight
        }
        val norm = sqrt(v.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-6f)
        for (i in v.indices) v[i] /= norm
        return v
    }

    private fun osnetVec(seedIdx: Int, secondaryIdx: Int = -1, secondaryWeight: Float = 0f): FloatArray {
        val osnet = unitVec512(seedIdx, secondaryIdx, secondaryWeight)
        val hsv = FloatArray(32).apply { this[seedIdx % 32] = 1f }
        return FaceClusteringEngine.combineOsnetAndHsvTorso(osnet, hsv)
    }

    @Test
    fun focalPlaneCurve_detectsOpticalBokehAndLeavesUniformSoftNeutral() {
        val w = 12
        val h = 12
        val depth = FloatArray(w * h)
        val gridSharp = FloatArray(36)
        // Top half (rows 0..2): far background (depth ~0.12), soft (~5.0)
        // Bottom half (rows 3..5): close foreground (depth ~0.85), sharp (~26.0)
        for (y in 0 until h) {
            for (x in 0 until w) {
                depth[y * w + x] = if (y < h / 2) 0.12f else 0.85f
            }
        }
        for (ry in 0 until 6) {
            for (rx in 0 until 6) {
                gridSharp[ry * 6 + rx] = if (ry < 3) 5.0f else 26.0f
            }
        }
        val curve = DepthSubjectScorer.analyzeFocalPlaneCurve(depth, w, h, gridSharp)
        assertTrue("Expected optical DoF on sharp-fg / soft-bg scene", curve.hasOpticalDof)
        assertTrue("Peak focal depth should sit in foreground", curve.peakFocalDepth >= 0.70f)

        val bgShift = DepthSubjectScorer.scoreFaceFocalPlaneShift(curve, faceDepth = 0.14f, faceSharpness = 6.0f)
        val fgShift = DepthSubjectScorer.scoreFaceFocalPlaneShift(curve, faceDepth = 0.84f, faceSharpness = 24.0f)
        assertTrue("Soft distant face behind focal plane should receive negative shift, got $bgShift", bgShift < -0.10f)
        assertEquals(0.12f, fgShift, 0.001f)

        // Uniformly soft photo: ratio ~1.1 < 1.65 -> neutral 0f
        val softGrid = FloatArray(36) { 6.5f }
        val softCurve = DepthSubjectScorer.analyzeFocalPlaneCurve(depth, w, h, softGrid)
        assertFalse(softCurve.hasOpticalDof)
        assertEquals(0f, DepthSubjectScorer.scoreFaceFocalPlaneShift(softCurve, 0.14f, 6.0f), 0.0001f)
    }

    @Test
    fun localMotionSmear_penalizesWalkingPasserbyButProtectsHandheldShakeAndForeground() {
        val crispIsotropic = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(22f, 24f),
            faceEdgeAcuities = listOf(45f, 48f),
            faceRelWidths = listOf(0.12f, 0.10f),
            wholePhotoMedianSharpness = 22f,
            wholePhotoP75Sharpness = 28f,
            globalGradX = 18f,
            globalGradY = 17f
        )
        assertTrue(crispIsotropic.isWholePhotoCrispIsotropic)
        assertFalse(crispIsotropic.hasWholePhotoDirectionalShake)

        val passerbyPenalty = FaceClusteringEngine.computeLocalMotionSmearPenalty(
            photoFocusContext = crispIsotropic,
            faceSharpness = 10f,
            faceHorizEdge = 5f,
            faceVertEdge = 16f,
            inForegroundDepthPlane = false,
            faceRelWidth = 0.05f
        )
        assertEquals(-0.25f, passerbyPenalty, 0.001f)

        // Foreground subject is never penalized
        val fgPenalty = FaceClusteringEngine.computeLocalMotionSmearPenalty(
            photoFocusContext = crispIsotropic,
            faceSharpness = 10f,
            faceHorizEdge = 5f,
            faceVertEdge = 16f,
            inForegroundDepthPlane = true,
            faceRelWidth = 0.05f
        )
        assertEquals(0f, fgPenalty, 0.0001f)

        // Whole-photo handheld shake disables local smear penalty
        val shakeCtx = FaceClusteringEngine.buildPhotoFocusContext(
            faceSharpnesses = listOf(5f),
            faceEdgeAcuities = listOf(14f),
            faceRelWidths = listOf(0.14f),
            wholePhotoMedianSharpness = 6f,
            wholePhotoP75Sharpness = 9f,
            globalGradX = 6f,
            globalGradY = 14f
        )
        assertTrue(shakeCtx.hasWholePhotoDirectionalShake)
        assertFalse(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 180f,
                faceHeightPx = 180f,
                imageWidthPx = 1280f,
                sharpnessScore = 5f,
                contrastScore = 18f,
                isGroupPhoto = false,
                imageHeightPx = 960f,
                edgeAcuityScore = 14f,
                minAxisEdgeAcuity = 4f,
                maxAxisEdgeAcuity = 20f,
                isConfirmedForegroundSubject = true,
                photoFocusContext = shakeCtx
            )
        )
    }

    @Test
    fun torso3DFacing_rewardsOpenShouldersTurnedHeadAndPenalizesWalkingProfile() {
        val openShoulders = BodyPoseOrientationScorer.BodyPosePrediction(
            signedShoulderSpan = 1.65f,
            shoulderConfidence = 0.72f,
            torsoEngagementScore = 0.90f
        )
        assertEquals(
            0.22f,
            BodyPoseOrientationScorer.compute3DTorsoFacingShift(openShoulders, absEulerY = 48f, leftShoulderDepth = 0.62f, rightShoulderDepth = 0.60f),
            0.001f
        )

        val walkingProfile = BodyPoseOrientationScorer.BodyPosePrediction(
            signedShoulderSpan = 0.25f,
            shoulderConfidence = 0.68f,
            torsoEngagementScore = 0.45f,
            armsEngagedScore = 0.05f,
            posingGestureScore = 0.02f
        )
        assertEquals(
            -0.24f,
            BodyPoseOrientationScorer.compute3DTorsoFacingShift(walkingProfile, absEulerY = 55f, leftShoulderDepth = 0.72f, rightShoulderDepth = 0.50f),
            0.001f
        )
    }

    @Test
    fun groupFramingEnvelope_penalizesEdgeOutlierAndRewardsCoherentGroupRow() {
        val boxes = listOf(
            PersonMemoryEngine.FaceBox(0.36f, 0.30f, 0.44f, 0.40f),
            PersonMemoryEngine.FaceBox(0.45f, 0.30f, 0.53f, 0.40f),
            PersonMemoryEngine.FaceBox(0.54f, 0.31f, 0.62f, 0.41f),
            // Far-left edge bystander, smaller, turned away, disconnected
            PersonMemoryEngine.FaceBox(0.01f, 0.22f, 0.05f, 0.27f)
        )
        val shifts = FaceClusteringEngine.computeGroupFramingAndHorizonShifts(
            boxes = boxes,
            saliencies = floatArrayOf(0.95f, 0.92f, 0.94f, 0.10f),
            rawRoleProbs = floatArrayOf(0.95f, 0.92f, 0.94f, 0.45f),
            absEulerYs = floatArrayOf(5f, 8f, 6f, 52f),
            eyeContactScores = floatArrayOf(0.9f, 0.85f, 0.88f, 0.10f),
            inContactComponents = booleanArrayOf(true, true, true, false),
            knownCompanionPriors = floatArrayOf(0f, 0f, 0f, 0f)
        )
        assertEquals(0.10f, shifts[0], 0.001f)
        assertEquals(0.10f, shifts[1], 0.001f)
        assertEquals(0.10f, shifts[2], 0.001f)
        assertEquals(-0.28f, shifts[3], 0.001f)
    }

    @Test
    fun motionPhotoDynamics_cancelsCameraDriftAndSeparatesWalkerPosterAndPoser() {
        val stillBox = PersonMemoryEngine.FaceBox(0.45f, 0.35f, 0.55f, 0.47f)

        // Walking passerby drifting right across frame (+0.05 per step)
        val walk = FaceClusteringEngine.classifyMotionPhotoSubjectDynamics(
            stillBox = stillBox,
            stillEulerY = 48f,
            prevFrameBoxes = listOf(PersonMemoryEngine.FaceBox(0.40f, 0.35f, 0.50f, 0.47f) to 46f),
            nextFrameBoxes = listOf(PersonMemoryEngine.FaceBox(0.50f, 0.35f, 0.60f, 0.47f) to 50f),
            cameraDriftX = 0f,
            cameraDriftY = 0f
        )
        assertEquals(FaceClusteringEngine.MotionPhotoDynamicsKind.WALKING_PASSERBY, walk.kind)
        assertEquals(-0.45f, walk.roleLogitShift, 0.001f)

        // Posing subject holding still while turning head subtly (drift cancelled!)
        val pose = FaceClusteringEngine.classifyMotionPhotoSubjectDynamics(
            stillBox = stillBox,
            stillEulerY = 10f,
            prevFrameBoxes = listOf(PersonMemoryEngine.FaceBox(0.43f, 0.35f, 0.53f, 0.47f) to 14f),
            nextFrameBoxes = listOf(PersonMemoryEngine.FaceBox(0.47f, 0.35f, 0.57f, 0.47f) to 8f),
            cameraDriftX = 0.02f,
            cameraDriftY = 0f
        )
        assertEquals(FaceClusteringEngine.MotionPhotoDynamicsKind.POSING_STILL_SUBJECT, pose.kind)
        assertEquals(0.25f, pose.roleLogitShift, 0.001f)

        // Rigid flat wall poster moving strictly with camera pan
        val poster = FaceClusteringEngine.classifyMotionPhotoSubjectDynamics(
            stillBox = stillBox,
            stillEulerY = 5f,
            prevFrameBoxes = listOf(PersonMemoryEngine.FaceBox(0.42f, 0.35f, 0.52f, 0.47f) to 5f),
            nextFrameBoxes = listOf(PersonMemoryEngine.FaceBox(0.48f, 0.35f, 0.58f, 0.47f) to 5f),
            cameraDriftX = 0.03f,
            cameraDriftY = 0f,
            isDepthFlatPlane = true,
            juryTopNonHumanProb = 0.25f
        )
        assertEquals(FaceClusteringEngine.MotionPhotoDynamicsKind.STATIC_PRINTED_RIGID, poster.kind)
        assertEquals(-0.50f, poster.roleLogitShift, 0.001f)
    }

    @Test
    fun uniformGuard_flagsIdenticalOutfitsAndCrossDaySingletonBridgeRequires12hAndPureIdentity() {
        val tA = osnetVec(10)
        val tSame = osnetVec(10, 11, 0.08f) // very high cosine >= 0.99
        val tDiff = osnetVec(80)
        val flags = FaceClusteringEngine.detectUniformOutfitsInPhoto(listOf(tA, tSame, tDiff))
        assertTrue(flags[0])
        assertTrue(flags[1])
        assertFalse(flags[2])

        val day1 = 1_700_000_000_000L
        val day2 = day1 + 24L * 3_600_000L
        val sameDay = day1 + 2L * 3_600_000L
        val embA = unitVec512(5)
        val embMatch = unitVec512(5, 6, 0.35f) // cosine ~0.94
        val embRival = unitVec512(5, 7, 0.25f) // cosine ~0.916 vs ~0.944 -> margin 0.028 < 0.06 (ambiguous!)

        val singleton = FaceClusteringEngine.ClusterCandidate(
            personId = "p_single",
            centroid = embA,
            sampleCount = 1,
            isNamed = false,
            photoIds = setOf("photo_1"),
            isFavorite = false,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = day1))
        )
        val sightingCrossDay = FaceClusteringEngine.BackgroundMemorySighting(
            bgFaceId = "bg_1",
            itemId = "photo_2",
            embedding = embMatch,
            bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.4f, bboxBottom = 0.4f,
            qualityScore = 0.65f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = day2
        )
        val sightingSameDay = sightingCrossDay.copy(bgFaceId = "bg_same", itemId = "photo_3", photoEpochMs = sameDay)

        val bridges = FaceClusteringEngine.findCrossDaySingletonToBackgroundBridges(
            allClusters = listOf(singleton),
            sightings = listOf(sightingCrossDay, sightingSameDay)
        )
        assertEquals(1, bridges.size)
        assertEquals("bg_1", bridges.single().sighting.bgFaceId)
        assertEquals("p_single", bridges.single().targetPersonId)

        // Rejected pair & rival ambiguity must block promotion
        val blockedByReject = FaceClusteringEngine.findCrossDaySingletonToBackgroundBridges(
            allClusters = listOf(singleton),
            sightings = listOf(sightingCrossDay),
            rejectedPairs = setOf("p_single|photo_2")
        )
        assertTrue(blockedByReject.isEmpty())

        val rival = singleton.copy(personId = "p_rival", centroid = embRival)
        val blockedByRival = FaceClusteringEngine.findCrossDaySingletonToBackgroundBridges(
            allClusters = listOf(singleton, rival),
            sightings = listOf(sightingCrossDay)
        )
        assertTrue(blockedByRival.isEmpty())
    }

    @Test
    fun darkRoomScreenGlow_penalizesCinemaScreenButProtectsFlashAndLive3DFace() {
        val cinemaPenalty = FaceClusteringEngine.computeDarkRoomScreenGlowPenalty(
            photoMeanLuma = 26f,
            faceMeanLuma = 175f,
            flashFired = false,
            isDepthFlatPlane = false,
            aiDepthScore = 0.22f,
            hasLive3DFaceDepth = false,
            hasUltraHdrGainMap = false
        )
        assertEquals(0.55f, cinemaPenalty, 0.001f)

        val hdrScreenPenalty = FaceClusteringEngine.computeDarkRoomScreenGlowPenalty(
            photoMeanLuma = 30f,
            faceMeanLuma = 150f,
            flashFired = false,
            isDepthFlatPlane = false,
            aiDepthScore = 0.55f,
            hasLive3DFaceDepth = false,
            hasUltraHdrGainMap = true
        )
        assertEquals(0.55f, hdrScreenPenalty, 0.001f)

        // Flash photo & live 3D protruding face are completely exempt
        assertEquals(
            0f,
            FaceClusteringEngine.computeDarkRoomScreenGlowPenalty(26f, 175f, flashFired = true, isDepthFlatPlane = true, aiDepthScore = 0.2f, hasLive3DFaceDepth = false),
            0.0001f
        )
        assertEquals(
            0f,
            FaceClusteringEngine.computeDarkRoomScreenGlowPenalty(26f, 175f, flashFired = false, isDepthFlatPlane = true, aiDepthScore = 0.2f, hasLive3DFaceDepth = true),
            0.0001f
        )

        // SRS applyContextPriorShift protects known companions from negative shifts
        val pBase = 0.65f
        val pDropped = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = pBase,
            knownCompanionPrior = 0f,
            burstMotionState = 0,
            darkRoomScreenGlowPenalty = 0.55f,
            motionPhotoDynamicsShift = -0.45f
        )
        val pProtected = SceneRoleSetTransformer.applyContextPriorShift(
            baseProb = pBase,
            knownCompanionPrior = 0.9f,
            burstMotionState = 0,
            darkRoomScreenGlowPenalty = 0.55f,
            motionPhotoDynamicsShift = -0.45f
        )
        assertTrue(pDropped < pBase)
        assertTrue(pProtected > pBase)
    }

    @Test
    fun parseTailMetadata_detectsUniversalUltraHdrGainMapMarker() {
        val bytes = "dummy header hdrgm:Version=\"1.0\" GainMap trailer".toByteArray(Charsets.US_ASCII)
        val parsed = PhotoExifSignalExtractor.parseTailMetadata(bytes, bytes.size, PhotoExifSignals.EMPTY)
        assertTrue(parsed.hasUltraHdrGainMap)
    }
}
