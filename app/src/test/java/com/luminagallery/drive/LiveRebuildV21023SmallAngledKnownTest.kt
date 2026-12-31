package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.CandidateEval
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RecentPhotoMoment
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class LiveRebuildV21023SmallAngledKnownTest {

    private fun unitVec512(seed: Int): FloatArray {
        val out = FloatArray(512)
        out[seed % 512] = 1f
        return out
    }

    private fun blendedVec512(a: FloatArray, b: FloatArray, cosWithA: Float): FloatArray {
        val sinPart = sqrt((1f - cosWithA * cosWithA).coerceAtLeast(0f))
        return FloatArray(512) { i -> a[i] * cosWithA + b[i] * sinPart }
    }

    private fun vecWithExactCosines(
        a: FloatArray,
        b: FloatArray,
        cosA: Float,
        cosB: Float,
        orth: FloatArray
    ): FloatArray {
        var ab = 0f
        for (i in 0 until 512) ab += a[i] * b[i]
        val bPerp = FloatArray(512) { i -> b[i] - ab * a[i] }
        var bPerpNormSq = 0f
        for (v in bPerp) bPerpNormSq += v * v
        val bPerpNorm = sqrt(bPerpNormSq.coerceAtLeast(1e-12f))
        val coeffPerp = (cosB - ab * cosA) / bPerpNorm
        val coeffOrth = sqrt((1f - cosA * cosA - coeffPerp * coeffPerp).coerceAtLeast(0f))
        return FloatArray(512) { i ->
            cosA * a[i] + coeffPerp * (bPerp[i] / bPerpNorm) + coeffOrth * orth[i]
        }
    }

    private fun deepTorsoDescriptor(seed: Int): FloatArray {
        val osnet = unitVec512(seed)
        val hsv = FloatArray(32).apply { this[seed % 32] = 1f }
        return FaceClusteringEngine.combineOsnetAndHsvTorso(osnet, hsv)
    }

    @Test
    fun `sharp SRS2-rescued small and angled faces match established known adults with strict 0_12 margin while blocking blurry non-established and close rivals`() {
        val baseEpoch = 1_750_000_000_000L
        val e0 = unitVec512(0)
        val e1 = unitVec512(1)
        val e2 = unitVec512(2)

        // DSCF7568.JPG (yaw=42.1, sharp=53.9, norm=19.6, scrfd=0.819) & DSCF7354.JPG (yaw=43.9, sharp=81.8, norm=18.6, scrfd=0.796)
        assertTrue(
            SmartRecognitionManager.isSharpEstablishedRescueEligible(
                isSemanticRescued = true,
                showForegroundProfile = false,
                isUnclearBlurryOnly = false,
                isMaskedOrHeavilyOccluded = false,
                isPasserby = false,
                confirmedFace = true,
                sharpnessScore = 53.9f,
                edgeAcuityScore = 54.7f,
                rawFeatureNorm = 19.6f,
                scrfdConfidence = 0.819f
            )
        )
        // DSCF7062.JPG (showForegroundProfile=true, norm=22.2, scrfd=0.840)
        assertTrue(
            SmartRecognitionManager.isSharpEstablishedRescueEligible(
                isSemanticRescued = false,
                showForegroundProfile = true,
                isUnclearBlurryOnly = false,
                isMaskedOrHeavilyOccluded = false,
                isPasserby = false,
                confirmedFace = true,
                sharpnessScore = 30.0f,
                edgeAcuityScore = 40.0f,
                rawFeatureNorm = 22.2f,
                scrfdConfidence = 0.840f
            )
        )
        // Negative Control: truly blurry face stays ineligible
        assertFalse(
            SmartRecognitionManager.isSharpEstablishedRescueEligible(
                isSemanticRescued = true,
                showForegroundProfile = false,
                isUnclearBlurryOnly = true,
                isMaskedOrHeavilyOccluded = false,
                isPasserby = false,
                confirmedFace = true,
                sharpnessScore = 8.0f,
                edgeAcuityScore = 10.0f,
                rawFeatureNorm = 18.0f,
                scrfdConfidence = 0.82f
            )
        )

        val established = ClusterCandidate(
            personId = "person_396ed7_21",
            centroid = e0,
            sampleCount = 21,
            isNamed = false,
            minPhotoEpochMs = baseEpoch - 3_600_000L,
            maxPhotoEpochMs = baseEpoch,
            photoIds = (1..21).mapTo(HashSet()) { "p_$it" },
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch, albumId = "vac")),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val distantRival = established.copy(
            personId = "person_other_15",
            centroid = e1,
            sampleCount = 15,
            photoIds = (1..15).mapTo(HashSet()) { "o_$it" }
        )

        // DSCF7354.JPG: rawSim=0.433, margin=0.233 >= 0.12, same outing (+0.03 burst -> eff=0.463 >= 0.44 AdaFace)
        val qDscf7354 = vecWithExactCosines(e0, e1, cosA = 0.433f, cosB = 0.200f, orth = e2)
        val ctx = PhotoMatchContext(photoEpochMs = baseEpoch + 120_000L, albumId = "vac")
        val singleMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = qDscf7354,
            candidates = listOf(established, distantRival),
            faceQuality = 0.55f,
            photoEpochMs = baseEpoch + 120_000L,
            context = ctx,
            isUnclearBlurryOnly = true,
            allowEstablishedSharpRescue = true
        )
        assertNotNull("Sharp SRS2-rescued DSCF7354 at 0.433 with 0.233 margin must match established person", singleMatch)
        assertEquals("person_396ed7_21", singleMatch!!.personId)

        // Verify exact parity in multi-face assignPhotoFacesToClusters!
        val multiMatch = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                PhotoFaceForAssignment(
                    faceIndex = 0,
                    embedding = qDscf7354,
                    qualityScore = 0.55f,
                    photoEpochMs = baseEpoch + 120_000L,
                    context = ctx,
                    isUnclearBlurryOnly = true,
                    allowEstablishedSharpRescue = true
                )
            ),
            candidates = listOf(established, distantRival)
        )
        assertEquals("person_396ed7_21", multiMatch[0]?.personId)

        // Negative Control 1: close rival (margin = 0.08 < 0.12) MUST block in BOTH single & multi matchers!
        val qCloseRival = vecWithExactCosines(e0, e1, cosA = 0.450f, cosB = 0.370f, orth = e2)
        assertNull(
            "Close rival (< 0.12 margin) must block sharp rescue in findBestMatchingCluster",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = qCloseRival,
                candidates = listOf(established, distantRival),
                faceQuality = 0.55f,
                photoEpochMs = baseEpoch + 120_000L,
                context = ctx,
                isUnclearBlurryOnly = true,
                allowEstablishedSharpRescue = true
            )
        )
        assertTrue(
            "Close rival (< 0.12 margin) must block sharp rescue in assignPhotoFacesToClusters",
            FaceClusteringEngine.assignPhotoFacesToClusters(
                faces = listOf(
                    PhotoFaceForAssignment(
                        faceIndex = 0,
                        embedding = qCloseRival,
                        qualityScore = 0.55f,
                        photoEpochMs = baseEpoch + 120_000L,
                        context = ctx,
                        isUnclearBlurryOnly = true,
                        allowEstablishedSharpRescue = true
                    )
                ),
                candidates = listOf(established, distantRival)
            ).isEmpty()
        )

        // Negative Control 2: non-established 2-photo unnamed cluster stays blocked at 0.433!
        val nonEstablished = established.copy(
            personId = "person_small_2",
            sampleCount = 2,
            minPhotoEpochMs = baseEpoch,
            maxPhotoEpochMs = baseEpoch + 60_000L,
            photoIds = setOf("s_1", "s_2")
        )
        assertNull(
            "Non-established 2-photo cluster must NOT receive sharp rescue at 0.433",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = qDscf7354,
                candidates = listOf(nonEstablished),
                faceQuality = 0.55f,
                photoEpochMs = baseEpoch + 120_000L,
                context = ctx,
                isUnclearBlurryOnly = true,
                allowEstablishedSharpRescue = true
            )
        )
    }

    @Test
    fun `readable background filter retains crisp portrait mid-size and high-norm small faces while rejecting blurry specks`() {
        // DSCF7338.JPG idx=0: 1067x1600 portrait box=0.0353x0.0255, minPx=37.7, norm=16.25, sharp=22.8, edge=17.8
        assertTrue(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.7417f, 0.6558f, 0.7771f, 0.6813f),
                sharpnessScore = 22.8f,
                edgeAcuityScore = 17.8f,
                verifiedFaceMinSidePx = 37.7f,
                rawFeatureNorm = 16.25f
            )
        )

        // DSCF7338.JPG idx=1: small crisp face box=0.0167x0.0127, minPx=17.8, norm=20.71, sharp=53.0, edge=88.6
        assertTrue(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.4402f, 0.6153f, 0.4568f, 0.6281f),
                sharpnessScore = 53.0f,
                edgeAcuityScore = 88.6f,
                verifiedFaceMinSidePx = 17.8f,
                rawFeatureNorm = 20.71f
            )
        )

        // Control 1: blurry tiny speck stays rejected
        assertFalse(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.44f, 0.61f, 0.455f, 0.624f),
                sharpnessScore = 8.0f,
                edgeAcuityScore = 10.0f,
                verifiedFaceMinSidePx = 15.0f,
                rawFeatureNorm = 13.0f
            )
        )

        // Control 2: blurry low-norm portrait background stays rejected
        assertFalse(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.74f, 0.65f, 0.775f, 0.675f),
                sharpnessScore = 9.0f,
                edgeAcuityScore = 11.0f,
                verifiedFaceMinSidePx = 34.0f,
                rawFeatureNorm = 14.0f
            )
        )
    }

    @Test
    fun `body-corroborated steep side profiles and context-backed established background matches succeed with strict margin guards`() {
        val baseEpoch = 1_750_000_000_000L
        val e0 = unitVec512(0)
        val e1 = unitVec512(1)
        val e2 = unitVec512(2)
        val outfitA = deepTorsoDescriptor(5)
        val outfitB = deepTorsoDescriptor(40)

        val established = ClusterCandidate(
            personId = "person_7615dc_15",
            centroid = e0,
            sampleCount = 15,
            isNamed = false,
            minPhotoEpochMs = baseEpoch - 3_600_000L,
            maxPhotoEpochMs = baseEpoch,
            photoIds = (1..15).mapTo(HashSet()) { "p_$it" },
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch, albumId = "vac", torsoDescriptor = outfitA)),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val rival = established.copy(
            personId = "person_rival_12",
            centroid = e1,
            sampleCount = 12,
            photoIds = (1..12).mapTo(HashSet()) { "r_$it" },
            recentMoments = listOf(RecentPhotoMoment(epochMs = baseEpoch, albumId = "vac", torsoDescriptor = outfitB))
        )

        // 20180810_180111.jpg (seq=7396): steep side profile at rawSim=0.381, strong same-day outfit match, margin=0.20 >= 0.14
        val qSide = vecWithExactCosines(e0, e1, cosA = 0.381f, cosB = 0.180f, orth = e2)
        val ctxWithBody = PhotoMatchContext(
            photoEpochMs = baseEpoch + 600_000L,
            albumId = "vac",
            torsoDescriptor = outfitA
        )
        val sideSingle = FaceClusteringEngine.findBestMatchingCluster(
            embedding = qSide,
            candidates = listOf(established, rival),
            faceQuality = 0.60f,
            photoEpochMs = baseEpoch + 600_000L,
            context = ctxWithBody,
            isSideProfileOnly = true
        )
        assertNotNull("Body-corroborated steep side profile at 0.381 with 0.20 margin must match", sideSingle)
        assertEquals("person_7615dc_15", sideSingle!!.personId)

        val sideMulti = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                PhotoFaceForAssignment(
                    faceIndex = 0,
                    embedding = qSide,
                    qualityScore = 0.60f,
                    photoEpochMs = baseEpoch + 600_000L,
                    context = ctxWithBody,
                    isSideProfileOnly = true
                )
            ),
            candidates = listOf(established, rival)
        )
        assertEquals("person_7615dc_15", sideMulti[0]?.personId)

        // Control 1: steep side profile at 0.381 WITHOUT same-day body match stays blocked!
        val ctxNoBody = PhotoMatchContext(photoEpochMs = baseEpoch + 600_000L, albumId = "vac")
        assertNull(
            "Steep side profile at 0.381 without deep body match must stay blocked",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = qSide,
                candidates = listOf(established, rival),
                faceQuality = 0.60f,
                photoEpochMs = baseEpoch + 600_000L,
                context = ctxNoBody,
                isSideProfileOnly = true
            )
        )

        // Control 2: steep side profile at 0.381 WITH body match but close rival (margin=0.08 < 0.14) stays blocked!
        val qSideCloseRival = vecWithExactCosines(e0, e1, cosA = 0.381f, cosB = 0.360f, orth = e2)
        assertNull(
            "Body-corroborated steep side profile with close rival must stay blocked",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = qSideCloseRival,
                candidates = listOf(established, rival),
                faceQuality = 0.60f,
                photoEpochMs = baseEpoch + 600_000L,
                context = ctxWithBody,
                isSideProfileOnly = true
            )
        )

        // DSCF7349.JPG (p1=0.461) & DSCF7589.JPG (p1=0.478): established unnamed person with context boost passes background floor
        val contextBgEval = CandidateEval(
            eligible = true,
            effectiveSim = 0.54f,
            rawSim = 0.461f,
            matchedBand = FaceAgeBand.STANDARD,
            strongestCompatibleRaw = 0.461f
        )
        assertTrue(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.STANDARD,
                targetBand = FaceAgeBand.STANDARD,
                embeddingDim = 512,
                eval = contextBgEval,
                isCuratedUserPerson = false,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                hasStrongRecentSameOutfitBody = false,
                isEstablishedRecurringPerson = true
            )
        )
        // Control 3: non-established unnamed stranger at 0.461 stays strictly blocked!
        assertFalse(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.STANDARD,
                targetBand = FaceAgeBand.STANDARD,
                embeddingDim = 512,
                eval = contextBgEval,
                isCuratedUserPerson = false,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                hasStrongRecentSameOutfitBody = false,
                isEstablishedRecurringPerson = false
            )
        )
    }

    @Test
    fun `Gate 1 rescues wide-group corroborated angled faces and expands silent known-only BG memory to medium groups while blocking single-detector crowds`() {
        // 20250718_143450.jpg (px=34x51, rw=0.018, scrfd=0.76, ml=true, yolo=0.73, largeGroup=true)
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.76f,
                faceWidthPx = 34f,
                faceHeightPx = 51f,
                imageWidthPx = 1920f,
                isConfirmedLargeGroup = true,
                isCorroborated = true,
                yoloPersonScore = 0.73f
            )
        )
        // 20260620_135029.jpg (px=38x57, rw=0.020, scrfd=0.84, ml=true, yolo=0.88, largeGroup=true)
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.84f,
                faceWidthPx = 38f,
                faceHeightPx = 57f,
                imageWidthPx = 1920f,
                isConfirmedLargeGroup = true,
                isCorroborated = true,
                yoloPersonScore = 0.88f
            )
        )
        // Control: uncorroborated single-detector wide-group hit at rw=0.018 stays blocked!
        assertFalse(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.76f,
                faceWidthPx = 34f,
                faceHeightPx = 51f,
                imageWidthPx = 1920f,
                isConfirmedLargeGroup = true,
                isCorroborated = false,
                yoloPersonScore = 0.73f
            )
        )

        // DSCF7354.JPG idx=2 (px=19x20, pH=0.10, scrfd=0.85, corroborated=true, yolo=0.86, sceneP=3)
        assertTrue(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 318f,
                bboxTop = 900f,
                bboxRight = 337f,
                bboxBottom = 920f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f,
                eulerY = -1.7f,
                eulerX = 16.7f,
                eyeA = Point2D(323f, 907f),
                eyeB = Point2D(332f, 907f),
                scrfdConfidence = 0.85f,
                landmarkCount = 4,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.10f,
                preGateScenePersonCount = 3,
                totalCandidateCount = 4,
                corroborated = true
            )
        )

        // 20231019_124051.jpg (px=30x41, pH=0.20, scrfd=0.87, corroborated=true, yolo=0.86, sceneP=8, cands=9)
        assertTrue(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 400f,
                bboxTop = 500f,
                bboxRight = 430f,
                bboxBottom = 541f,
                imageWidthPx = 2500f,
                imageHeightPx = 1800f,
                eulerY = 9.8f,
                eulerX = 2.0f,
                eyeA = Point2D(408f, 515f),
                eyeB = Point2D(422f, 515f),
                scrfdConfidence = 0.87f,
                landmarkCount = 4,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.20f,
                preGateScenePersonCount = 8,
                totalCandidateCount = 9,
                corroborated = true
            )
        )

        // Control 1: uncorroborated hit in 8-person crowd stays blocked!
        assertFalse(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 400f,
                bboxTop = 500f,
                bboxRight = 430f,
                bboxBottom = 541f,
                imageWidthPx = 2500f,
                imageHeightPx = 1800f,
                eulerY = 9.8f,
                eulerX = 2.0f,
                eyeA = Point2D(408f, 515f),
                eyeB = Point2D(422f, 515f),
                scrfdConfidence = 0.87f,
                landmarkCount = 4,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.20f,
                preGateScenePersonCount = 8,
                totalCandidateCount = 9,
                corroborated = false
            )
        )

        // Control 2: giant 20-person stadium crowd stays blocked!
        assertFalse(
            FaceClusteringEngine.isSparseSceneBackgroundMemoryCandidate(
                bboxLeft = 400f,
                bboxTop = 500f,
                bboxRight = 430f,
                bboxBottom = 541f,
                imageWidthPx = 2500f,
                imageHeightPx = 1800f,
                eulerY = 9.8f,
                eulerX = 2.0f,
                eyeA = Point2D(408f, 515f),
                eyeB = Point2D(422f, 515f),
                scrfdConfidence = 0.87f,
                landmarkCount = 4,
                yoloPersonScore = 0.86f,
                matchedPersonHeight = 0.20f,
                preGateScenePersonCount = 20,
                totalCandidateCount = 16,
                corroborated = true
            )
        )
    }
}
