package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.CandidateEval
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoMatchContext
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class LiveRebuildV21021AuditFixesTest {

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
        // Assumes unit vectors `a` and `b` lie in span(a, bOrth) and `orth` is orthogonal to both.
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

    private fun animalAssessment(vararg entries: Pair<Int, Float>): AnimalTaxonomy.Analysis {
        val probs = FloatArray(1000)
        for ((idx, v) in entries) probs[idx] = v
        return AnimalTaxonomy.analyze(probs)
    }

    @Test
    fun `solo outdoor humans in zero-animal scenes defer false ImageNet animalTax hits to SigLIP jury while real animal scenes stay blocked`() {
        val zeroAnimalScene = animalAssessment(220 to 0.0195f) // DSCF7658.JPG: sceneAni=0.0195, scenePri=0.0
        val zeroAnimalScene2 = animalAssessment(220 to 0.027f) // DSCF6599.JPG: sceneAni=0.027, scenePri=0.0
        val monkeyScene = animalAssessment(373 to 0.45f) // macaque in scene

        // DSCF7658.JPG: solo hiker (scrfd=0.905, yolo=0.883, crop pri=0.625) in zero-animal scene
        assertTrue(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = false,
                confirmedHumanGroupScene = false,
                humanFaceCount = 1,
                preGateScenePersonCount = 1,
                wholePhotoAnimal = zeroAnimalScene,
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.905f,
                yoloPersonScore = 0.883f,
                corroborated = true,
                meshConfirmed = false,
                cropPrimateMass = 0.625f
            )
        )

        // DSCF6599.JPG: solo person (scrfd=0.695, yolo=0.602, Sussex spaniel=0.301, crop pri=0.039)
        assertTrue(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = false,
                confirmedHumanGroupScene = false,
                humanFaceCount = 1,
                preGateScenePersonCount = 1,
                wholePhotoAnimal = zeroAnimalScene2,
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.695f,
                yoloPersonScore = 0.602f,
                corroborated = true,
                meshConfirmed = false,
                cropPrimateMass = 0.039f
            )
        )

        // Control 1: real monkey scene (scenePri=0.45) stays blocked
        assertFalse(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = false,
                confirmedHumanGroupScene = false,
                humanFaceCount = 1,
                preGateScenePersonCount = 1,
                wholePhotoAnimal = monkeyScene,
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.91f,
                yoloPersonScore = 0.88f,
                corroborated = true,
                meshConfirmed = true,
                cropPrimateMass = 0.60f
            )
        )

        // Control 2: face overlapping a YOLO scene animal stays blocked
        assertFalse(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = false,
                confirmedHumanGroupScene = false,
                humanFaceCount = 1,
                preGateScenePersonCount = 1,
                wholePhotoAnimal = zeroAnimalScene,
                overlapsSceneAnimal = true,
                confirmedFace = true,
                landmarkCount = 4,
                scrfdConfidence = 0.91f,
                yoloPersonScore = 0.88f,
                corroborated = true,
                meshConfirmed = true,
                cropPrimateMass = 0.02f
            )
        )

        // Control 3: unconfirmed face (confirmedFace=false) stays blocked
        assertFalse(
            SmartRecognitionManager.shouldDeferGroupAnimalVetoToJury(
                animalTaxVeto = true,
                siglipAvailable = true,
                hasGroupEvidence = false,
                confirmedHumanGroupScene = false,
                humanFaceCount = 1,
                preGateScenePersonCount = 1,
                wholePhotoAnimal = zeroAnimalScene,
                overlapsSceneAnimal = false,
                confirmedFace = false,
                landmarkCount = 4,
                scrfdConfidence = 0.91f,
                yoloPersonScore = 0.88f,
                corroborated = false,
                meshConfirmed = false,
                cropPrimateMass = 0.02f
            )
        )
    }

    @Test
    fun `strong ML Kit human skin and mouth cue defers objVocab primate hits to jury while toys artwork and monkeys stay blocked`() {
        val hikerCropLabels = listOf("Skin" to 0.93f, "Smile" to 0.84f, "Mouth" to 0.78f, "Person" to 0.82f)
        val hikerSceneLabels = listOf("Bridge" to 0.94f, "Vacation" to 0.82f, "Leisure" to 0.79f)

        // DSCF7767 / DSCF7662 / DSCF7347 / DSCF7346: living human face with strong Skin + Mouth/Smile
        assertTrue(
            SmartRecognitionManager.hasStrongMlHumanSkinMouthForJury(
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                cropMlLabels = hikerCropLabels,
                sceneMlLabels = hikerSceneLabels
            )
        )

        // Control 1: explicit Monkey / Wildlife ML Kit label stays blocked
        assertFalse(
            SmartRecognitionManager.hasStrongMlHumanSkinMouthForJury(
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                cropMlLabels = hikerCropLabels + ("Monkey" to 0.52f),
                sceneMlLabels = hikerSceneLabels
            )
        )

        // Control 2: figurine / toy cue stays blocked
        assertFalse(
            SmartRecognitionManager.hasStrongMlHumanSkinMouthForJury(
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                cropMlLabels = hikerCropLabels + ("Toy" to 0.82f),
                sceneMlLabels = hikerSceneLabels
            )
        )

        // Control 3: artwork / drawing cue stays blocked
        assertFalse(
            SmartRecognitionManager.hasStrongMlHumanSkinMouthForJury(
                overlapsSceneAnimal = false,
                confirmedFace = true,
                landmarkCount = 4,
                cropMlLabels = hikerCropLabels + ("Drawing" to 0.80f),
                sceneMlLabels = hikerSceneLabels
            )
        )

        // Control 4: overlapping scene animal stays blocked
        assertFalse(
            SmartRecognitionManager.hasStrongMlHumanSkinMouthForJury(
                overlapsSceneAnimal = true,
                confirmedFace = true,
                landmarkCount = 4,
                cropMlLabels = hikerCropLabels,
                sceneMlLabels = hikerSceneLabels
            )
        )
    }

    @Test
    fun `unmistakable outdoor living bodies survive tiny non-face-object cosine ties while pareidolia stays blocked`() {
        // DSCF7050.JPG: dead-center pier/lake subject (tight=0.113 vs nfo=0.113, scrfd=0.62, ml=true, yolo=0.90, pH=0.33, real=0.94, clear=0.93)
        val dscf7050 = SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.62f,
            landmarkCompletenessCount = 4,
            yoloPersonScore = 0.90f,
            matchedPersonHeight = 0.33f,
            confirmedHumanGroupScene = false,
            realHumanProb = 0.94f,
            topNonHumanProb = 0.03f,
            clearFaceOccProb = 0.93f,
            dominantOccProb = 0.04f,
            tightRealHumanScore = 0.113f,
            dualDetectorCorroborated = true,
            nonFaceObjectScore = 0.113f
        )
        assertTrue("DSCF7050 dead-center living body on 0.000 nfo tie must be corroborated", dscf7050)
        assertFalse(
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.113f,
                nonFaceObjectCos = 0.113f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = dscf7050
            )
        )

        // DSCF7054.JPG: single-detector SCRFD=0.56 with yolo=0.95, pH=0.30, real=0.91, clear=0.86, tight=0.112 vs nfo=0.114
        val dscf7054 = SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.56f,
            landmarkCompletenessCount = 4,
            yoloPersonScore = 0.95f,
            matchedPersonHeight = 0.30f,
            confirmedHumanGroupScene = false,
            realHumanProb = 0.91f,
            topNonHumanProb = 0.04f,
            clearFaceOccProb = 0.86f,
            dominantOccProb = 0.08f,
            tightRealHumanScore = 0.112f,
            dualDetectorCorroborated = false,
            nonFaceObjectScore = 0.114f
        )
        assertTrue("DSCF7054 strong YOLO living body on 0.002 nfo tie must be corroborated", dscf7054)

        // Control 1: pareidolia with no YOLO body stays blocked
        assertFalse(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.62f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.0f,
                matchedPersonHeight = 0.0f,
                confirmedHumanGroupScene = false,
                realHumanProb = 0.94f,
                topNonHumanProb = 0.03f,
                clearFaceOccProb = 0.93f,
                dominantOccProb = 0.04f,
                tightRealHumanScore = 0.113f,
                dualDetectorCorroborated = true,
                nonFaceObjectScore = 0.113f
            )
        )

        // Control 2: clear non-face-object gap (> 0.006) stays blocked
        assertFalse(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.62f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.33f,
                confirmedHumanGroupScene = false,
                realHumanProb = 0.94f,
                topNonHumanProb = 0.03f,
                clearFaceOccProb = 0.93f,
                dominantOccProb = 0.04f,
                tightRealHumanScore = 0.113f,
                dualDetectorCorroborated = true,
                nonFaceObjectScore = 0.130f
            )
        )

        // Control 3: low realHumanProb (0.54) stays blocked
        assertFalse(
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.62f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.33f,
                confirmedHumanGroupScene = false,
                realHumanProb = 0.54f,
                topNonHumanProb = 0.25f,
                clearFaceOccProb = 0.93f,
                dominantOccProb = 0.04f,
                tightRealHumanScore = 0.113f,
                dualDetectorCorroborated = true,
                nonFaceObjectScore = 0.113f
            )
        )
    }

    @Test
    fun `corroborated solo outdoor full-body subjects unlock Gate 1 while crowds and single-detector hits stay blocked`() {
        // DSCF7765.JPG: solo full-body vacation shot (px=37x47, scrfd=0.88, yolo=0.77, pH=0.14)
        assertTrue(
            SmartRecognitionManager.isCorroboratedOutdoorFullBodyGate1(
                preGateScenePersonCount = 1,
                totalCandidateCount = 1,
                corroborated = true,
                scrfdConfidence = 0.88f,
                landmarkCount = 4,
                yoloPersonScore = 0.77f,
                matchedPersonHeight = 0.14f,
                faceWidthPx = 37f,
                faceHeightPx = 47f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )

        // DSCF7022.JPG: solo full-body lakeside shot (px=43x52, scrfd=0.67, yolo=0.92, pH=0.17)
        assertTrue(
            SmartRecognitionManager.isCorroboratedOutdoorFullBodyGate1(
                preGateScenePersonCount = 1,
                totalCandidateCount = 1,
                corroborated = true,
                scrfdConfidence = 0.67f,
                landmarkCount = 4,
                yoloPersonScore = 0.92f,
                matchedPersonHeight = 0.17f,
                faceWidthPx = 43f,
                faceHeightPx = 52f,
                imageWidthPx = 1600f,
                imageHeightPx = 1067f
            )
        )

        // Control 1: 7-person crowd stays blocked
        assertFalse(
            SmartRecognitionManager.isCorroboratedOutdoorFullBodyGate1(
                preGateScenePersonCount = 7,
                totalCandidateCount = 4,
                corroborated = true,
                scrfdConfidence = 0.88f,
                landmarkCount = 4,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.16f,
                faceWidthPx = 37f,
                faceHeightPx = 47f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )

        // Control 2: single-detector uncorroborated hit stays blocked
        assertFalse(
            SmartRecognitionManager.isCorroboratedOutdoorFullBodyGate1(
                preGateScenePersonCount = 1,
                totalCandidateCount = 1,
                corroborated = false,
                scrfdConfidence = 0.88f,
                landmarkCount = 4,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.16f,
                faceWidthPx = 37f,
                faceHeightPx = 47f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )

        // Control 3: tiny distant speck (< 26px) stays blocked
        assertFalse(
            SmartRecognitionManager.isCorroboratedOutdoorFullBodyGate1(
                preGateScenePersonCount = 1,
                totalCandidateCount = 1,
                corroborated = true,
                scrfdConfidence = 0.88f,
                landmarkCount = 4,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.16f,
                faceWidthPx = 20f,
                faceHeightPx = 25f,
                imageWidthPx = 1067f,
                imageHeightPx = 1600f
            )
        )
    }

    @Test
    fun `corroborated YOLO turned profile unlocks neural profile geometry for manual tap DSCF7672 while uncorroborated crowd faces stay blocked`() {
        // User manual tap seq=558 on DSCF7672.JPG idx=1: px=32x38, imgW=1067, scrfd=0.83, ml=true, yolo=0.84
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.83f,
                faceWidthPx = 32f,
                faceHeightPx = 38f,
                imageWidthPx = 1067f,
                isConfirmedLargeGroup = false,
                isCorroborated = true,
                yoloPersonScore = 0.84f
            )
        )

        // Control 1: uncorroborated tiny profile (same as SmartRecognitionTest negative control) stays blocked
        assertFalse(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.85f,
                faceWidthPx = 36f,
                faceHeightPx = 46f,
                imageWidthPx = 1024f,
                isConfirmedLargeGroup = false,
                isCorroborated = false,
                yoloPersonScore = -1f
            )
        )

        // Control 2: weak YOLO background person stays blocked
        assertFalse(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.83f,
                faceWidthPx = 32f,
                faceHeightPx = 38f,
                imageWidthPx = 1067f,
                isConfirmedLargeGroup = false,
                isCorroborated = true,
                yoloPersonScore = 0.55f
            )
        )

        // Control 3: tiny distant background face (< 2.8% width) stays blocked
        assertFalse(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.85f,
                faceWidthPx = 24f,
                faceHeightPx = 30f,
                imageWidthPx = 1067f,
                isConfirmedLargeGroup = false,
                isCorroborated = true,
                yoloPersonScore = 0.88f
            )
        )
    }

    @Test
    fun `same-outing singleton split cannot poison established cluster margin and consecutive frame attaches to established cluster`() {
        val baseEpoch = 1_750_000_000_000L
        val e0 = unitVec512(0)
        val e1 = unitVec512(1)
        val e2 = unitVec512(2)
        val e3 = unitVec512(3)

        // Established 35-photo cluster E and its oblique 1-photo split S from DSCF7344 (cos(E, S) = 0.43, same outing)
        val embE = e0
        val embS = blendedVec512(e0, e1, 0.43f)
        val established = ClusterCandidate(
            personId = "person_established_35",
            centroid = embE,
            sampleCount = 35,
            isNamed = false,
            minPhotoEpochMs = baseEpoch - 3_600_000L,
            maxPhotoEpochMs = baseEpoch,
            photoIds = (1..35).mapTo(HashSet()) { "photo_e_$it" },
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val singletonSplit = ClusterCandidate(
            personId = "person_split_1",
            centroid = embS,
            sampleCount = 1,
            isNamed = false,
            minPhotoEpochMs = baseEpoch + 10_000L,
            maxPhotoEpochMs = baseEpoch + 10_000L,
            photoIds = setOf("photo_dscf7344"),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )

        assertTrue(
            FaceClusteringEngine.isSameOutingSingletonSplitOfEstablished(established, singletonSplit)
        )

        // Case A (DSCF7343): query matches E at 0.540 vs S at 0.525 (margin=0.015 < 0.04, below bypassSim 0.62) -> attaches to E!
        val queryDscf7343 = vecWithExactCosines(embE, embS, cosA = 0.540f, cosB = 0.525f, orth = e2)
        val matchA = FaceClusteringEngine.findBestMatchingCluster(
            embedding = queryDscf7343,
            candidates = listOf(established, singletonSplit),
            faceQuality = 0.68f,
            photoEpochMs = baseEpoch + 20_000L,
            context = PhotoMatchContext(photoEpochMs = baseEpoch + 20_000L)
        )
        assertNotNull("DSCF7343 must attach to established cluster instead of aborting on its own 1-photo split", matchA)
        assertEquals("person_established_35", matchA!!.personId)

        // Case B (DSCF7342): query matches S at 0.560 vs E at 0.547 (exact live gap=0.013 <= 0.025) -> redirects to established cluster E!
        val queryDscf7342 = vecWithExactCosines(embE, embS, cosA = 0.547f, cosB = 0.560f, orth = e2)
        val matchB = FaceClusteringEngine.findBestMatchingCluster(
            embedding = queryDscf7342,
            candidates = listOf(established, singletonSplit),
            faceQuality = 0.68f,
            photoEpochMs = baseEpoch + 30_000L,
            context = PhotoMatchContext(photoEpochMs = baseEpoch + 30_000L)
        )
        assertNotNull("DSCF7342 must redirect to established cluster instead of feeding 1-photo split", matchB)
        assertEquals("person_established_35", matchB!!.personId)

        // Negative Control 1: distinct non-split rival (cos(E, rival) = 0.15) STILL blocks on small margin (0.540 vs 0.525)
        val embRival = blendedVec512(e0, e3, 0.15f)
        val distinctRival = singletonSplit.copy(personId = "person_distinct_rival", centroid = embRival)
        assertFalse(FaceClusteringEngine.isSameOutingSingletonSplitOfEstablished(established, distinctRival))
        val queryAmbiguous = vecWithExactCosines(embE, embRival, cosA = 0.540f, cosB = 0.525f, orth = e2)
        val matchBlocked = FaceClusteringEngine.findBestMatchingCluster(
            embedding = queryAmbiguous,
            candidates = listOf(established, distinctRival),
            faceQuality = 0.68f,
            photoEpochMs = baseEpoch + 40_000L,
            context = PhotoMatchContext(photoEpochMs = baseEpoch + 40_000L)
        )
        assertNull("Close distinct rival must STILL abort on ambiguity margin", matchBlocked)

        // Negative Control 2: cannotLink or rejectedPairs disables singleton-split treatment
        val cannotLinkSplit = singletonSplit.copy(cannotLinkPersonIds = setOf(established.personId))
        assertFalse(FaceClusteringEngine.isSameOutingSingletonSplitOfEstablished(established, cannotLinkSplit))
        val rejKey = FaceClusteringEngine.canonicalPairKey(established.personId, singletonSplit.personId)
        assertFalse(
            FaceClusteringEngine.isSameOutingSingletonSplitOfEstablished(
                established,
                singletonSplit,
                rejectedPairs = setOf(rejKey)
            )
        )

        // Negative Control 3: a 3rd competing distinct cluster (sim=0.520 < S=0.525, margin=0.020 < 0.04) STILL blocks
        // even when runnerUp is a same-outing split fragment
        val thirdDistinct = ClusterCandidate(
            personId = "person_third_distinct",
            centroid = blendedVec512(queryDscf7343, e3, 0.520f),
            sampleCount = 6,
            isNamed = false,
            minPhotoEpochMs = baseEpoch - 86_400_000L,
            maxPhotoEpochMs = baseEpoch,
            photoIds = (1..6).mapTo(HashSet()) { "photo_t_$it" },
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val matchWithThirdRival = FaceClusteringEngine.findBestMatchingCluster(
            embedding = queryDscf7343,
            candidates = listOf(established, singletonSplit, thirdDistinct),
            faceQuality = 0.68f,
            photoEpochMs = baseEpoch + 50_000L,
            context = PhotoMatchContext(photoEpochMs = baseEpoch + 50_000L)
        )
        assertNull("Close 3rd distinct rival must STILL block even when runnerUp is a split fragment", matchWithThirdRival)
    }

    @Test
    fun `established unnamed recurring person with strong same-outfit body match passes background floor while strangers stay blocked`() {
        // DSCF7337.JPG (seq=10802): unnamed 22-photo established person on busy bridge, raw=0.4583, strong same-day torso match -> eff=0.55
        val dscf7337Eval = CandidateEval(
            eligible = true,
            effectiveSim = 0.55f,
            rawSim = 0.4583f,
            matchedBand = FaceAgeBand.STANDARD,
            strongestCompatibleRaw = 0.4583f,
            hasDeepBodyMatch = true,
            hasRecentDeepBodyMatch = true,
            recentDeepTorsoBonus = 0.08f
        )

        // Passes for established recurring unnamed person (both GlintR100 and AdaFace IR101)
        assertTrue(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.STANDARD,
                targetBand = FaceAgeBand.STANDARD,
                embeddingDim = 512,
                eval = dscf7337Eval,
                isCuratedUserPerson = false,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                hasStrongRecentSameOutfitBody = true,
                isEstablishedRecurringPerson = true
            )
        )
        assertTrue(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.STANDARD,
                targetBand = FaceAgeBand.STANDARD,
                embeddingDim = 512,
                eval = dscf7337Eval,
                isCuratedUserPerson = false,
                embeddingModelVersion = 0,
                hasStrongRecentSameOutfitBody = true,
                isEstablishedRecurringPerson = true
            )
        )

        // Control 1: non-established 1..3 photo unnamed stranger stays blocked at raw=0.4583
        assertFalse(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.STANDARD,
                targetBand = FaceAgeBand.STANDARD,
                embeddingDim = 512,
                eval = dscf7337Eval,
                isCuratedUserPerson = false,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                hasStrongRecentSameOutfitBody = true,
                isEstablishedRecurringPerson = false
            )
        )

        // Control 2: established unnamed person WITHOUT same-outfit body match stays blocked at raw=0.4583
        assertFalse(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.STANDARD,
                targetBand = FaceAgeBand.STANDARD,
                embeddingDim = 512,
                eval = dscf7337Eval,
                isCuratedUserPerson = false,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                hasStrongRecentSameOutfitBody = false,
                isEstablishedRecurringPerson = true
            )
        )

        // Control 3: youth face stays strictly blocked at raw=0.4583 even with same-outfit body match
        assertFalse(
            FaceClusteringEngine.passesBackgroundIdentityFloor(
                faceBand = FaceAgeBand.YOUNG_CHILD,
                targetBand = FaceAgeBand.YOUNG_CHILD,
                embeddingDim = 512,
                eval = dscf7337Eval.copy(matchedBand = FaceAgeBand.YOUNG_CHILD),
                isCuratedUserPerson = false,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
                hasStrongRecentSameOutfitBody = true,
                isEstablishedRecurringPerson = true
            )
        )
    }
}
