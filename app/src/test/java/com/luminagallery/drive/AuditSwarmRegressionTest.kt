package com.luminagallery.drive

import com.luminagallery.drive.data.local.dao.LightFaceRow
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FacePrototype
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.VideoTrackObservation
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonalLibraryCalibrator
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.widget.WidgetSmartFilter
import com.luminagallery.drive.widget.WidgetTagMatchMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.sqrt

/**
 * Comprehensive regression & speed-verification test suite for the 5-agent detection,
 * grouping, concurrency, UI/sync, and speed audit fixes.
 */
class AuditSwarmRegressionTest {

    private fun randUnit(rng: Random, dim: Int): FloatArray {
        val v = FloatArray(dim) { rng.nextGaussian().toFloat() }
        return FaceClusteringEngine.l2Normalize(v)
    }

    private fun atCosine(base: FloatArray, noise: FloatArray, targetCos: Float): FloatArray {
        val dim = base.size
        var dot = 0f
        for (i in 0 until dim) dot += base[i] * noise[i]
        val ortho = FloatArray(dim) { i -> noise[i] - dot * base[i] }
        val uOrtho = FaceClusteringEngine.l2Normalize(ortho)
        val sinVal = sqrt((1f - targetCos * targetCos).coerceAtLeast(0f))
        return FaceClusteringEngine.l2Normalize(
            FloatArray(dim) { i -> base[i] * targetCos + uOrtho[i] * sinVal }
        )
    }

    private fun probsWith(vararg entries: Pair<Int, Float>): FloatArray {
        val probs = FloatArray(1000)
        for ((idx, v) in entries) probs[idx] = v
        return probs
    }

    // 1. Opt-in Horse in paddock/pasture works AND non-horse wildlife stays blocked when opt-in ON
    @Test
    fun optInHorseDetectedInPaddock_andWildlifeStaysBlockedWhenOptInEnabled() {
        val allOptIn = PetSpecies.entries.toSet()

        // Non-sorrel horse with YOLO HORSE + ML Kit Farm/Pasture/Horse labels + mild hoofed bleed
        val horseProbs = probsWith(339 to 0.28f, 340 to 0.01f, 345 to 0.08f) // 339 = sorrel, 345 = ox/hoofed bleed
        val horseAnalysis = AnimalTaxonomy.analyze(horseProbs)
        val horseDet = PetRecognitionEngine.detectDomesticPet(
            probs = horseProbs,
            analysis = horseAnalysis,
            mlKitLabels = listOf("Horse" to 0.90f, "Farm" to 0.72f, "Pasture" to 0.65f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_HORSE,
            semanticScore = 0.85f,
            deferWildToJury = true,
            enabledSpecies = allOptIn
        )
        assertNotNull("Opt-in horse in paddock must be detected", horseDet)
        assertEquals(PetSpecies.HORSE, horseDet?.species)

        // Pig / cow must STILL be blocked as a Dog/Cat even when HORSE & REPTILE opt-in are enabled!
        val pigProbs = probsWith(341 to 0.72f, 207 to 0.14f) // 341 = hog/pig, 207 = golden retriever
        val pigAnalysis = AnimalTaxonomy.analyze(pigProbs)
        val pigDet = PetRecognitionEngine.detectDomesticPet(
            probs = pigProbs,
            analysis = pigAnalysis,
            mlKitLabels = listOf("Pig" to 0.80f, "Farm" to 0.75f),
            isLocalizedCrop = true,
            deferWildToJury = true,
            enabledSpecies = allOptIn
        )
        assertNull("Pig must remain rejected even when opt-in Horse & Reptile are ON", pigDet)

        // Wild outdoor bird stays rejected when BIRD is OFF (default 5 pets)
        val birdProbs = probsWith(88 to 0.85f) // macaw
        val birdDet = PetRecognitionEngine.detectDomesticPet(
            probs = birdProbs,
            analysis = AnimalTaxonomy.analyze(birdProbs),
            mlKitLabels = listOf("Parrot" to 0.90f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_BIRD,
            semanticScore = 0.88f,
            enabledSpecies = PetSpecies.DEFAULT_ENABLED
        )
        assertNull("Disabled opt-in BIRD must not be detected under DEFAULT_ENABLED", birdDet)
    }

    // 2. judgeOptInPet wide non-animal contrast check + clean acceptance
    @Test
    fun judgeOptInPet_acceptsRealHorseAndRejectsWideNonAnimalContrast() {
        val accepted = SubjectVerificationJury.judgeOptInPet(
            tightTargetCos = 0.24f,
            tightBestRivalAnimalCos = 0.11f,
            tightBestContrastCos = 0.08f,
            tightToyContrastCos = 0.05f,
            wideTargetCos = 0.23f,
            wideBestRivalAnimalCos = 0.10f,
            wideToyContrastCos = 0.05f,
            wideBestContrastCos = 0.09f
        )
        assertFalse("Real opt-in horse/reptile must be accepted", accepted.reject)

        val rejectedWideContrast = SubjectVerificationJury.judgeOptInPet(
            tightTargetCos = 0.21f,
            tightBestRivalAnimalCos = 0.10f,
            tightBestContrastCos = 0.19f,
            tightToyContrastCos = 0.06f,
            wideTargetCos = 0.16f,
            wideBestRivalAnimalCos = 0.10f,
            wideToyContrastCos = 0.05f,
            wideBestContrastCos = 0.26f
        )
        assertTrue("Wide non-animal contrast dominating target must reject", rejectedWideContrast.reject)
    }

    // 3. Pet V2 negative OpenNoodle-B head cosine is NOT treated as "unavailable"
    @Test
    fun petV2NegativeHeadCosine_distinguishedFromUnavailableSentinel() {
        val rng = Random(42L)
        val body = randUnit(rng, PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM)
        val headA = randUnit(rng, 512)
        val headOpp = FloatArray(512) { -headA[it] } // cosine = -1.0f

        val candA = ClusterCandidate(
            personId = "dog_a", centroid = body, sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_DOG, petHeadCentroid = headA
        )
        val candB = ClusterCandidate(
            personId = "dog_b", centroid = body, sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_DOG, petHeadCentroid = headOpp
        )
        val candNoHead = ClusterCandidate(
            personId = "dog_c", centroid = body, sampleCount = 3,
            entityKind = PersonClusterEntity.KIND_PET_DOG, petHeadCentroid = null
        )

        val oppSim = PetRecognitionEngine.evaluateDualPetHeadPair(candA, candB)
        assertTrue("Opposite heads must return negative cosine > sentinel, got $oppSim",
            oppSim < -0.5f && oppSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD)

        val missingSim = PetRecognitionEngine.evaluateDualPetHeadPair(candA, candNoHead)
        assertEquals(PetRecognitionEngine.HEAD_SIM_UNAVAILABLE, missingSim, 1e-4f)
    }

    // 4. Pet V2 video track pooling uses Pet V2 thresholds (links tracks at 0.62 cosine)
    @Test
    fun petV2VideoTracks_linkAtV2CosineScale() {
        val rng = Random(99L)
        val baseDog = randUnit(rng, PetRecognitionEngine.PET_V2_DOG_EMBEDDING_DIM)
        val frame0 = atCosine(baseDog, randUnit(rng, baseDog.size), 0.78f)
        val frame1 = atCosine(baseDog, randUnit(rng, baseDog.size), 0.76f)
        val clusterDog = ClusterCandidate(
            personId = "dog_v2", centroid = baseDog, sampleCount = 4, isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_DOG
        )
        val obs = listOf(
            VideoTrackObservation(
                frameIndex = 0, observationIndex = 0, embedding = frame0, qualityScore = 0.80f,
                bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.5f, bboxBottom = 0.5f
            ),
            VideoTrackObservation(
                frameIndex = 1, observationIndex = 1, embedding = frame1, qualityScore = 0.78f,
                bboxLeft = 0.22f, bboxTop = 0.2f, bboxRight = 0.52f, bboxBottom = 0.5f
            )
        )
        val matches = PetRecognitionEngine.matchPooledVideoPetTracks(
            species = PetSpecies.DOG,
            observations = obs,
            candidates = listOf(clusterDog),
            alreadyUsedPersonIds = emptySet()
        )
        assertTrue("Pet V2 Dog video tracks must link cleanly into cluster", matches.isNotEmpty())
        assertEquals("dog_v2", matches.first().personId)
    }

    // 5. Foreshortened 60° profile does NOT flip 180° in orderAnatomicalEyePair
    @Test
    fun orderAnatomicalEyePair_foreshortenedProfileDoesNotFlip() {
        // Person facing right at ~62° profile: leftEye=(100,100), rightEye=(112,102), nose=(135,128), mouth=(128,158)
        // eyeLen = ~12.2px, anchorLen = ~50px -> eyeLen < anchorLen * 0.28f
        val leftEye = Point2D(100f, 100f)
        val rightEye = Point2D(112f, 102f)
        val nose = Point2D(135f, 128f)
        val mouth = Point2D(128f, 158f)
        val (orderedL, orderedR) = FaceClusteringEngine.orderAnatomicalEyePair(leftEye, rightEye, nose, mouth)
        assertEquals("Foreshortened profile must keep anatomically consistent x-order", leftEye, orderedL)
        assertEquals(rightEye, orderedR)
    }

    // 6. Monotonic age timeline blocks reversed STANDARD -> YOUNG_CHILD match
    @Test
    fun monotonicAgeTimeline_blocksStandardPredatingYoungChild() {
        val rng = Random(7L)
        val vec = randUnit(rng, 512)
        val t2018 = 1_514_764_800_000L // Jan 2018
        val t2023 = 1_672_531_200_000L // Jan 2023
        val childCluster = ClusterCandidate(
            personId = "kid",
            centroid = vec,
            sampleCount = 4,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t2023,
            maxPhotoEpochMs = t2023 + 86_400_000L * 30L,
            prototypes = listOf(
                FacePrototype(vec, FaceAgeBand.YOUNG_CHILD, t2023, t2023 + 86_400_000L * 30L, 4)
            )
        )
        assertFalse(
            "Adult STANDARD photo from 2018 cannot belong to someone who was YOUNG_CHILD in 2023",
            FaceClusteringEngine.isMonotonicAgeTimelineCompatible(FaceAgeBand.STANDARD, t2018, childCluster)
        )
        assertTrue(
            "Adult STANDARD photo from 2026 can belong to someone who was YOUNG_CHILD in 2023",
            FaceClusteringEngine.isMonotonicAgeTimelineCompatible(FaceAgeBand.STANDARD, t2023 + 3L * 365L * 86_400_000L, childCluster)
        )
    }

    // 7. α-QE enforces isNoDrift stricter floor & scores non-anchor rivals
    @Test
    fun alphaQe_protectsNoDriftFacesAndChecksNonAnchorRivals() {
        val rng = Random(123L)
        val base = randUnit(rng, 512)
        val anchor = ClusterCandidate(
            personId = "anchor_1", centroid = base, sampleCount = 6, isNamed = true,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            photoIds = setOf("a1", "a2", "a3", "a4", "a5", "a6")
        )
        val src = ClusterCandidate(
            personId = "src_1", centroid = atCosine(base, randUnit(rng, 512), 0.44f), sampleCount = 1,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            photoIds = setOf("s1")
        )
        val noDriftFace = RetroactiveFaceCandidate(
            faceId = "f_nodrift", itemId = "s1", sourcePersonId = "src_1",
            embedding = atCosine(base, randUnit(rng, 512), 0.44f),
            qualityScore = 0.42f, isNoDrift = true
        )
        val movesNoDrift = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
            anchors = listOf(anchor),
            smallFaces = listOf(noDriftFace),
            allClusters = listOf(anchor, src)
        )
        assertTrue("Degraded isNoDrift face at 0.44 cosine must NOT be auto-pulled by α-QE", movesNoDrift.isEmpty())

        // Non-anchor rival almost identical to the query face blocks ambiguous pull
        val queryEmb = atCosine(base, randUnit(rng, 512), 0.56f)
        val rivalCluster = ClusterCandidate(
            personId = "rival_2photo", centroid = atCosine(queryEmb, randUnit(rng, 512), 0.55f),
            sampleCount = 2, isNamed = false,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            photoIds = setOf("r1", "r2")
        )
        val src2 = ClusterCandidate(
            personId = "src_2", centroid = queryEmb, sampleCount = 1,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            photoIds = setOf("s2")
        )
        val ambigFace = RetroactiveFaceCandidate(
            faceId = "f_ambig", itemId = "s2", sourcePersonId = "src_2",
            embedding = queryEmb, qualityScore = 0.72f, isNoDrift = false
        )
        val movesAmbig = FaceClusteringEngine.refineUnconfirmedFaceAssignments(
            anchors = listOf(anchor),
            smallFaces = listOf(ambigFace),
            allClusters = listOf(anchor, rivalCluster, src2)
        )
        assertTrue("Close non-anchor rival must veto ambiguous α-QE move", movesAmbig.isEmpty())
    }

    // 8. Qwen Pair Judge requires coat verification for non-bird pets & enforces Pet V2 Dog 0.50 floor
    @Test
    fun qwenPairJudge_enforcesRequiredCoatAndPetV2DogFloor() {
        val noCoatVerdict = QwenRoleReasonerCore.decidePairJudgeVerdict(
            pSame = 0.92f, isPet = true, isCrossAgeOrMultiYearBridge = false,
            rawSim = 0.65f, hasSamePhotoConflict = false, petCoatSim = null,
            isPetV2 = true, isBird = false, requireCoatVerification = true
        )
        assertEquals(
            "Non-bird pet without coat verification must NOT auto-merge silently",
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            noCoatVerdict
        )

        val dogBelowFloor = QwenRoleReasonerCore.decidePairJudgeVerdict(
            pSame = 0.90f, isPet = true, isCrossAgeOrMultiYearBridge = false,
            rawSim = 0.45f, hasSamePhotoConflict = false, petCoatSim = 0.90f,
            isPetV2 = true, isPetV2Dog = true, isBird = false, requireCoatVerification = true
        )
        assertEquals(
            "736-d Pet V2 Dog at 0.45 rawSim must NOT auto-merge (min 0.50)",
            QwenRoleReasonerCore.PairJudgeVerdict.KEEP_FOR_USER,
            dogBelowFloor
        )
    }

    // 9. PersonMemoryEngine drops positive whole-photo anchor when whole-photo exclusion exists
    @Test
    fun personMemoryEngine_wholePhotoExclusionDropsPositiveWholePhotoAnchor() {
        val pos = SavedPersonAnchorEntity(
            anchorId = "a_pos", memoryId = "mem1", itemId = "item_1",
            bboxLeft = 0f, bboxTop = 0f, bboxRight = 1f, bboxBottom = 1f,
            originGroupId = "manual_tag_1", isUserAssigned = true, isExcluded = false,
            qualityScore = 0.2f, updatedAtEpochMs = 100L
        )
        val excl = SavedPersonAnchorEntity(
            anchorId = "a_excl", memoryId = "mem1", itemId = "item_1",
            bboxLeft = 0f, bboxTop = 0f, bboxRight = 1f, bboxBottom = 1f,
            originGroupId = "excl_1", isUserAssigned = true, isExcluded = true,
            qualityScore = 0.2f, updatedAtEpochMs = 200L
        )
        val pruned = PersonMemoryEngine.pruneAndDeduplicateAnchors(listOf(pos, excl))
        assertTrue("Exclusion anchor must survive", pruned.any { it.isExcluded && it.itemId == "item_1" })
        assertFalse("Conflicting positive whole-photo anchor must be dropped", pruned.any { !it.isExcluded && it.itemId == "item_1" })
    }

    // 10. SmartObjectVocabulary preserves pet tags & supports Horse/Reptile synonyms
    @Test
    fun smartObjectVocabulary_preservesActivePetTagsAndOptInSynonyms() {
        val merged = SmartObjectVocabulary.mergeSemanticAnimalLabels(
            currentLabels = listOf("Outdoor", "Grass", "Park", "Tree", "Sunlight", "Dog", "Pet"),
            semanticAnimalTags = listOf("Deer", "Fox"),
            hasDetectedPet = true
        )
        assertTrue("Active Dog tag must never be truncated", merged.contains("Dog"))
        assertTrue("Active Pet tag must never be truncated", merged.contains("Pet"))

        val horseTokens = SmartObjectVocabulary.buildSearchTokens(listOf("Horse"))
        assertTrue(SmartObjectVocabulary.tokensMatch(horseTokens, "pony"))
        assertTrue(SmartObjectVocabulary.tokensMatch(horseTokens, "foal"))
        val reptileTokens = SmartObjectVocabulary.buildSearchTokens(listOf("Reptile"))
        assertTrue(SmartObjectVocabulary.tokensMatch(reptileTokens, "tortoise"))
        assertTrue(SmartObjectVocabulary.tokensMatch(reptileTokens, "gecko"))
    }

    // 11. WidgetSmartFilter respects enabledPetSpecies, skipYoungChildren & Horse/Reptile tags
    @Test
    fun widgetSmartFilter_respectsSettingsAndAllEightPetSpecies() {
        val horse = PersonClusterEntity(
            personId = "p_horse", name = "", isHidden = false, isFavorite = false,
            coverFaceId = "f_h1", coverPhotoId = "img_h1", coverCropPath = null,
            centroidBlob = ByteArray(0), sampleCount = 3, updatedAtEpochMs = 1L,
            entityKind = PersonClusterEntity.KIND_PET_HORSE
        )
        val reptile = PersonClusterEntity(
            personId = "p_rep", name = "Spike", isHidden = false, isFavorite = false,
            coverFaceId = "f_r1", coverPhotoId = "img_r1", coverCropPath = null,
            centroidBlob = ByteArray(0), sampleCount = 2, updatedAtEpochMs = 1L,
            entityKind = PersonClusterEntity.KIND_PET_REPTILE
        )
        val baby = PersonClusterEntity(
            personId = "p_baby", name = "", isHidden = false, isFavorite = false,
            coverFaceId = "f_b1", coverPhotoId = "img_b1", coverCropPath = null,
            centroidBlob = ByteArray(0), sampleCount = 4, updatedAtEpochMs = 1L,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = PersonClusterEntity.AGE_INFANT_OR_TODDLER
        )
        val faces = listOf(
            LightFaceRow("f_h1", "img_h1", "p_horse", 0.8f, null),
            LightFaceRow("f_h2", "img_h2", "p_horse", 0.8f, null),
            LightFaceRow("f_h3", "img_h3", "p_horse", 0.8f, null),
            LightFaceRow("f_r1", "img_r1", "p_rep", 0.8f, null),
            LightFaceRow("f_r2", "img_r2", "p_rep", 0.8f, null),
            LightFaceRow("f_b1", "img_b1", "p_baby", 0.8f, null)
        )
        val visible = setOf("img_h1", "img_h2", "img_h3", "img_r1", "img_r2", "img_b1")

        // Default settings + skipYoungChildren=true: unnamed horse & unnamed baby hidden; named reptile visible!
        val optsDefault = WidgetSmartFilter.buildPersonOptions(
            persons = listOf(horse, reptile, baby),
            faces = faces,
            visibleLocalPhotoIds = visible,
            enabledPetSpecies = PersonClusterEntity.DEFAULT_ENABLED_PET_KINDS,
            skipYoungChildren = true
        )
        assertEquals(listOf("p_rep"), optsDefault.map { it.personId })

        // Opt-in enabled + skipYoungChildren=false: all 3 visible
        val optsAll = WidgetSmartFilter.buildPersonOptions(
            persons = listOf(horse, reptile, baby),
            faces = faces,
            visibleLocalPhotoIds = visible,
            enabledPetSpecies = PersonClusterEntity.ALL_PET_KINDS,
            skipYoungChildren = false
        )
        assertEquals(3, optsAll.size)

        // Tag options & matching include Horse and Reptile clusters
        val tags = WidgetSmartFilter.buildTagOptions(
            visibleLocalPhotoIds = visible,
            smartEntries = emptyList(),
            annotations = emptyList(),
            persons = listOf(horse, reptile),
            faces = faces
        )
        assertTrue(tags.any { it.label == "Horse" && it.photoCount == 3 })
        assertTrue(tags.any { it.label == "Reptile" && it.photoCount == 2 })
        val matchedPony = WidgetSmartFilter.resolveMatchingPhotoIdsForTags(
            selectedTags = listOf("pony"),
            matchMode = WidgetTagMatchMode.ANY,
            visibleLocalPhotoIds = visible,
            smartEntries = emptyList(),
            annotations = emptyList(),
            persons = listOf(horse, reptile),
            faces = faces
        )
        assertEquals(setOf("img_h1", "img_h2", "img_h3"), matchedPony)
    }

    // 12. PersonalLibraryCalibrator thread-safety & cache invalidation on mutation
    @Test
    fun personalLibraryCalibrator_threadSafeAndSensitiveToClusterChanges() {
        PersonalLibraryCalibrator.clearCache()
        val rng = Random(77L)
        val clusters = (0 until 12).map { i ->
            val v = randUnit(rng, 512)
            ClusterCandidate(
                personId = "p_$i",
                centroid = v,
                sampleCount = 6,
                isNamed = true,
                photoIds = setOf("ph_${i}_1", "ph_${i}_2", "ph_${i}_3"),
                prototypes = listOf(FacePrototype(v, FaceAgeBand.STANDARD, 0L, 0L, 6))
            )
        }
        val pool = Executors.newFixedThreadPool(4)
        try {
            val query = clusters.first().centroid
            val tasks = (0 until 8).map {
                Callable<Float> {
                    val model = PersonalLibraryCalibrator.getOrFit(
                        candidates = clusters,
                        rejectedPairs = emptySet(),
                        targetEntityKind = PersonClusterEntity.KIND_HUMAN,
                        targetDim = 512
                    )
                    assertNotNull(model)
                    model!!.score(query, "p_0")!!
                }
            }
            val scores = pool.invokeAll(tasks).map { it.get() }
            assertTrue("All concurrent calibrations must return identical race-free scores",
                scores.all { kotlin.math.abs(it - scores.first()) < 1e-6f })
        } finally {
            pool.shutdown()
        }
        // Mutating ageBand or negativePrototypes must produce a new cache entry (different fingerprint)
        val modelBefore = PersonalLibraryCalibrator.getOrFit(clusters, emptySet(), PersonClusterEntity.KIND_HUMAN, 512)
        val mutated = clusters.mapIndexed { idx, c ->
            if (idx == 0) c.copy(ageBand = FaceAgeBand.YOUNG_CHILD, negativePrototypes = listOf(randUnit(rng, 512))) else c
        }
        val modelAfter = PersonalLibraryCalibrator.getOrFit(mutated, emptySet(), PersonClusterEntity.KIND_HUMAN, 512)
        assertNotNull(modelBefore)
        assertNotNull(modelAfter)
        assertTrue("Mutated clusters must invalidate PersonalLibraryCalibrator cache", modelBefore !== modelAfter)
    }

    // 13. Speed microbenchmarks: Chord-pruned merge suggestions, zero-alloc evaluation, fused pet LAB
    @Test
    fun speedBenchmarks_hotLoopsStayBlazingFast() {
        val rng = Random(2026L)
        val clusters = (0 until 120).map { i ->
            val c = randUnit(rng, 512)
            val protos = (0 until 6).map {
                FacePrototype(atCosine(c, randUnit(rng, 512), 0.85f), FaceAgeBand.STANDARD, 0L, 0L, 2)
            }
            ClusterCandidate(
                personId = "c_$i",
                centroid = c,
                sampleCount = 12,
                isNamed = i < 20,
                prototypes = protos,
                embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
            )
        }

        // Warmup + measure findInteractiveMergeSuggestions (7,140 pairs × 6×6 protos = 257k dot products unpruned)
        FaceClusteringEngine.findInteractiveMergeSuggestions(clusters.take(20), emptySet())
        val t0 = System.nanoTime()
        val sug = FaceClusteringEngine.findInteractiveMergeSuggestions(clusters, emptySet())
        val mergeMs = (System.nanoTime() - t0) / 1_000_000.0

        // Measure 10,000 evaluateFaceAgainstCandidate calls (centroid fast-check + chord pruning + zero-alloc arrays)
        val query = randUnit(rng, 512)
        val ctx = FaceClusteringEngine.PhotoMatchContext(photoEpochMs = 1_750_000_000_000L)
        val t1 = System.nanoTime()
        var evalSum = 0f
        for (rep in 0 until 80) {
            for (cand in clusters) {
                val r = FaceClusteringEngine.evaluateFaceAgainstCandidate(
                    embedding = query,
                    faceAgeBand = FaceAgeBand.STANDARD,
                    faceQuality = 0.78f,
                    context = ctx,
                    candidate = cand
                )
                if (r.eligible) evalSum += r.rawSim
            }
        }
        val evalMs = (System.nanoTime() - t1) / 1_000_000.0

        // Measure fused single-pass CIE-LAB computeMaskedCoatAndSpatialDescriptors (100 × 112×112 crops)
        val pixels = IntArray(112 * 112) { idx ->
            val r = (idx * 37) and 0xFF
            val g = (idx * 73) and 0xFF
            val b = (idx * 19) and 0xFF
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        val mask = FloatArray(112 * 112) { if (it % 3 != 0) 0.9f else 0.1f }
        PetRecognitionEngine.computeMaskedCoatAndSpatialDescriptors(pixels, 112, 112, mask, 112, 112, 1.0f)
        val t2 = System.nanoTime()
        var coatDim = 0
        var spatialDim = 0
        for (k in 0 until 100) {
            val (coat, spatial) = PetRecognitionEngine.computeMaskedCoatAndSpatialDescriptors(
                pixels, 112, 112, mask, 112, 112, 1.0f
            )
            coatDim = coat.size
            spatialDim = spatial.size
        }
        val fusedLabMs = (System.nanoTime() - t2) / 1_000_000.0

        assertEquals(PetRecognitionEngine.PET_COAT_SLOTS, coatDim)
        assertEquals(PetRecognitionEngine.PET_SPATIAL_SLOTS, spatialDim)
        println(
            "AUDIT_SPEED_BENCH | MergeSuggestions(120c,7140p)=${"%.1f".format(mergeMs)}ms (sug=${sug.size}) | " +
                "EvalFace(9600x)=${"%.1f".format(evalMs)}ms (sum=${"%.2f".format(evalSum)}) | " +
                "FusedCoatSpatial(100x112x112)=${"%.1f".format(fusedLabMs)}ms (${"%.2f".format(fusedLabMs / 100.0)}ms/crop)"
        )
        assertTrue("Chord-pruned merge suggestions should complete quickly (< 2500 ms), took ${mergeMs}ms", mergeMs < 2500.0)
        assertTrue("Zero-alloc candidate evaluation should complete quickly (< 2500 ms), took ${evalMs}ms", evalMs < 2500.0)
    }
}
