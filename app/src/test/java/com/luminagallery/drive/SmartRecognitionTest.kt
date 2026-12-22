package com.luminagallery.drive

import androidx.work.ListenableWorker
import com.luminagallery.drive.data.local.dao.ClusterFaceRow
import com.luminagallery.drive.data.local.dao.IndexedItemStampRow
import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.repository.AppUpdateManager
import com.luminagallery.drive.data.repository.DriveThumbnailFetcher
import com.luminagallery.drive.data.repository.sync.SmartLibraryScanWorker
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.ScanRunOutcome
import okio.Buffer

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.repository.ai.AiCreativeMath
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.BlazeFaceFullRangeDecoder
import com.luminagallery.drive.data.repository.ai.ChildPhotoBurst
import com.luminagallery.drive.data.repository.ai.DepthSubjectEngine
import com.luminagallery.drive.data.repository.ai.DepthSubjectScorer
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.ImageNetObjectEngine
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetVisualEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectHighlightMaskEngine
import com.luminagallery.drive.data.repository.ai.SubjectMaskMath
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.data.repository.ai.ClipBpeTokenizer
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SubjectSaliencyScorer
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.cos
import kotlin.math.sin

class SmartRecognitionTest {

    @Test
    fun scrfdFaceDecoder_decodesAnchorsKeypointsAndAppliesNmsCleanly() {
        val stride = 32
        val cols = ScrfdFaceDecoder.INPUT_SIZE / stride // 20
        val anchors = cols * cols * 2
        val scores = FloatArray(anchors)
        val bboxes = FloatArray(anchors * 4)
        val kps = FloatArray(anchors * 10)
        // Put a strong face centered near cell (10, 10) -> (320, 320)
        val idx = (10 * cols + 10) * 2
        scores[idx] = 0.88f
        bboxes[idx * 4 + 0] = 2.0f // l = 64px
        bboxes[idx * 4 + 1] = 2.5f // t = 80px
        bboxes[idx * 4 + 2] = 2.0f // r = 64px
        bboxes[idx * 4 + 3] = 2.5f // b = 80px
        // 5 upright landmarks relative to (320, 320)
        val kpOffsets = floatArrayOf(-0.8f, -0.7f, 0.8f, -0.7f, 0.0f, 0.0f, -0.6f, 0.9f, 0.6f, 0.9f)
        for (i in kpOffsets.indices) kps[idx * 10 + i] = kpOffsets[i]
        // Duplicate overlapping weaker anchor on same cell should be suppressed by NMS
        val dup = idx + 1
        scores[dup] = 0.72f
        for (i in 0 until 4) bboxes[dup * 4 + i] = bboxes[idx * 4 + i]
        for (i in kpOffsets.indices) kps[dup * 10 + i] = kpOffsets[i]

        val out = ScrfdFaceDecoder.decode(
            strideOutputs = listOf(ScrfdFaceDecoder.StrideOutputs(stride, scores, bboxes, kps)),
            dstLeft = 0, dstTop = 0, dstWidth = 640, dstHeight = 640,
            sourceWidth = 1280, sourceHeight = 1280, minScore = 0.62f
        )
        assertEquals("NMS should collapse duplicate anchor to 1 face", 1, out.size)
        val face = out.single()
        assertEquals(0.88f, face.scrfdConfidence ?: 0f, 1e-4f)
        assertTrue("Face box should scale cleanly into 1280x1280", face.left in 500f..520f && face.right in 760f..780f)
        assertTrue("Upright landmarks should yield small roll", kotlin.math.abs(face.eulerZ) < 5f)
    }

    @Test
    fun imageNetPenultimateNormalization_removesPositiveBiasAndPreservesUnitNorm() {
        val rawA = FloatArray(1280) { i -> 1.0f + (if (i % 4 == 0) 2.5f else 0.1f) }
        val rawB = FloatArray(1280) { i -> 1.0f + (if (i % 4 == 2) 2.5f else 0.1f) }
        val normA = ImageNetObjectEngine.normalizePenultimateEmbedding(rawA)
        val normB = ImageNetObjectEngine.normalizePenultimateEmbedding(rawB)
        var dotAA = 0f
        var dotAB = 0f
        for (i in normA.indices) {
            dotAA += normA[i] * normA[i]
            dotAB += normA[i] * normB[i]
        }
        assertEquals("Normalized vector must be unit length", 1.0f, dotAA, 1e-4f)
        assertTrue("Disjoint positive-cone activations should become orthogonal/negative after centering ($dotAB)", dotAB < 0.05f)
    }

    @Test
    fun printedVehicleRowRequiresSeveralFacesBelowTheWindows() {
        val body = PersonMemoryEngine.FaceBox(0f, 0f, 1f, 1f)
        val row = listOf(0.1f, 0.25f, 0.4f).map { x -> PersonMemoryEngine.FaceBox(x, 0.53f, x + 0.1f, 0.65f) }
        assertTrue(SemanticSegmentationEngine.isFaceInVehicleAdRow(row.first(), row, body))
        assertFalse(SemanticSegmentationEngine.isFaceInVehicleAdRow(row.first(), row.take(2), body))
        val windows = row.map { it.copy(top = 0.15f, bottom = 0.27f) }
        assertFalse(SemanticSegmentationEngine.isFaceInVehicleAdRow(windows.first(), windows, body))
        val secondRowFace = PersonMemoryEngine.FaceBox(0.22f, 0.72f, 0.31f, 0.82f)
        assertTrue(SemanticSegmentationEngine.isFaceInVehicleAdRow(secondRowFace, row + secondRowFace, body))
        assertFalse(SmartObjectVocabulary.hasLocalizedToyEvidence(listOf("Toy" to .70f, "Selfie" to .92f)))
        assertTrue(SmartObjectVocabulary.hasLocalizedToyEvidence(listOf("Toy" to .92f, "Hat" to .70f)))
        assertTrue(SmartObjectVocabulary.hasLocalizedToyEvidence(listOf("Toy" to .55f, "Desk" to .75f)))

        val mascotFace = PersonMemoryEngine.FaceBox(0.45f, 0.22f, 0.53f, 0.34f)
        val teddy = listOf(SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.35f, 0.08f, 0.65f, 0.85f), 0.71f))
        val twoPeople = listOf(
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.05f, 0.15f, 0.30f, 0.90f), 0.78f),
            SemanticSegmentationEngine.ScenePerson(PersonMemoryEngine.FaceBox(0.70f, 0.15f, 0.95f, 0.90f), 0.72f)
        )
        assertTrue(
            "Single plush teddy face without person must still be vetoed",
            SemanticSegmentationEngine.isCandidateInsideAnimalWithoutPerson(
                faceBox = mascotFace, animals = emptyList(), persons = emptyList(), teddyBears = teddy, meshConfirmed = true, faceCount = 1
            )
        )
        assertFalse(
            "Mesh-confirmed costumed human in a multi-person group must not be vetoed as a teddy bear",
            SemanticSegmentationEngine.isCandidateInsideAnimalWithoutPerson(
                faceBox = mascotFace, animals = emptyList(), persons = twoPeople, teddyBears = teddy, meshConfirmed = true, faceCount = 5
            )
        )

        // Side-profile neural geometry rescue (e.g. 90-degree profile driver detected by SCRFD with ±65° estimated yaw)
        assertTrue(
            "SCRFD side-profile face with ±65° estimated yaw and valid vertical eye->nose->mouth order must pass Gate 1",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 100f, bboxTop = 100f, bboxRight = 250f, bboxBottom = 380f,
                imageWidthPx = 1024f, eulerY = 65f, eulerX = 0f,
                eyeA = FaceClusteringEngine.Point2D(195f, 190f),
                eyeB = FaceClusteringEngine.Point2D(205f, 192f),
                nose = FaceClusteringEngine.Point2D(235f, 245f),
                mouth = FaceClusteringEngine.Point2D(215f, 305f),
                hasClassification = true,
                imageHeightPx = 683f,
                allowNeuralProfileGeometry = true
            )
        )
        assertTrue(
            "Wrist/bracelet crop without facial features must be vetoed as body-part only",
            SmartObjectVocabulary.isBodyPartOnlyWithoutFaceAnatomy(listOf("Wrist" to 0.82f, "Bracelet" to 0.75f, "Skin" to 0.90f))
        )
        assertFalse(
            "Real face with hand near chin still has facial features and must not be vetoed",
            SmartObjectVocabulary.isBodyPartOnlyWithoutFaceAnatomy(listOf("Hand" to 0.70f, "Face" to 0.85f, "Smile" to 0.78f))
        )
    }

    private fun burstPhoto(id: String, time: Long) = MediaItem(
        id = id, parentId = "camera", name = "$id.jpg", mimeType = "image/jpeg",
        mediaType = MediaType.PHOTO, sizeBytes = 1000, createdTimeEpochMs = time,
        monthYearLabel = "", fullDateLabel = "", thumbnailLink = null,
        width = 1200, height = 900, rotation = 0, durationMillis = null,
        exif = ExifMetadata(null, null, null, null, null, null, null, null), isLocal = true
    )

    @Test
    fun nearbyChildCropRequiresDifferentCaptureTimesAndCompatiblePhotosInTheSameAlbum() {
        val burst = ChildPhotoBurst()
        val first = burstPhoto("first", 70_000)
        val target = burstPhoto("next", 78_000)
        val box = PersonMemoryEngine.FaceBox(0.82f, 0.72f, 0.96f, 0.88f)
        val secondBox = PersonMemoryEngine.FaceBox(0.20f, 0.30f, 0.32f, 0.45f)
        burst.record(first, box)
        assertNull(burst.nearbyBox(first))
        assertNull(burst.nearbyBox(target.copy(createdTimeEpochMs = first.createdTimeEpochMs)))
        assertEquals(box, burst.nearbyBox(target))
        assertEquals(box, burst.nearbyBox(target.copy(createdTimeEpochMs = 40_000)))
        assertNull(burst.nearbyBox(target.copy(createdTimeEpochMs = 39_999)))
        assertNull(burst.nearbyBox(target.copy(parentId = "other")))
        assertNull(burst.nearbyBox(target.copy(isLocal = false)))
        assertNull(burst.nearbyBox(target.copy(rotation = 90)))
        assertNull(burst.nearbyBox(target.copy(mediaType = MediaType.VIDEO)))
        assertNull(burst.nearbyBox(target.copy(dateRecoveredFromFilename = true)))
        burst.record(burstPhoto("rotated", 77_000).copy(rotation = 90), secondBox)
        assertEquals(box, burst.nearbyBox(target))
        burst.record(burstPhoto("closer", 80_000), secondBox)
        assertEquals(secondBox, burst.nearbyBox(target))
        val tile = requireNotNull(ChildPhotoBurst.searchTile(box, 1200, 900))
        assertTrue(tile.left >= 0 && tile.top >= 0 && tile.right <= 1200 && tile.bottom <= 900)
        assertTrue(tile.left <= box.left * 1200 && tile.right >= box.right * 1200)
        assertTrue(tile.top <= box.top * 900 && tile.bottom >= box.bottom * 900)
        assertNull(ChildPhotoBurst.searchTile(box, 120, 90))
    }

    @Test
    fun burstUpgradeRechecksOnlyNearbyUnderDetectedPhotosAndResumesFromCheckpoint() {
        val seed = burstPhoto("seed", 100_000)
        val burst = ChildPhotoBurst()
        burst.record(seed, PersonMemoryEngine.FaceBox(0.1f, 0.2f, 0.2f, 0.3f))
        val items = listOf(seed, burstPhoto("adultOnly", 102_000), burstPhoto("noFace", 105_000),
            burstPhoto("group", 110_000), burstPhoto("distant", 150_000), burstPhoto("done", 112_000))
        val entries = items.map {
            PhotoSmartIndexEntity(it.id, it.createdTimeEpochMs, when (it.id) {
                "group" -> 2
                "noFace" -> 0
                else -> 1
            }, "Photo", "", false, if (it.id == "done") 501L else 100L)
        }
        val plan = SmartRecognitionManager.planFaceDetectionUpgrade(items, entries, 0, 500, 0, 0, burst)
        assertEquals(listOf("adultOnly", "noFace"), plan.photosToRecheck.map { it.first.id })
        assertEquals(4, plan.upToDateCount)
        val resumed = entries.map { if (it.itemId == "adultOnly") it.copy(indexedAtEpochMs = 501L) else it }
        val remaining = SmartRecognitionManager.planFaceDetectionUpgrade(items, resumed, 0, 500, 0, 0, burst)
        assertEquals(listOf("noFace"), remaining.photosToRecheck.map { it.first.id })
    }

    @Test
    fun referencePhotosPreferSeveralMomentsAndSkipDuplicatePhotosAndInvalidEmbeddings() {
        fun face(id: String, quality: Float, time: Long, photo: String = id, bytes: Int = 768) =
            ClusterFaceRow(id, photo, "person", quality, time, "STANDARD", bytes)
        val burst = (1..8).map { face("burst$it", 1f - it * 0.01f, 60_000L + it * 500L) }
        val others = listOf(
            face("otherDay", 0.8f, 86_400_000), face("anotherCrop", 0.7f, 86_400_000, "otherDay"),
            face("later", 0.7f, 172_800_000), face("manual", 1f, 300_000_000, bytes = 0),
            face("bad", 1f, 300_000_000, bytes = 4)
        )
        val selected = SmartRecognitionManager.selectReferenceFaces(burst + others, 768)
        assertEquals(listOf("burst1", "otherDay", "later", "burst2", "burst3"), selected)
        assertEquals(selected, SmartRecognitionManager.selectReferenceFaces((burst + others).reversed(), 768))
        assertEquals(listOf("undated"), SmartRecognitionManager.selectReferenceFaces(listOf(face("undated", 0.8f, 0)), 768))
    }

    @Test
    fun oneLookalikeReferenceCannotJoinTwoEstablishedGroups() {
        val a = floatArrayOf(1f, 0f)
        val b = floatArrayOf(0f, 1f)
        fun group(id: String, refs: List<FloatArray>) = FaceClusteringEngine.ClusterCandidate(
            id, a, sampleCount = 3, exemplarEmbeddings = refs
        )
        val mixed = group("A", listOf(a, b))
        val other = group("B", listOf(a, a))
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(mixed, other)).isEmpty())
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(listOf(other, mixed)).isEmpty())
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(mixed, group("B", listOf(b, a)))).size)
    }

    @Test
    fun babyMergePromptsRequireFacialEvidenceAndPlausibleDatesEvenWithSharedParents() {
        val day = 86_400_000L
        val first = FaceClusteringEngine.ClusterCandidate(
            "babyA", floatArrayOf(1f, 0f), 3, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            companionAdultCounts = mapOf("parent" to 3), minPhotoEpochMs = day, maxPhotoEpochMs = day * 3
        )
        val other = first.copy(personId = "babyB", centroid = floatArrayOf(0.55f, 0.835f))
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(first, other)).isEmpty())
        val similar = other.copy(centroid = floatArrayOf(0.8f, 0.6f))
        assertEquals(1, FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(first, similar)).size)
        val yearsLater = similar.copy(minPhotoEpochMs = day * 1300, maxPhotoEpochMs = day * 1302)
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(first, yearsLater)).isEmpty())
    }

    @Test
    fun deepRescanKeepsRejectedBoxesAndUserAssignmentsAndCanStillFindOtherFaces() {
        val owner = PersonClusterEntity("child", centroidBlob = byteArrayOf(), updatedAtEpochMs = 1, memoryId = "mem")
        val pet = owner.copy(personId = "cat", memoryId = null, entityKind = PersonClusterEntity.KIND_PET_CAT)
        val confirmed = DetectedFaceEntity("p_f1", "p", "child", byteArrayOf(1), 0.1f, 0.1f, 0.24f, 0.27f,
            0.8f, "child.jpg", detectedAtEpochMs = 1)
        val anchor = SavedPersonAnchorEntity("a", "mem", "p", 0.10f, 0.1f, 0.24f, 0.27f, "reassigned",
            isUserAssigned = true, updatedAtEpochMs = 1)
        val rejected = confirmed.copy(faceId = "p_f0", personId = null, bboxLeft = 0.6f, bboxRight = 0.76f, isExcludedByUser = true)
        val tap = confirmed.copy(faceId = "p_tap_cat", personId = "cat", bboxTop = 0.70f, bboxBottom = 0.95f)
        val photoTag = confirmed.copy(faceId = "p_manual_old", embeddingBlob = byteArrayOf(), bboxLeft = 0.05f,
            bboxTop = 0.05f, bboxRight = 0.95f, bboxBottom = 0.95f, personId = "other")
        val auto = confirmed.copy(faceId = "p_f2", personId = "guest", bboxLeft = 0.4f, bboxRight = 0.53f)
        val plan = SmartRecognitionManager.planDeepRescan(listOf(confirmed, rejected, tap, photoTag, auto), listOf(anchor), listOf(owner, pet))
        assertEquals(listOf(auto), plan.replaceable)
        assertEquals(setOf("child", "cat", "other"), plan.personIds)
        assertEquals(3, plan.activeCount)
        assertEquals(2, plan.activeHumanCount)
        assertEquals(1, plan.activeHumanBoxes.size)
        assertTrue(plan.humanBoxes.any { PersonMemoryEngine.isSameFaceLocation(PersonMemoryEngine.FaceBox(.61f, .10f, .77f, .28f), it) })
        assertTrue(plan.humanBoxes.none { PersonMemoryEngine.isSameFaceLocation(PersonMemoryEngine.FaceBox(.40f, .10f, .53f, .27f), it) })
        assertTrue(plan.petBoxes.any { PersonMemoryEngine.isSameFaceLocation(PersonMemoryEngine.FaceBox(.1f, .70f, .24f, .95f), it) })

        val automaticRefresh = SmartRecognitionManager.planDeepRescan(
            listOf(confirmed, rejected, tap, photoTag, auto), listOf(anchor), listOf(owner, pet),
            preserveExisting = true
        )
        assertTrue(automaticRefresh.replaceable.isEmpty())
        assertEquals(plan.personIds + "guest", automaticRefresh.personIds)
        assertEquals(4, automaticRefresh.activeCount)
        assertEquals(3, automaticRefresh.activeHumanCount)
        assertEquals(2, automaticRefresh.activeHumanBoxes.size)
        assertEquals(plan.petBoxes, automaticRefresh.petBoxes)
        assertTrue(automaticRefresh.humanBoxes.containsAll(plan.humanBoxes))
    }

    @Test
    fun stagedRescanPortraitsNeverOverwriteTheOriginalForLongDriveIds() {
        val prefix = "A".repeat(90)
        val original = FaceEmbeddingEngine.avatarFileName("${prefix}_f0_v2")
        val staged = FaceEmbeddingEngine.avatarFileName("${prefix}_f0_r123_v2")
        assertTrue(staged != original && staged.endsWith("_v2.jpg"))
        assertEquals("local_42_f0_v2.jpg", FaceEmbeddingEngine.avatarFileName("local_42_f0_v2"))
    }

    @Test
    fun fullScanRetriesIncompleteWorkAndKeepsUserPauseTerminal() {
        assertEquals(ListenableWorker.Result.retry(), SmartLibraryScanWorker.resultForFullScan(ScanRunOutcome.PARTIAL_BATCH, 0))
        assertEquals(ListenableWorker.Result.failure(), SmartLibraryScanWorker.resultForFullScan(ScanRunOutcome.PARTIAL_BATCH, 4))
        for (outcome in listOf(ScanRunOutcome.WAITING_FOR_WIFI, ScanRunOutcome.MODEL_DOWNLOADING, ScanRunOutcome.ALREADY_BUSY)) {
            assertEquals(ListenableWorker.Result.retry(), SmartLibraryScanWorker.resultForFullScan(outcome, 10))
        }
        for (outcome in listOf(ScanRunOutcome.PAUSED_BY_USER, ScanRunOutcome.COMPLETED_ALL)) {
            assertEquals(ListenableWorker.Result.success(), SmartLibraryScanWorker.resultForFullScan(outcome, 0))
        }
        // When the user durably paused library scanning, NO outcome may ever reschedule a retry!
        for (outcome in ScanRunOutcome.entries) {
            assertEquals(
                "Expected Result.success() while paused for $outcome",
                ListenableWorker.Result.success(),
                SmartLibraryScanWorker.resultForFullScan(outcome, attempt = 0, isPausedByUser = true)
            )
        }
    }

    @Test
    fun durableUserPauseBlocksAutomaticScansUntilExplicitResume() {
        // Automatic/background triggers (userInitiatedResume = false) MUST be blocked while paused
        assertTrue(SmartRecognitionManager.shouldBlockLibraryScan(isPausedByUser = true, userInitiatedResume = false))
        // Explicit user Resume / Scan now MUST bypass the pause block and unpause
        assertFalse(SmartRecognitionManager.shouldBlockLibraryScan(isPausedByUser = true, userInitiatedResume = true))
        // When not paused, both automatic and explicit scans are allowed
        assertFalse(SmartRecognitionManager.shouldBlockLibraryScan(isPausedByUser = false, userInitiatedResume = false))
        assertFalse(SmartRecognitionManager.shouldBlockLibraryScan(isPausedByUser = false, userInitiatedResume = true))

        assertEquals("Library scan paused", SmartRecognitionManager.buildPausedStatusText(0))
        assertEquals("Library scan paused · 42 remaining", SmartRecognitionManager.buildPausedStatusText(42))
    }

    @Test
    fun cappedScansKeepMovingPastUnreadableItemsAndCanRetryThem() {
        val queue = listOf("bad1", "bad2", "photo", "video")
        val deferred = setOf("bad1", "bad2")
        assertEquals(listOf("photo", "video"), SmartRecognitionManager.nextScanBatch(queue, 2, deferred) { it })
        assertEquals(listOf("photo", "video", "bad1"), SmartRecognitionManager.nextScanBatch(queue, 3, deferred) { it })
        assertEquals(queue, SmartRecognitionManager.nextScanBatch(queue, Int.MAX_VALUE, deferred) { it })
    }

    @Test
    fun cleanupRequiresAnAvailableInventoryForEachSource() {
        val stamps = listOf(
            IndexedItemStampRow("family", 1, false), IndexedItemStampRow("driveWithoutThumbnail", 1, true),
            IndexedItemStampRow("deleted", 1, true)
        )
        val knownDrive = setOf("driveWithoutThumbnail")
        assertEquals(listOf("deleted"), SmartRecognitionManager.missingIndexedItems(stamps, null, knownDrive))
        assertEquals(emptyList<String>(), SmartRecognitionManager.missingIndexedItems(stamps, emptySet(), null))
        assertEquals(listOf("family"), SmartRecognitionManager.missingIndexedItems(stamps, setOf("otherLocal"), emptySet()))
    }

    @Test
    fun repeatedChildrenAndPetsInAVideoKeepOneEntryEach() {
        fun face(id: String, person: String) = DetectedFaceEntity(
            id, "video", person, byteArrayOf(), 0f, 0f, 0.4f, 0.4f, 0.8f, id, detectedAtEpochMs = 1
        )
        val seen = mutableSetOf("child A")
        val discarded = mutableListOf<String?>()
        val middle = listOf(face("a2", "child A"), face("b1", "child B"), face("cat1", "cat"))
        val end = listOf(face("b2", "child B"), face("cat2", "cat"))
        assertEquals(listOf("b1", "cat1"), SmartRecognitionManager.newVideoDetections(middle, seen, discarded::add).map { it.faceId })
        assertTrue(SmartRecognitionManager.newVideoDetections(end, seen, discarded::add).isEmpty())
        assertEquals(listOf("a2", "b2", "cat2"), discarded)
    }

    @Test
    fun driveScansReadOnlyKnownSmallImageOriginalsAndBoundChunkedBodies() {
        val photo = MediaItem("p", null, "p.jpg", "image/jpeg", MediaType.PHOTO, DriveConstants.MAX_DIRECT_MEDIA_THUMB_BYTES,
            1, "", "", null, null, null, null, null, ExifMetadata(null, null, null, null, null, null, null, ""))
        assertTrue(SmartRecognitionManager.canScanDriveOriginal(photo))
        assertFalse(SmartRecognitionManager.canScanDriveOriginal(photo.copy(sizeBytes = 0)))
        assertFalse(SmartRecognitionManager.canScanDriveOriginal(photo.copy(sizeBytes = photo.sizeBytes + 1)))
        assertFalse(SmartRecognitionManager.canScanDriveOriginal(photo.copy(mediaType = MediaType.VIDEO)))
        assertFalse(SmartRecognitionManager.canScanDriveOriginal(photo.copy(mimeType = "application/pdf")))
        assertEquals(32, DriveThumbnailFetcher.readBoundedBytes(Buffer().write(ByteArray(32)), 32)?.size)
        assertNull(DriveThumbnailFetcher.readBoundedBytes(Buffer().write(ByteArray(32769)), 32768))
    }

    @Test
    fun graphicEyesAndStrongDetectorScoresCannotOutvoteObjectCrops() {
        fun veto(ml: List<Pair<String, Float>>, imagenet: List<Pair<String, Float>> = emptyList()) =
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = ml, cropImageNetLabels = imagenet,
                wholePhotoMlKitLabels = listOf("People" to 0.90f),
                isConfirmedHumanGroupScene = true, neuralFaceConfidence = 0.96f
            )
        assertTrue(veto(listOf("Flag" to 0.89f, "Eye" to 0.75f)))
        assertTrue(veto(listOf("Food" to 0.57f, "Smile" to 0.79f), listOf("chocolate sauce" to 0.38f)))
        assertFalse(veto(listOf("Baby" to 0.85f, "Cake" to 0.78f)))
        assertFalse(veto(listOf("Beard" to 0.88f, "Person" to 0.89f)))
        assertFalse(veto(listOf("Skin" to 0.82f)))
    }

    @Test
    fun closeInfantMatchesRequireVisualSeparationEvenAboveTheAdultBypass() {
        val band = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER
        fun baby(id: String, cosine: Float) = FaceClusteringEngine.ClusterCandidate(
            personId = id,
            centroid = floatArrayOf(cosine, kotlin.math.sqrt(1f - cosine * cosine)),
            sampleCount = 3, ageBand = band
        )
        val probe = floatArrayOf(1f, 0f)
        val first = baby("first", 0.94f)
        val sibling = baby("sibling", 0.92f)
        for (pair in listOf(listOf(first, sibling), listOf(sibling, first))) {
            assertNull(FaceClusteringEngine.findBestMatchingCluster(probe, pair, faceAgeBand = band))
        }
        val clear = FaceClusteringEngine.findBestMatchingCluster(probe, listOf(first, baby("other", 0.60f)), faceAgeBand = band)
        assertEquals("first", clear?.personId)
    }

    @Test
    fun smallBabyBesideParentCanStartAPersonGroup() {
        val adult = FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.3f, 0.2f, 0.55f, 0.5f), 22f)
        val small = FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.54f, 0.45f, 0.60f, 0.53f), 21f)
        val baby = small.copy(ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, FaceClusteringEngine.classifyFaceSalience(listOf(adult, baby))[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, FaceClusteringEngine.classifyFaceSalience(listOf(adult, small))[1])
    }

    @Test
    fun weaklySimilarUnnamedSingletonsDoNotGenerateMergePrompts() {
        val first = FaceClusteringEngine.ClusterCandidate("one", floatArrayOf(1f, 0f), sampleCount = 1)
        val other = FaceClusteringEngine.ClusterCandidate("two", floatArrayOf(0.55f, 0.835f), sampleCount = 1)
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(first, other)).isEmpty())
        assertEquals(1, FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(first, other.copy(isNamed = true))).size)
    }

    @Test
    fun consolidationCannotMergeTwoChildrenFromOnePhotoThroughAThirdGroup() {
        val target = FaceClusteringEngine.ClusterCandidate(
            "known", floatArrayOf(1f, 0f), sampleCount = 3, isNamed = true,
            photoIds = setOf("portrait"), ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
        )
        val child = target.copy(personId = "child1", isNamed = false, photoIds = setOf("together"))
        val other = child.copy(personId = "child2")
        assertEquals(1, FaceClusteringEngine.findAutoConsolidationPairs(listOf(target, child, other)).size)
    }

    @Test
    fun eyeRollComputation_neverInvertsWhenMlKitLeftRightEyesArePassedInEitherOrder() {
        // ML Kit LEFT_EYE is subject's left eye (larger X in image), RIGHT_EYE is smaller X
        val mlKitLeftEye = FaceClusteringEngine.Point2D(320f, 200f)
        val mlKitRightEye = FaceClusteringEngine.Point2D(220f, 200f)
        assertEquals(0f, FaceClusteringEngine.computeUprightEyeRollDegrees(mlKitLeftEye, mlKitRightEye), 0.1f)
        assertEquals(0f, FaceClusteringEngine.computeUprightEyeRollDegrees(mlKitRightEye, mlKitLeftEye), 0.1f)

        // Tilted 15 degrees clockwise
        val rad = Math.toRadians(15.0)
        val dx = (100.0 * cos(rad)).toFloat()
        val dy = (100.0 * sin(rad)).toFloat()
        val tiltedRight = FaceClusteringEngine.Point2D(220f + dx, 200f + dy)
        assertEquals(15f, FaceClusteringEngine.computeUprightEyeRollDegrees(mlKitRightEye, tiltedRight), 0.2f)
        assertEquals(15f, FaceClusteringEngine.computeUprightEyeRollDegrees(tiltedRight, mlKitRightEye), 0.2f)
    }

    @Test
    fun fivePointSimilarityAlignment_mapsRotatedScaledFaceOntoCanonical112Template() {
        val canonical = listOf(
            FaceClusteringEngine.CANONICAL_112_LEFT_EYE,
            FaceClusteringEngine.CANONICAL_112_RIGHT_EYE,
            FaceClusteringEngine.CANONICAL_112_NOSE,
            FaceClusteringEngine.CANONICAL_112_MOUTH_LEFT,
            FaceClusteringEngine.CANONICAL_112_MOUTH_RIGHT
        )
        // Synthesize a 2.5x larger face rotated 18 degrees and shifted in a 768x768 photo
        val scale = 2.5
        val rad = Math.toRadians(18.0)
        val cosA = cos(rad)
        val sinA = sin(rad)
        val src = canonical.map { p ->
            FaceClusteringEngine.Point2D(
                x = (scale * (p.x * cosA - p.y * sinA) + 210.0).toFloat(),
                y = (scale * (p.x * sinA + p.y * cosA) + 140.0).toFloat()
            )
        }

        val transform = FaceClusteringEngine.solveSimilarityTransform(src, canonical, outputSize = 112)
        assertNotNull(transform)
        for (i in canonical.indices) {
            val mapped = transform!!.map(src[i])
            assertEquals("X mismatch at landmark $i", canonical[i].x, mapped.x, 0.25f)
            assertEquals("Y mismatch at landmark $i", canonical[i].y, mapped.y, 0.25f)
        }
    }

    @Test
    fun humanFaceGeometryGate_acceptsRealHumansAndRejectsBrokenAnimalOrTinyFaces() {
        val valid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 200f,
            bboxTop = 100f,
            bboxRight = 380f,
            bboxBottom = 290f,
            imageWidthPx = 768f,
            eulerY = 8f,
            eulerX = -4f,
            eyeA = FaceClusteringEngine.Point2D(325f, 175f), // ML Kit LEFT_EYE (larger X)
            eyeB = FaceClusteringEngine.Point2D(255f, 175f), // ML Kit RIGHT_EYE (smaller X)
            nose = FaceClusteringEngine.Point2D(290f, 215f),
            mouth = FaceClusteringEngine.Point2D(290f, 255f),
            hasClassification = true
        )
        assertTrue(valid)

        // Reject missing mouth/classification (typical animal false positive)
        assertFalse(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 200f,
                bboxTop = 100f,
                bboxRight = 380f,
                bboxBottom = 290f,
                imageWidthPx = 768f,
                eulerY = 5f,
                eulerX = 0f,
                eyeA = FaceClusteringEngine.Point2D(325f, 175f),
                eyeB = FaceClusteringEngine.Point2D(255f, 175f),
                nose = FaceClusteringEngine.Point2D(290f, 215f),
                mouth = null,
                hasClassification = true
            )
        )
        // Reject impossible anatomy (mouth above nose)
        assertFalse(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 200f,
                bboxTop = 100f,
                bboxRight = 380f,
                bboxBottom = 290f,
                imageWidthPx = 768f,
                eulerY = 5f,
                eulerX = 0f,
                eyeA = FaceClusteringEngine.Point2D(325f, 175f),
                eyeB = FaceClusteringEngine.Point2D(255f, 175f),
                nose = FaceClusteringEngine.Point2D(290f, 250f),
                mouth = FaceClusteringEngine.Point2D(290f, 210f),
                hasClassification = true
            )
        )
        // Reject extreme side profile (>38 deg yaw)
        assertFalse(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 200f,
                bboxTop = 100f,
                bboxRight = 380f,
                bboxBottom = 290f,
                imageWidthPx = 768f,
                eulerY = 46f,
                eulerX = 0f,
                eyeA = FaceClusteringEngine.Point2D(325f, 175f),
                eyeB = FaceClusteringEngine.Point2D(255f, 175f),
                nose = FaceClusteringEngine.Point2D(290f, 215f),
                mouth = FaceClusteringEngine.Point2D(290f, 255f),
                hasClassification = true
            )
        )
    }

    @Test
    fun nonHumanFaceCropVeto_blocksParrotsDogsToysAndPareidoliaButAllowsRealHumans() {
        // Parrot detected falsely as a face -> MUST be vetoed from People
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Bird" to 0.88f, "Beak" to 0.72f, "Eye" to 0.51f),
                cropImageNetLabels = listOf("macaw" to 0.76f, "lorikeet" to 0.12f)
            )
        )
        // African grey parrot even if ML Kit only returned weak labels
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Feather" to 0.61f),
                cropImageNetLabels = listOf("African grey" to 0.44f)
            )
        )
        // Dog pet face -> vetoed
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Dog" to 0.91f, "Pet" to 0.84f),
                cropImageNetLabels = listOf("golden retriever" to 0.68f)
            )
        )
        // Wall / tree bark pareidolia with zero human cues -> vetoed
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Wood" to 0.80f, "Pattern" to 0.72f),
                cropImageNetLabels = listOf("picket fence" to 0.52f)
            )
        )
        // Real human portrait -> allowed!
        assertFalse(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Face" to 0.92f, "Smile" to 0.84f, "Hair" to 0.78f, "Person" to 0.95f),
                cropImageNetLabels = listOf("sunglasses" to 0.34f, "jersey" to 0.18f)
            )
        )
    }

    @Test
    fun mergedObjectVocabulary_indexesParrotWithDutchAndEnglishSearchTokens() {
        val merged = SmartObjectVocabulary.mergeSceneAndObjectLabels(
            mlKitLabels = listOf("Bird" to 0.91f, "Fun" to 0.88f, "Feather" to 0.79f),
            imageNetLabels = listOf("macaw" to 0.81f, "lorikeet" to 0.10f)
        )
        assertTrue("Expected Parrot display label: ${merged.displayLabels}", "Parrot" in merged.displayLabels)
        assertTrue("Expected Bird display label: ${merged.displayLabels}", "Bird" in merged.displayLabels)
        assertFalse("Noisy generic label 'Fun' must be dropped", "Fun" in merged.displayLabels)
        assertTrue(merged.searchTokens.contains("parrot"))
        assertTrue(merged.searchTokens.contains("papegaai"))
        assertTrue(merged.searchTokens.contains("macaw"))
        assertTrue(merged.searchTokens.contains("vogel"))
        assertEquals(SmartObjectVocabulary.ObjectCategory.PETS, SmartObjectVocabulary.categoryForLabel("Parrot"))
    }

    @Test
    fun embeddingEncoding_roundTripsWithoutLoss() {
        val original = FaceClusteringEngine.l2Normalize(floatArrayOf(0.3f, -0.7f, 0.25f, 0.9f, -0.1f, 0.44f))
        val blob = FaceClusteringEngine.encodeEmbedding(original)
        val decoded = FaceClusteringEngine.decodeEmbedding(blob)
        assertEquals(original.size, decoded.size)
        for (i in original.indices) {
            assertEquals(original[i], decoded[i], 1e-6f)
        }
        assertEquals(1.0f, FaceClusteringEngine.cosineSimilarity(original, decoded), 1e-5f)
    }

    @Test
    fun clusterMatchingAndConsolidation_respectSamePhotoAndDifferentNameGuards() {
        val aliceA = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0.10f, 0.05f, 0f))
        val aliceB = FaceClusteringEngine.l2Normalize(floatArrayOf(0.98f, 0.16f, 0.07f, 0.01f))
        val bob = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0.05f, 0.95f, 0.3f))

        val candidates = listOf(
            FaceClusteringEngine.ClusterCandidate("p_alice", aliceA, sampleCount = 3, isNamed = true, photoIds = setOf("img1", "img2")),
            FaceClusteringEngine.ClusterCandidate("p_alice_split", aliceB, sampleCount = 2, isNamed = false, photoIds = setOf("img3", "img4")),
            FaceClusteringEngine.ClusterCandidate("p_bob", bob, sampleCount = 2, isNamed = false, photoIds = setOf("img1"))
        )

        val matched = FaceClusteringEngine.findBestMatchingCluster(
            embedding = aliceB,
            candidates = listOf(candidates[0], candidates[2])
        )
        assertEquals("p_alice", matched?.personId)

        // Two faces in the exact same photo must NEVER attach to the same person cluster
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = aliceB,
                candidates = candidates,
                forbiddenPersonIds = setOf("p_alice", "p_alice_split")
            )
        )

        // Consolidation auto-merges split unnamed cluster into named cluster when no photos overlap
        val merges = FaceClusteringEngine.findAutoConsolidationPairs(candidates)
        assertEquals(1, merges.size)
        assertEquals("p_alice", merges.first().targetPersonId)
        assertEquals("p_alice_split", merges.first().sourcePersonId)

        // If two similar clusters share a photo (e.g. twins standing side by side), NEVER auto-merge!
        val twins = listOf(
            FaceClusteringEngine.ClusterCandidate("twin_1", aliceA, sampleCount = 3, photoIds = setOf("shared_photo")),
            FaceClusteringEngine.ClusterCandidate("twin_2", aliceB, sampleCount = 3, photoIds = setOf("shared_photo"))
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(twins).isEmpty())
    }

    @Test
    fun interactiveMergeSuggestions_detectsGrayZonePairsAndRespectsRejections() {
        val base = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        // Cosine similarity ~0.58 -> gray zone (sunglasses / different lighting)
        val sunglasses = FaceClusteringEngine.l2Normalize(floatArrayOf(0.58f, 0.81f, 0f, 0f))
        val other = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f))

        val clusters = listOf(
            FaceClusteringEngine.ClusterCandidate("p1", base, sampleCount = 5, isNamed = true, photoIds = setOf("a", "b")),
            FaceClusteringEngine.ClusterCandidate("p2", sunglasses, sampleCount = 2, isNamed = false, photoIds = setOf("c", "d")),
            FaceClusteringEngine.ClusterCandidate("p3", other, sampleCount = 4, isNamed = false, photoIds = setOf("e"))
        )

        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(clusters)
        assertEquals(1, suggestions.size)
        assertEquals("p1", suggestions.first().targetPersonId)
        assertEquals("p2", suggestions.first().sourcePersonId)

        // Once user marks "Not the same", it must NEVER be suggested or auto-merged again
        val rejected = setOf(FaceClusteringEngine.canonicalPairKey("p2", "p1"))
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(clusters, rejectedPairs = rejected).isEmpty())
    }

    @Test
    fun preservedProfileMatching_restoresNamesAndPinsAfterIndexRebuild() {
        val preserved = listOf(
            FaceClusteringEngine.PreservedPersonProfile(
                name = "Mom",
                isFavorite = true,
                photoIds = setOf("p1", "p2", "p3", "p4")
            ),
            FaceClusteringEngine.PreservedPersonProfile(
                name = "Alex",
                isFavorite = false,
                photoIds = setOf("p10", "p11", "p12")
            )
        )
        val dummyVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val rebuiltClusters = listOf(
            FaceClusteringEngine.ClusterCandidate("new_1", dummyVec, sampleCount = 3, isNamed = false, photoIds = setOf("p1", "p2", "p5")),
            FaceClusteringEngine.ClusterCandidate("new_2", dummyVec, sampleCount = 2, isNamed = false, photoIds = setOf("p10", "p11")),
            FaceClusteringEngine.ClusterCandidate("new_3", dummyVec, sampleCount = 2, isNamed = false, photoIds = setOf("p99", "p100"))
        )

        val restored = FaceClusteringEngine.matchPreservedProfiles(preserved, rebuiltClusters)
        assertEquals(2, restored.size)
        assertEquals("Mom", restored.first { it.personId == "new_1" }.profile.name)
        assertTrue(restored.first { it.personId == "new_1" }.profile.isFavorite)
        assertEquals("Alex", restored.first { it.personId == "new_2" }.profile.name)
    }

    @Test
    fun centeredAvatarCropRect_neverExceedsPhotoBoundsAndKeepsFaceCentered() {
        // 1. Standard portrait face near center: exact 1.62x square centered on face
        val centered = FaceEmbeddingEngine.computeCenteredAvatarCropRect(
            imageWidth = 1000,
            imageHeight = 1000,
            faceLeft = 400f,
            faceTop = 400f,
            faceRight = 600f,
            faceBottom = 600f
        )!!
        assertEquals(324f, centered.right - centered.left, 0.5f)
        assertEquals(324f, centered.bottom - centered.top, 0.5f)
        assertEquals(500f, (centered.left + centered.right) * 0.5f, 0.5f)
        assertTrue(centered.left >= 0f && centered.top >= 0f && centered.right <= 1000f && centered.bottom <= 1000f)

        // 2. Face near top edge: shrinks symmetrically so face stays centered with ZERO black bar
        val nearTop = FaceEmbeddingEngine.computeCenteredAvatarCropRect(
            imageWidth = 1000,
            imageHeight = 1000,
            faceLeft = 400f,
            faceTop = 40f,
            faceRight = 600f,
            faceBottom = 240f
        )!!
        assertEquals(0f, nearTop.top, 0.01f)
        assertEquals(500f, (nearTop.left + nearTop.right) * 0.5f, 0.5f)
        assertEquals(nearTop.right - nearTop.left, nearTop.bottom - nearTop.top, 0.5f)
        assertTrue(nearTop.left >= 0f && nearTop.right <= 1000f && nearTop.bottom <= 1000f)

        // 3. Face touching left edge: clamps strictly inside [0..W, 0..H] without clipping the face
        val leftEdge = FaceEmbeddingEngine.computeCenteredAvatarCropRect(
            imageWidth = 1000,
            imageHeight = 1000,
            faceLeft = 0f,
            faceTop = 400f,
            faceRight = 200f,
            faceBottom = 600f
        )!!
        assertEquals(0f, leftEdge.left, 0.01f)
        assertTrue(leftEdge.right >= 200f && leftEdge.right <= 1000f)
        assertTrue(leftEdge.top >= 0f && leftEdge.bottom <= 1000f)

        // 4. Close-up face taller than landscape height: clamped cleanly to image height
        val closeUp = FaceEmbeddingEngine.computeCenteredAvatarCropRect(
            imageWidth = 1200,
            imageHeight = 600,
            faceLeft = 350f,
            faceTop = 10f,
            faceRight = 850f,
            faceBottom = 590f
        )!!
        assertEquals(600f, closeUp.right - closeUp.left, 0.5f)
        assertEquals(600f, closeUp.bottom - closeUp.top, 0.5f)
        assertEquals(0f, closeUp.top, 0.01f)
        assertEquals(600f, closeUp.bottom, 0.01f)
    }

    @Test
    fun incrementalSmartScan_skips30kAlreadyIndexedPhotosAndScansOnlyNewOrModified() {
        val emptyExif = ExifMetadata(null, null, null, null, null, null, null, "")
        fun item(id: String, epochMs: Long) = MediaItem(
            id = id,
            parentId = "local_bucket_cam",
            name = "$id.jpg",
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = 1024L,
            createdTimeEpochMs = epochMs,
            monthYearLabel = "Nov 2026",
            fullDateLabel = "Nov 26, 2026",
            thumbnailLink = null,
            width = 1000,
            height = 1000,
            rotation = 0,
            durationMillis = null,
            exif = emptyExif,
            isLocal = true,
            localContentUri = "content://media/$id"
        )

        val old = PhotoSmartIndexEntity("family", 1L, 0, "Baby", "", false, 150L)
        val entries = listOf(
            old, old.copy(itemId = "upgraded", indexedAtEpochMs = 201L),
            old.copy(itemId = "changed", dateModifiedMs = 0L),
            old.copy(itemId = "landscape", labelsCsv = "Mountain"),
            old.copy(itemId = "unfinished", labelsCsv = "Mountain", indexedAtEpochMs = 10L),
            old.copy(itemId = "noLabels", labelsCsv = "")
        )
        val mixedLibrary = (entries.map { it.itemId } + "new").map { item(it, 1L) }
        val upgrade = SmartRecognitionManager.planFaceDetectionUpgrade(mixedLibrary, entries, previousCutoff = 100L, cutoff = 200L)
        assertEquals(listOf("family", "unfinished", "noLabels"), upgrade.photosToRecheck.map { it.first.id })
        // "new" and "changed" still need their first/current scan, even during an upgrade.
        assertEquals(2, upgrade.upToDateCount)
        val repaired = SmartRecognitionManager.planFaceDetectionUpgrade(
            mixedLibrary, entries + old.copy(itemId = "upgraded", indexedAtEpochMs = 210L, labelsCsv = ""),
            previousCutoff = 0, cutoff = 200, familyCutoff = 0
        )
        assertEquals(listOf("noLabels"), repaired.photosToRecheck.map { it.first.id })
        val resumed = SmartRecognitionManager.planFaceDetectionUpgrade(
            mixedLibrary, entries, previousCutoff = 0, cutoff = 200, familyCutoff = 125
        )
        assertEquals(listOf("noLabels"), resumed.photosToRecheck.map { it.first.id })

        val totalExisting = 30_000
        val stamps = HashMap<String, Long>(totalExisting * 2)
        val eligible = ArrayList<MediaItem>(totalExisting + 5)
        for (i in 0 until totalExisting) {
            val id = "local_$i"
            val ts = 1_700_000_000_000L + i
            stamps[id] = ts
            // Modify 1 existing item's timestamp to verify edited files are re-scanned
            eligible.add(item(id, if (i == 42) ts + 9999L else ts))
        }
        // Add 5 brand-new photos
        for (j in 0 until 5) {
            eligible.add(item("local_new_$j", 1_750_000_000_000L + j))
        }

        val toScan = SmartRecognitionManager.filterUnindexedItems(eligible, stamps)
        assertEquals(6, toScan.size)
        assertTrue(toScan.any { it.id == "local_42" })
        for (j in 0 until 5) {
            assertTrue(toScan.any { it.id == "local_new_$j" })
        }

        // Wi-Fi continuation guard
        assertFalse(SmartRecognitionManager.shouldStopScanForWifi(requireWifiThroughout = true, isUnmeteredWifi = true))
        assertTrue(SmartRecognitionManager.shouldStopScanForWifi(requireWifiThroughout = true, isUnmeteredWifi = false))
        assertFalse(SmartRecognitionManager.shouldStopScanForWifi(requireWifiThroughout = false, isUnmeteredWifi = false))
    }

    @Test
    fun bundledAiModelAssets_existWithValidTfliteHeadersAnd1000Labels() {
        fun findAsset(name: String): File {
            return listOf(File("src/main/assets/$name"), File("app/src/main/assets/$name"))
                .firstOrNull { it.exists() }
                ?: error("Missing bundled asset: $name")
        }

        val faceModel = findAsset("w600k_mbf.onnx")
        assertTrue("w600k_mbf.onnx should be > 10 MB", faceModel.length() > 10_000_000L)

        val petEmbedModel = findAsset("pet_embedder_mobilenet_v3_small.tflite")
        val petEmbedBytes = petEmbedModel.readBytes()
        assertTrue("pet_embedder_mobilenet_v3_small.tflite should be > 3 MB", petEmbedBytes.size > 3_000_000)
        assertEquals("TFL3", String(petEmbedBytes, 4, 4, Charsets.US_ASCII))

        val segModel = findAsset("yolo11s-seg-int8.tflite")
        val segBytes = segModel.readBytes()
        assertTrue("yolo11s-seg-int8.tflite should be > 9 MB", segBytes.size > 9_000_000)
        assertEquals("TFL3", String(segBytes, 4, 4, Charsets.US_ASCII))

        val scrfdModel = findAsset("face_detection_scrfd_2.5g.onnx")
        assertTrue("face_detection_scrfd_2.5g.onnx should be > 3 MB", scrfdModel.length() > 3_000_000L)

        val yuNetModel = findAsset("face_detection_yunet_2023mar.onnx")
        assertTrue("face_detection_yunet_2023mar.onnx should be > 200 KB", yuNetModel.length() > 200_000L)

        val meshModel = findAsset("face_landmark.tflite")
        val meshBytes = meshModel.readBytes()
        assertTrue("face_landmark.tflite should be > 1 MB", meshBytes.size > 1_000_000)
        assertEquals("TFL3", String(meshBytes, 4, 4, Charsets.US_ASCII))

        val blazeModel = findAsset("face_detection_full_range.tflite")
        val blazeBytes = blazeModel.readBytes()
        assertTrue("face_detection_full_range.tflite should be > 900 KB", blazeBytes.size > 900_000)
        assertEquals("TFL3", String(blazeBytes, 4, 4, Charsets.US_ASCII))

        val objModel = findAsset("efficientnet_lite2.tflite")
        val objBytes = objModel.readBytes()
        assertTrue("efficientnet_lite2.tflite should be > 4 MB", objBytes.size > 4_000_000)
        assertEquals("TFL3", String(objBytes, 4, 4, Charsets.US_ASCII))

        val labelsFile = findAsset("imagenet_1000_labels.txt")
        val labels = labelsFile.readLines().map { it.trim() }.filter { it.isNotEmpty() }
        assertEquals(1000, labels.size)
        assertTrue(labels.contains("macaw"))
        assertTrue(labels.contains("African grey"))
        assertTrue(labels.contains("sulphur-crested cockatoo"))
    }

    @Test
    fun personMemoryEngine_matchesGroupPhotoFacesByLocationAndRespectsExclusions() {
        val validMemIds = setOf("mem_mom", "mem_dad")
        val anchors = listOf(
            SavedPersonAnchorEntity(
                anchorId = "a_mom",
                memoryId = "mem_mom",
                itemId = "group_photo_1",
                bboxLeft = 0.10f,
                bboxTop = 0.20f,
                bboxRight = 0.28f,
                bboxBottom = 0.45f,
                originGroupId = "orig_mom",
                updatedAtEpochMs = 100L
            ),
            SavedPersonAnchorEntity(
                anchorId = "a_dad",
                memoryId = "mem_dad",
                itemId = "group_photo_1",
                bboxLeft = 0.65f,
                bboxTop = 0.18f,
                bboxRight = 0.84f,
                bboxBottom = 0.44f,
                originGroupId = "orig_dad",
                updatedAtEpochMs = 100L
            ),
            SavedPersonAnchorEntity(
                anchorId = "a_excl_stranger",
                memoryId = "mem_mom",
                itemId = "group_photo_1",
                bboxLeft = 0.40f,
                bboxTop = 0.22f,
                bboxRight = 0.56f,
                bboxBottom = 0.44f,
                originGroupId = "orig_mom",
                isUserAssigned = true,
                isExcluded = true,
                updatedAtEpochMs = 200L
            )
        )

        // New detector produces slightly looser box around Mom and slightly tighter box around Dad
        val momNewBox = PersonMemoryEngine.FaceBox(0.08f, 0.17f, 0.30f, 0.48f)
        val dadNewBox = PersonMemoryEngine.FaceBox(0.67f, 0.21f, 0.82f, 0.41f)
        val strangerBox = PersonMemoryEngine.FaceBox(0.41f, 0.23f, 0.55f, 0.43f)

        assertEquals(
            "mem_mom",
            PersonMemoryEngine.findBestPositiveMemoryId(momNewBox, anchors, validMemIds, singleFaceInPhoto = false)
        )
        assertEquals(
            "mem_dad",
            PersonMemoryEngine.findBestPositiveMemoryId(dadNewBox, anchors, validMemIds, singleFaceInPhoto = false)
        )
        assertEquals(
            setOf("mem_mom"),
            PersonMemoryEngine.findExcludedMemoryIds(strangerBox, anchors, singleFaceInPhoto = false)
        )
        assertNull(
            PersonMemoryEngine.findBestPositiveMemoryId(
                detected = strangerBox,
                anchorsForItem = anchors,
                validMemoryIds = validMemIds,
                excludedMemoryIds = setOf("mem_mom"),
                singleFaceInPhoto = false
            )
        )
    }

    @Test
    fun personMemoryEngine_reconciliationRestoresNamesCoversAndAutoRecombinesMergedGroups() {
        val memories = listOf(
            SavedPersonMemoryEntity(
                memoryId = "mem_alex",
                name = "Alex",
                isFavorite = true,
                isHidden = false,
                isUserMerged = true,
                coverItemId = "p2",
                coverBboxLeft = 0.20f,
                coverBboxTop = 0.20f,
                coverBboxRight = 0.50f,
                coverBboxBottom = 0.55f,
                updatedAtEpochMs = 1_000L
            ),
            SavedPersonMemoryEntity(
                memoryId = "mem_unnamed_combo",
                name = "",
                isFavorite = false,
                isHidden = false,
                isUserMerged = true,
                updatedAtEpochMs = 1_000L
            )
        )
        val box = PersonMemoryEngine.FaceBox(0.20f, 0.20f, 0.50f, 0.55f)
        val anchors = listOf(
            SavedPersonAnchorEntity("a1", "mem_alex", "p1", box.left, box.top, box.right, box.bottom, "g_normal", updatedAtEpochMs = 100L),
            SavedPersonAnchorEntity("a2", "mem_alex", "p2", box.left, box.top, box.right, box.bottom, "g_normal", updatedAtEpochMs = 100L),
            SavedPersonAnchorEntity("a3", "mem_alex", "p3", box.left, box.top, box.right, box.bottom, "g_sunglasses", updatedAtEpochMs = 100L),
            SavedPersonAnchorEntity("a4", "mem_unnamed_combo", "p10", box.left, box.top, box.right, box.bottom, "g_u1", updatedAtEpochMs = 100L),
            SavedPersonAnchorEntity("a5", "mem_unnamed_combo", "p11", box.left, box.top, box.right, box.bottom, "g_u2", updatedAtEpochMs = 100L)
        )

        // After changing detection/embeddings, Alex split into new_alex_1 & new_alex_sunglasses,
        // and the unnamed user-merged pair split into new_u1 & new_u2
        val clusters = listOf(
            PersonMemoryEngine.ActiveClusterSnapshot("new_alex_1", null, "", false, false, "f1", "p1", 2, setOf("p1", "p2")),
            PersonMemoryEngine.ActiveClusterSnapshot("new_alex_sunglasses", null, "", false, false, "f3", "p3", 1, setOf("p3")),
            PersonMemoryEngine.ActiveClusterSnapshot("new_u1", null, "", false, false, "f10", "p10", 1, setOf("p10")),
            PersonMemoryEngine.ActiveClusterSnapshot("new_u2", null, "", false, false, "f11", "p11", 1, setOf("p11"))
        )
        val faces = listOf(
            PersonMemoryEngine.ActiveFaceSnapshot("f1", "p1", "new_alex_1", box, 0.8f, "/tmp/f1.jpg"),
            PersonMemoryEngine.ActiveFaceSnapshot("f2", "p2", "new_alex_1", box, 0.7f, "/tmp/f2.jpg"),
            PersonMemoryEngine.ActiveFaceSnapshot("f3", "p3", "new_alex_sunglasses", box, 0.6f, "/tmp/f3.jpg"),
            PersonMemoryEngine.ActiveFaceSnapshot("f10", "p10", "new_u1", box, 0.7f, "/tmp/f10.jpg"),
            PersonMemoryEngine.ActiveFaceSnapshot("f11", "p11", "new_u2", box, 0.7f, "/tmp/f11.jpg")
        )

        val plan = PersonMemoryEngine.planReconciliation(memories, anchors, clusters, faces)

        // Alex is linked & named, his sunglasses split is scheduled to auto-merge back, and custom cover p2 is restored
        val alexLink = plan.links.firstOrNull { it.personId == "new_alex_1" }
        assertNotNull(alexLink)
        assertEquals("Alex", alexLink?.memory?.name)
        assertTrue(alexLink?.memory?.isFavorite == true)
        assertTrue(plan.merges.any { it.targetPersonId == "new_alex_1" && it.sourcePersonId == "new_alex_sunglasses" })
        assertTrue(plan.coverRestores.any { it.personId == "new_alex_1" && it.faceId == "f2" && it.itemId == "p2" })

        // Unnamed combined pair is ALSO auto-recombined!
        assertTrue(
            plan.merges.any {
                (it.targetPersonId == "new_u1" && it.sourcePersonId == "new_u2") ||
                    (it.targetPersonId == "new_u2" && it.sourcePersonId == "new_u1")
            }
        )
    }

    @Test
    fun personMemoryEngine_balancedPruningPreservesSmallCombinedSubgroupsAndCover() {
        val bigGroup = (1..200).map { idx ->
            SavedPersonAnchorEntity(
                anchorId = "big_$idx",
                memoryId = "mem_1",
                itemId = "photo_big_$idx",
                bboxLeft = 0.2f,
                bboxTop = 0.2f,
                bboxRight = 0.4f,
                bboxBottom = 0.4f,
                originGroupId = "group_big",
                qualityScore = 0.9f,
                updatedAtEpochMs = idx.toLong()
            )
        }
        val sunglassesGroup = (1..3).map { idx ->
            SavedPersonAnchorEntity(
                anchorId = "sun_$idx",
                memoryId = "mem_1",
                itemId = "photo_sun_$idx",
                bboxLeft = 0.2f,
                bboxTop = 0.2f,
                bboxRight = 0.4f,
                bboxBottom = 0.4f,
                originGroupId = "group_sunglasses",
                qualityScore = 0.4f,
                updatedAtEpochMs = 500L + idx
            )
        }
        val childhoodGroup = (1..2).map { idx ->
            SavedPersonAnchorEntity(
                anchorId = "child_$idx",
                memoryId = "mem_1",
                itemId = "photo_child_$idx",
                bboxLeft = 0.2f,
                bboxTop = 0.2f,
                bboxRight = 0.4f,
                bboxBottom = 0.4f,
                originGroupId = "group_childhood",
                qualityScore = 0.3f,
                updatedAtEpochMs = 600L + idx
            )
        }
        val manualPin = SavedPersonAnchorEntity(
            anchorId = "manual_1",
            memoryId = "mem_1",
            itemId = "photo_manual",
            bboxLeft = 0.2f,
            bboxTop = 0.2f,
            bboxRight = 0.4f,
            bboxBottom = 0.4f,
            originGroupId = "reassigned",
            isUserAssigned = true,
            qualityScore = 0.2f,
            updatedAtEpochMs = 700L
        )

        val kept = PersonMemoryEngine.pruneAndDeduplicateAnchors(
            anchors = bigGroup + sunglassesGroup + childhoodGroup + manualPin,
            maxPositiveCount = 30,
            coverItemId = "photo_big_1",
            coverBox = PersonMemoryEngine.FaceBox(0.2f, 0.2f, 0.4f, 0.4f)
        )
        assertEquals(30, kept.size)
        val keptIds = kept.map { it.anchorId }.toSet()
        assertTrue("Saved cover must survive pruning", "big_1" in keptIds)
        assertTrue("User-reassigned face must survive pruning", "manual_1" in keptIds)
        assertTrue("All 3 sunglasses subgroup anchors must survive", sunglassesGroup.all { it.anchorId in keptIds })
        assertTrue("All 2 childhood subgroup anchors must survive", childhoodGroup.all { it.anchorId in keptIds })
    }

    @Test
    fun durableMemoryRejection_blocksSuggestionsAndConsolidationEvenWithNewPersonIds() {
        val vecA = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0.08f, 0f, 0f))
        val vecB = FaceClusteringEngine.l2Normalize(floatArrayOf(0.98f, 0.19f, 0f, 0f))
        val rebuiltClusters = listOf(
            FaceClusteringEngine.ClusterCandidate("brand_new_p1", vecA, sampleCount = 4, isNamed = true, photoIds = setOf("a"), memoryId = "mem_twin_a"),
            FaceClusteringEngine.ClusterCandidate("brand_new_p2", vecB, sampleCount = 4, isNamed = false, photoIds = setOf("b"), memoryId = "mem_twin_b")
        )
        val rejected = setOf(FaceClusteringEngine.canonicalPairKey("mem_twin_a", "mem_twin_b"))
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(rebuiltClusters, rejectedPairs = rejected).isEmpty())
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(rebuiltClusters, rejectedPairs = rejected).isEmpty())
    }

    @Test
    fun petRecognition_acceptsObviousDomesticDogsAndCatsAndStrictlyRejectsWildlife() {
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        // 1. Clear domestic Golden Retriever -> accepted as DOG
        val goldenProbs = probsOf(207 to 0.72f, 208 to 0.14f)
        val goldenDet = PetRecognitionEngine.detectDomesticPet(
            probs = goldenProbs,
            analysis = AnimalTaxonomy.analyze(goldenProbs),
            mlKitLabels = listOf("Dog" to 0.94f, "Pet" to 0.88f)
        )
        assertEquals(PetRecognitionEngine.PetSpecies.DOG, goldenDet?.species)

        // 2. Clear domestic Tabby Cat -> accepted as CAT
        val tabbyProbs = probsOf(281 to 0.64f, 282 to 0.16f)
        val tabbyDet = PetRecognitionEngine.detectDomesticPet(
            probs = tabbyProbs,
            analysis = AnimalTaxonomy.analyze(tabbyProbs),
            mlKitLabels = listOf("Cat" to 0.91f)
        )
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, tabbyDet?.species)

        // 3. Lion (index 291, BIG_CAT) -> strictly REJECTED
        val lionProbs = probsOf(291 to 0.85f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(lionProbs, AnimalTaxonomy.analyze(lionProbs), listOf("Lion" to 0.95f))
        )

        // 4. Ambiguous big-cat cub leaking onto tabby -> strictly REJECTED
        val cheetahLeakProbs = probsOf(281 to 0.56f, 293 to 0.12f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(cheetahLeakProbs, AnimalTaxonomy.analyze(cheetahLeakProbs), listOf("Cat" to 0.70f))
        )

        // 5. Wolf / wild canine leaking onto Husky -> strictly REJECTED
        val wolfLeakProbs = probsOf(250 to 0.58f, 269 to 0.11f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(wolfLeakProbs, AnimalTaxonomy.analyze(wolfLeakProbs), listOf("Dog" to 0.70f))
        )

        // 6. Monkey / macaque (index 373) or monkey leaking onto affenpinscher (252) -> strictly REJECTED
        val monkeyProbs = probsOf(373 to 0.78f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(monkeyProbs, AnimalTaxonomy.analyze(monkeyProbs), listOf("Monkey" to 0.90f))
        )
        val monkeyDogLeakProbs = probsOf(252 to 0.58f, 373 to 0.08f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(monkeyDogLeakProbs, AnimalTaxonomy.analyze(monkeyDogLeakProbs))
        )

        // 7. Zoo / safari / wildlife photo -> strictly REJECTED even if ImageNet guesses a dog/cat
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = goldenProbs,
                analysis = AnimalTaxonomy.analyze(goldenProbs),
                mlKitLabels = listOf("Wildlife" to 0.85f, "Safari" to 0.72f)
            )
        )
    }

    @Test
    fun petRecognition_clustersSamePetSeparatesDifferentPetsAndHidesSinglePhotoStrays() {
        fun solidPixels(r: Int, g: Int, b: Int, size: Int = 64): IntArray {
            val argb = (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
            return IntArray(size * size) { argb }
        }
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        // Two photos of the same orange tabby cat under slightly different brightness -> cluster together!
        val tabbyProbsA = probsOf(281 to 0.65f, 282 to 0.20f)
        val tabbyProbsB = probsOf(281 to 0.58f, 282 to 0.24f)
        val orangeCoatA = PetRecognitionEngine.computeCoatColorDescriptor(solidPixels(215, 130, 55), 64, 64)
        val orangeCoatB = PetRecognitionEngine.computeCoatColorDescriptor(solidPixels(205, 122, 48), 64, 64)
        val blackCoat = PetRecognitionEngine.computeCoatColorDescriptor(solidPixels(24, 24, 28), 64, 64)

        val orangeCatA = PetRecognitionEngine.buildPetEmbedding(PetRecognitionEngine.PetSpecies.CAT, tabbyProbsA, orangeCoatA)
        val orangeCatB = PetRecognitionEngine.buildPetEmbedding(PetRecognitionEngine.PetSpecies.CAT, tabbyProbsB, orangeCoatB)
        val blackCat = PetRecognitionEngine.buildPetEmbedding(PetRecognitionEngine.PetSpecies.CAT, tabbyProbsA, blackCoat)

        val sameCatSim = FaceClusteringEngine.cosineSimilarity(orangeCatA, orangeCatB)
        val diffCatSim = FaceClusteringEngine.cosineSimilarity(orangeCatA, blackCat)
        assertTrue("Same orange tabby across lighting should match ($sameCatSim)", sameCatSim >= PetRecognitionEngine.PET_SINGLETON_MATCH_THRESHOLD)
        assertTrue("Orange tabby vs black cat should stay separate ($diffCatSim)", diffCatSim < PetRecognitionEngine.PET_CLUSTER_MATCH_THRESHOLD)

        // Golden Retriever vs Siberian Husky -> completely separate
        val goldenEmb = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.DOG,
            probsOf(207 to 0.80f),
            PetRecognitionEngine.computeCoatColorDescriptor(solidPixels(210, 175, 110), 64, 64)
        )
        val huskyEmb = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.DOG,
            probsOf(250 to 0.78f),
            PetRecognitionEngine.computeCoatColorDescriptor(solidPixels(185, 190, 195), 64, 64)
        )
        assertTrue(FaceClusteringEngine.cosineSimilarity(goldenEmb, huskyEmb) < 0.45f)

        // Single-photo random stray dog/cat must be HIDDEN; multi-photo (2+) or named pets are SHOWN
        assertFalse(PetRecognitionEngine.shouldDisplayCluster(PersonClusterEntity.KIND_PET_DOG, photoCount = 1, isNamed = false, isFavorite = false))
        assertFalse(PetRecognitionEngine.shouldDisplayCluster(PersonClusterEntity.KIND_PET_CAT, photoCount = 1, isNamed = false, isFavorite = false))
        assertTrue(PetRecognitionEngine.shouldDisplayCluster(PersonClusterEntity.KIND_PET_DOG, photoCount = 2, isNamed = false, isFavorite = false))
        assertTrue(PetRecognitionEngine.shouldDisplayCluster(PersonClusterEntity.KIND_PET_CAT, photoCount = 1, isNamed = true, isFavorite = false))
        assertTrue(PetRecognitionEngine.shouldDisplayCluster(PersonClusterEntity.KIND_HUMAN, photoCount = 1, isNamed = false, isFavorite = false))

        // Different entity kinds (e.g. Dog vs Cat or Human vs Dog) must NEVER auto-consolidate or cross-suggest
        val crossKindClusters = listOf(
            FaceClusteringEngine.ClusterCandidate("p_dog", goldenEmb, sampleCount = 3, entityKind = PersonClusterEntity.KIND_PET_DOG),
            FaceClusteringEngine.ClusterCandidate("p_cat", goldenEmb, sampleCount = 3, entityKind = PersonClusterEntity.KIND_PET_CAT)
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(crossKindClusters).isEmpty())
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(crossKindClusters).isEmpty())
    }

    @Test
    fun durableReassignment_excludesOldPersonAndPinsNewPersonAcrossRebuilds() {
        val originalBox = PersonMemoryEngine.FaceBox(0.20f, 0.15f, 0.45f, 0.45f)
        // Slightly shifted box as if a future face detector framed the face slightly looser
        val rebuiltBox = PersonMemoryEngine.FaceBox(0.18f, 0.13f, 0.47f, 0.47f)

        val anchorsForPhoto = listOf(
            // Old auto-anchor on Alex + explicit exclusion added when user moved photo from Alex -> Sarah
            SavedPersonAnchorEntity(
                anchorId = "anc_old_pos",
                memoryId = "mem_alex",
                itemId = "photo_wrong",
                bboxLeft = originalBox.left,
                bboxTop = originalBox.top,
                bboxRight = originalBox.right,
                bboxBottom = originalBox.bottom,
                originGroupId = "p_alex",
                isUserAssigned = false,
                isExcluded = false,
                qualityScore = 0.8f,
                updatedAtEpochMs = 1L
            ),
            SavedPersonAnchorEntity(
                anchorId = "anc_old_excl",
                memoryId = "mem_alex",
                itemId = "photo_wrong",
                bboxLeft = originalBox.left,
                bboxTop = originalBox.top,
                bboxRight = originalBox.right,
                bboxBottom = originalBox.bottom,
                originGroupId = "p_alex",
                isUserAssigned = true,
                isExcluded = true,
                qualityScore = 0.8f,
                updatedAtEpochMs = 2L
            ),
            // User-assigned positive anchor on Sarah
            SavedPersonAnchorEntity(
                anchorId = "anc_new_pos",
                memoryId = "mem_sarah",
                itemId = "photo_wrong",
                bboxLeft = originalBox.left,
                bboxTop = originalBox.top,
                bboxRight = originalBox.right,
                bboxBottom = originalBox.bottom,
                originGroupId = "reassigned_2",
                isUserAssigned = true,
                isExcluded = false,
                qualityScore = 0.8f,
                updatedAtEpochMs = 2L
            )
        )

        val prunedAlex = PersonMemoryEngine.pruneAndDeduplicateAnchors(
            anchorsForPhoto.filter { it.memoryId == "mem_alex" }
        )
        // Pruning must drop the stale positive anchor on Alex and keep the exclusion!
        assertEquals(1, prunedAlex.size)
        assertTrue(prunedAlex.single().isExcluded)

        val combinedAfterPrune = prunedAlex + anchorsForPhoto.filter { it.memoryId == "mem_sarah" }
        val excluded = PersonMemoryEngine.findExcludedMemoryIds(rebuiltBox, combinedAfterPrune)
        assertEquals(setOf("mem_alex"), excluded)

        val winner = PersonMemoryEngine.findBestPositiveMemoryId(
            detected = rebuiltBox,
            anchorsForItem = combinedAfterPrune,
            validMemoryIds = setOf("mem_alex", "mem_sarah"),
            excludedMemoryIds = excluded
        )
        assertEquals("mem_sarah", winner)
    }

    @Test
    fun nonHumanFaceGate_vetoes3dPrintsFigurinesAndInanimateObjectsWhileKeepingRealHumans() {
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        // 1. 3D-printed bust: ML Kit sees Plastic/Product (no human cues), ImageNet spreads small mass across objects
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Plastic" to 0.74f, "Product" to 0.62f),
                cropImageNetLabels = listOf("vase" to 0.14f, "teapot" to 0.11f)
            )
        )

        // 2. Fragmented 3D-print / figurine probability mass summed across fake-face classes (mask + vase + piggy bank + pedestal)
        val printProbs = probsOf(
            643 to 0.10f, // mask
            883 to 0.08f, // vase
            719 to 0.07f, // piggy bank
            708 to 0.06f  // pedestal
        )
        val printAnalysis = AnimalTaxonomy.analyze(printProbs)
        assertTrue(
            AnimalTaxonomy.isNonHumanFace(
                crop = printAnalysis,
                wholePhoto = null,
                mlKitHumanConfidence = 0f,
                hasMlKitCropLabels = true
            )
        )

        // 3. Inanimate mechanical/household crop (e.g. car grille / clock / appliance) with zero ML Kit human cues
        val inanimateProbs = probsOf(
            581 to 0.20f, // grille
            409 to 0.18f, // analog clock
            742 to 0.16f, // printer
            527 to 0.15f  // desktop computer
        )
        assertTrue(
            AnimalTaxonomy.isNonHumanFace(
                crop = AnimalTaxonomy.analyze(inanimateProbs),
                wholePhoto = null,
                mlKitHumanConfidence = 0f,
                hasMlKitCropLabels = true
            )
        )

        // 4. Whole-photo 3D-print / action-figure context with zero whole-photo human cues vetoes weak hallucinated crop
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Eye" to 0.42f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = listOf("Toy" to 0.78f, "Plastic" to 0.71f, "Figurine" to 0.64f)
            )
        )

        // 5. Real human portrait (even standing near wood/metal or holding a mug, with strong ML Kit human cues) MUST PASS
        assertFalse(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Face" to 0.92f, "Person" to 0.89f, "Hair" to 0.80f, "Wood" to 0.55f),
                cropImageNetLabels = listOf("sweatshirt" to 0.45f),
                wholePhotoMlKitLabels = listOf("Person" to 0.94f, "Tableware" to 0.62f)
            )
        )
        val humanProbs = probsOf(841 to 0.42f, 837 to 0.18f) // sweatshirt + sunglasses
        assertFalse(
            AnimalTaxonomy.isNonHumanFace(
                crop = AnimalTaxonomy.analyze(humanProbs),
                wholePhoto = null,
                mlKitHumanConfidence = 0.88f,
                hasMlKitCropLabels = true
            )
        )
    }

    @Test
    fun computeFittedFaceRect_mapsNormalizedBoxesAccuratelyForLandscapeAndPortraitPhotos() {
        // Landscape 2000x1000 photo inside a square 400x400 container -> drawn 400x200, offsetY = 100
        val landscapeRect = com.luminagallery.drive.ui.screens.people.computeFittedFaceRect(
            containerW = 400f,
            containerH = 400f,
            imageW = 2000f,
            imageH = 1000f,
            bboxLeft = 0.25f,
            bboxTop = 0.20f,
            bboxRight = 0.50f,
            bboxBottom = 0.70f
        )!!
        assertEquals(100f, landscapeRect.left, 0.01f)
        assertEquals(140f, landscapeRect.top, 0.01f)
        assertEquals(100f, landscapeRect.width, 0.01f)
        assertEquals(100f, landscapeRect.height, 0.01f)

        // Portrait 1000x2000 photo inside a wide 400x200 container -> drawn 100x200, offsetX = 150
        val portraitRect = com.luminagallery.drive.ui.screens.people.computeFittedFaceRect(
            containerW = 400f,
            containerH = 200f,
            imageW = 1000f,
            imageH = 2000f,
            bboxLeft = 0.20f,
            bboxTop = 0.10f,
            bboxRight = 0.80f,
            bboxBottom = 0.40f
        )!!
        assertEquals(170f, portraitRect.left, 0.01f)
        assertEquals(20f, portraitRect.top, 0.01f)
        assertEquals(60f, portraitRect.width, 0.01f)
        assertEquals(60f, portraitRect.height, 0.01f)
    }

    @Test
    fun groupPhotoDetection_tileRegionsInteriorClipGuardAndNmsPreserveAllAdjacentFaces() {
        // 1. Overlapping tile layout for crowded 4:3 group shot (2x2) and wide panorama (3x1)
        val gridTiles = FaceClusteringEngine.computeGroupTileRegions(
            imageWidth = 1280,
            imageHeight = 960,
            faceCountPass1 = 4,
            hasSmallFaces = true
        )
        assertEquals(4, gridTiles.size)
        // Tiles must overlap horizontally and vertically so no face falls in a crack
        assertTrue(gridTiles[0].right > gridTiles[1].left + 100)
        assertTrue(gridTiles[0].bottom > gridTiles[2].top + 100)

        val wideTiles = FaceClusteringEngine.computeGroupTileRegions(
            imageWidth = 1920,
            imageHeight = 900,
            faceCountPass1 = 3,
            hasSmallFaces = true
        )
        assertEquals(3, wideTiles.size)

        // 2. Interior tile border clip guard rejects half-cut faces on interior tile edges,
        //    but NEVER rejects faces touching the actual outer photo border
        val leftTile = gridTiles[0] // left = 0, right = ~768, top = 0, bottom = ~576
        assertTrue(
            FaceClusteringEngine.isClippedByInteriorTileBorder(
                faceLeft = 720f, faceTop = 100f, faceRight = leftTile.right.toFloat(), faceBottom = 180f,
                tile = leftTile, fullWidth = 1280, fullHeight = 960
            )
        )
        assertFalse(
            FaceClusteringEngine.isClippedByInteriorTileBorder(
                faceLeft = 0f, faceTop = 100f, faceRight = 70f, faceBottom = 180f,
                tile = leftTile, fullWidth = 1280, fullHeight = 960
            )
        )

        // 3. NMS merges full+tile duplicate of Person A (keeping higher-score tile hit)
        //    while keeping Person B standing immediately beside Person A!
        data class Det(val id: String, val box: PersonMemoryEngine.FaceBox, val score: Float)
        val detections = listOf(
            Det("A_pass1", PersonMemoryEngine.FaceBox(0.10f, 0.20f, 0.18f, 0.30f), score = 16.0f),
            Det("A_tile", PersonMemoryEngine.FaceBox(0.102f, 0.202f, 0.182f, 0.302f), score = 19.5f),
            Det("B_tile", PersonMemoryEngine.FaceBox(0.19f, 0.20f, 0.27f, 0.30f), score = 18.0f)
        )
        val deduped = FaceClusteringEngine.deduplicateDetectedFaces(
            items = detections,
            boxOf = { it.box },
            scoreOf = { it.score }
        )
        assertEquals(2, deduped.size)
        assertEquals(setOf("A_tile", "B_tile"), deduped.map { it.id }.toSet())
    }

    @Test
    fun groupPhotoGeometryAndCropVerification_acceptsSmallGroupFacesWhileStillBlockingAnimalsAndToys() {
        // Clear 48px face (3.75% width) in a 1280px 10-person group photo where ML Kit omitted eye-open/smile classification
        val smallGroupFaceValid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = 500f,
            bboxTop = 300f,
            bboxRight = 548f,
            bboxBottom = 352f,
            imageWidthPx = 1280f,
            eulerY = 20f,
            eulerX = 5f,
            eyeA = FaceClusteringEngine.Point2D(533f, 320f),
            eyeB = FaceClusteringEngine.Point2D(515f, 320f),
            nose = FaceClusteringEngine.Point2D(524f, 331f),
            mouth = FaceClusteringEngine.Point2D(524f, 342f),
            hasClassification = false,
            minFacePx = 38f,
            isGroupPhoto = true
        )
        assertTrue("Valid clear group face must pass Gate 1", smallGroupFaceValid)

        // Meanwhile a super-small 36px (2.8% width) distant crowd speck MUST be rejected automatically,
        // yet STILL pass when the user explicitly targets it interactively via manual tap/box override!
        assertFalse(
            "Super-small 2.8% crowd speck must be rejected automatically",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 500f, bboxTop = 300f, bboxRight = 536f, bboxBottom = 340f,
                imageWidthPx = 1280f, eulerY = 8f, eulerX = 2f,
                eyeA = FaceClusteringEngine.Point2D(524f, 315f),
                eyeB = FaceClusteringEngine.Point2D(512f, 315f),
                nose = FaceClusteringEngine.Point2D(518f, 323f),
                mouth = FaceClusteringEngine.Point2D(518f, 332f),
                hasClassification = true,
                minFacePx = 34f,
                isGroupPhoto = true
            )
        )
        assertTrue(
            "Manual interactive tap override must still allow targeting a small missed face",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 500f, bboxTop = 300f, bboxRight = 536f, bboxBottom = 340f,
                imageWidthPx = 1280f, eulerY = 8f, eulerX = 2f,
                eyeA = FaceClusteringEngine.Point2D(524f, 315f),
                eyeB = FaceClusteringEngine.Point2D(512f, 315f),
                nose = FaceClusteringEngine.Point2D(518f, 323f),
                mouth = FaceClusteringEngine.Point2D(518f, 332f),
                hasClassification = true,
                minFacePx = 22f,
                isGroupPhoto = true,
                minRelSizeOverride = FaceClusteringEngine.INTERACTIVE_MANUAL_MIN_RELATIVE_FACE_SIZE
            )
        )

        // Confirmed group scene softens generic wall/table background inanimate noise on a small crop,
        // while STILL strictly blocking dogs, parrots, and toys in the same photo!
        assertFalse(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Wood" to 0.72f, "Wall" to 0.61f),
                cropImageNetLabels = listOf("dining table" to 0.28f),
                wholePhotoMlKitLabels = listOf("People" to 0.91f, "Family" to 0.80f),
                isConfirmedHumanGroupScene = true
            )
        )
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Dog" to 0.88f, "Pet" to 0.81f),
                cropImageNetLabels = listOf("golden retriever" to 0.62f),
                wholePhotoMlKitLabels = listOf("People" to 0.91f),
                isConfirmedHumanGroupScene = true
            )
        )
    }

    @Test
    fun optimalPerPhotoAssignment_preventsWeakFaceFromStealingSharpFaceClusterAndDisambiguatesTwins() {
        val alice = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val bob = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f))
        val candidates = listOf(
            FaceClusteringEngine.ClusterCandidate("p_alice", alice, sampleCount = 5, isNamed = true),
            FaceClusteringEngine.ClusterCandidate("p_bob", bob, sampleCount = 5, isNamed = true)
        )

        // Face 0 appears first in detector order and weakly resembles Alice (0.64) + Bob (0.76)
        // Face 1 is the real sharp foreground Alice (0.96)
        val weakBob = FaceClusteringEngine.l2Normalize(floatArrayOf(0.64f, 0.76f, 0.1f, 0f))
        val sharpAlice = FaceClusteringEngine.l2Normalize(floatArrayOf(0.96f, 0.20f, 0.1f, 0f))

        val assigned = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(0, weakBob, qualityScore = 0.45f),
                FaceClusteringEngine.PhotoFaceForAssignment(1, sharpAlice, qualityScore = 0.90f)
            ),
            candidates = candidates
        )
        assertEquals("p_alice", assigned[1]?.personId)
        assertEquals("p_bob", assigned[0]?.personId)

        // Twins / look-alikes standing together in one photo:
        // Twin A's sharp face matches twin1 strongly (0.92), removing twin1 from Twin B's pool so
        // Twin B (which otherwise had close similarity to both twin1 & twin2) cleanly resolves to twin2!
        val twin1Vec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.82f, 0.57f, 0f, 0f))
        val twin2Vec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.57f, 0.82f, 0f, 0f))
        val twinCandidates = listOf(
            FaceClusteringEngine.ClusterCandidate("twin_1", twin1Vec, sampleCount = 4),
            FaceClusteringEngine.ClusterCandidate("twin_2", twin2Vec, sampleCount = 4)
        )
        val faceA = FaceClusteringEngine.l2Normalize(floatArrayOf(0.86f, 0.51f, 0f, 0f)) // ~0.996 to twin1, ~0.908 to twin2
        val faceB = FaceClusteringEngine.l2Normalize(floatArrayOf(0.67f, 0.74f, 0f, 0f)) // ~0.971 to twin1, ~0.988 to twin2 (gap only 0.017!)
        val twinAssigned = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(0, faceB, qualityScore = 0.70f),
                FaceClusteringEngine.PhotoFaceForAssignment(1, faceA, qualityScore = 0.85f)
            ),
            candidates = twinCandidates
        )
        assertEquals("twin_1", twinAssigned[1]?.personId)
        assertEquals("twin_2", twinAssigned[0]?.personId)
    }

    @Test
    fun faceAgeBandClassification_identifiesBabiesAndChildrenWithoutMisclassifyingParentsOrAdults() {
        // 1. Parent holding a baby in a 2-face photo: whole photo says "Baby", but Mom's crop says "Woman"
        val momBand = FaceClusteringEngine.classifyFaceAgeBand(
            cropMlLabels = listOf("Woman" to 0.86f, "Person" to 0.93f, "Smile" to 0.80f),
            wholePhotoMlLabels = listOf("Baby" to 0.88f, "Person" to 0.95f),
            wholePhotoInfantCueMass = 0.45f,
            detectedFacesInPhoto = 2
        )
        assertEquals(FaceClusteringEngine.FaceAgeBand.STANDARD, momBand)

        val babyBand = FaceClusteringEngine.classifyFaceAgeBand(
            cropMlLabels = listOf("Baby" to 0.82f, "Toddler" to 0.65f, "Cheek" to 0.74f),
            wholePhotoMlLabels = listOf("Baby" to 0.88f, "Person" to 0.95f),
            detectedFacesInPhoto = 2
        )
        assertEquals(FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, babyBand)

        // 2. Young child (~5yo)
        val childBand = FaceClusteringEngine.classifyFaceAgeBand(
            cropMlLabels = listOf("Child" to 0.74f, "Smile" to 0.81f, "Face" to 0.88f),
            detectedFacesInPhoto = 1
        )
        assertEquals(FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, childBand)

        // 3. Bearded adult never misclassified even if a stray weak label appears
        val beardedAdult = FaceClusteringEngine.classifyFaceAgeBand(
            cropMlLabels = listOf("Beard" to 0.72f, "Child" to 0.48f, "Person" to 0.91f),
            detectedFacesInPhoto = 1
        )
        assertEquals(FaceClusteringEngine.FaceAgeBand.STANDARD, beardedAdult)
    }

    @Test
    fun youthSafeClustering_blocksBabyHubPoisoningAdultCrossMixAndDifferentYearSiblings() {
        val dayMs = 24L * 60L * 60L * 1000L
        val jan2024 = 1_704_067_200_000L
        val baseVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        // Cosine ~0.68 (would previously merge two unrelated babies under the 0.58 adult bar!)
        val unrelatedBabyVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.68f, 0.733f, 0f, 0f))
        // Cosine ~0.82 (very close match — same baby)
        val sameBabyVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.82f, 0.572f, 0f, 0f))

        val babyCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "baby_1",
            centroid = baseVec,
            sampleCount = 3,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = jan2024,
            maxPhotoEpochMs = jan2024 + 10 * dayMs
        )
        val adultCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "mom_1",
            centroid = baseVec,
            sampleCount = 5,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = jan2024,
            maxPhotoEpochMs = jan2024 + 10 * dayMs
        )

        // 1. Unrelated baby at 0.68 MUST NOT attach to baby_1
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = unrelatedBabyVec,
                candidates = listOf(babyCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = jan2024 + 15 * dayMs
            )
        )

        // 2. Same baby 20 days later at 0.82 DOES attach cleanly
        val matchedSameBaby = FaceClusteringEngine.findBestMatchingCluster(
            embedding = sameBabyVec,
            candidates = listOf(babyCluster),
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            photoEpochMs = jan2024 + 20 * dayMs
        )
        assertEquals("baby_1", matchedSameBaby?.personId)

        // 3. Different baby / younger sibling 2 years later at 0.82 MUST NOT attach to baby_1
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = sameBabyVec,
                candidates = listOf(babyCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = jan2024 + 730 * dayMs
            )
        )

        // 4. Baby face MUST NEVER attach to an established adult cluster (even at high similarity!)
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = sameBabyVec,
                candidates = listOf(adultCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = jan2024 + 5 * dayMs
            )
        )

        // 5. Ambiguity margin guard blocks borderline look-alike match when #1 and #2 are too close
        val candA = FaceClusteringEngine.ClusterCandidate("cA", FaceClusteringEngine.l2Normalize(floatArrayOf(0.76f, 0.65f, 0f, 0f)), 3)
        val candB = FaceClusteringEngine.ClusterCandidate("cB", FaceClusteringEngine.l2Normalize(floatArrayOf(0.73f, 0.68f, 0f, 0f)), 3)
        val ambiguousQuery = FaceClusteringEngine.l2Normalize(floatArrayOf(0.86f, 0.0f, 0.51f, 0f)) // ~0.654 to cA, ~0.628 to cB (margin 0.026 < 0.045)
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = ambiguousQuery,
                candidates = listOf(candA, candB)
            )
        )
    }

    @Test
    fun autoConsolidation_neverAutoMergesInfantsAndVerifiesExemplarConsistency() {
        val v1 = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0.05f, 0f, 0f))
        val v2 = FaceClusteringEngine.l2Normalize(floatArrayOf(0.99f, 0.14f, 0f, 0f))

        // 1. Infant clusters NEVER auto-consolidate automatically (user can always combine manually)
        val infants = listOf(
            FaceClusteringEngine.ClusterCandidate("b1", v1, sampleCount = 3, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, photoIds = setOf("p1")),
            FaceClusteringEngine.ClusterCandidate("b2", v2, sampleCount = 3, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, photoIds = setOf("p2"))
        )
        assertTrue(FaceClusteringEngine.findAutoConsolidationPairs(infants).isEmpty())

        // 2. Drifted centroid whose real per-face exemplars are actually dissimilar MUST NOT auto-merge
        val driftedHubExemplars = listOf(
            FaceClusteringEngine.l2Normalize(floatArrayOf(0.45f, 0.89f, 0f, 0f)),
            FaceClusteringEngine.l2Normalize(floatArrayOf(0.45f, -0.89f, 0f, 0f))
        )
        val targetExemplars = listOf(FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f)))
        val driftedPair = listOf(
            FaceClusteringEngine.ClusterCandidate("hub", v1, sampleCount = 4, photoIds = setOf("p1"), exemplarEmbeddings = driftedHubExemplars),
            FaceClusteringEngine.ClusterCandidate("other", v2, sampleCount = 3, photoIds = setOf("p2"), exemplarEmbeddings = targetExemplars)
        )
        assertTrue(
            "Exemplar consistency check must block drifted hub centroids from auto-merging",
            FaceClusteringEngine.findAutoConsolidationPairs(driftedPair).isEmpty()
        )
    }

    @Test
    fun qualityWeightedCentroidAndDriveScanUrl_protectCentroidsAndUpgradeDriveGroupResolution() {
        // Tiny blurry group-photo face should NOT drift an established cluster's centroid
        assertEquals(
            0f,
            FaceClusteringEngine.computeCentroidUpdateWeight(faceQuality = 0.25f, existingSampleCount = 10),
            0.001f
        )
        assertEquals(
            1.0f,
            FaceClusteringEngine.computeCentroidUpdateWeight(faceQuality = 0.80f, existingSampleCount = 10),
            0.001f
        )

        // Drive scan URL upgrades to =s1024 on Wi-Fi and =s768 on metered for crisp group detection
        val baseLink = "https://lh3.googleusercontent.com/test-photo=s220"
        val wifiScan = com.luminagallery.drive.data.remote.DriveConstants.buildScanThumbnailUrl(
            thumbnailLink = baseLink, fileId = "f1", isUnmeteredWifi = true
        )
        val meteredScan = com.luminagallery.drive.data.remote.DriveConstants.buildScanThumbnailUrl(
            thumbnailLink = baseLink, fileId = "f1", isUnmeteredWifi = false
        )
        assertTrue("Expected =s1024 on Wi-Fi, got $wifiScan", wifiScan?.endsWith("=s1024") == true)
        assertTrue("Expected =s768 on metered, got $meteredScan", meteredScan?.endsWith("=s768") == true)
    }

    @Test
    fun multiPrototypeBank_encodesDecodesAndPreservesLinkedBabyAndAdultTemplates() {
        val dayMs = 24L * 60L * 60L * 1000L
        val yr2004 = 1_088_640_000_000L // ~Jul 2004
        val yr2025 = 1_751_328_000_000L // ~Jul 2025
        val adultVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val babyVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f))

        // 1. Building a bank from 18 adult photos + 2 user-linked baby photos MUST keep both bands!
        val seeds = buildList {
            repeat(18) { i ->
                add(
                    FaceClusteringEngine.FacePrototypeSeed(
                        embedding = FaceClusteringEngine.l2Normalize(floatArrayOf(0.98f, 0.02f * (i % 3), 0.1f, 0f)),
                        ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                        photoEpochMs = yr2025 + i * 20 * dayMs,
                        qualityScore = 0.85f
                    )
                )
            }
            add(
                FaceClusteringEngine.FacePrototypeSeed(
                    embedding = babyVec,
                    ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                    photoEpochMs = yr2004,
                    qualityScore = 0.72f
                )
            )
            add(
                FaceClusteringEngine.FacePrototypeSeed(
                    embedding = FaceClusteringEngine.l2Normalize(floatArrayOf(0.05f, 0.99f, 0f, 0f)),
                    ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                    photoEpochMs = yr2004 + 30 * dayMs,
                    qualityScore = 0.78f
                )
            )
        }
        val built = FaceClusteringEngine.buildPrototypeBankFromFaces(seeds)
        assertTrue(built.size in 2..FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON)
        assertTrue("Adult prototype must be preserved", built.any { it.ageBand == FaceClusteringEngine.FaceAgeBand.STANDARD })
        val babyProto = built.firstOrNull { it.ageBand == FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER }
        assertNotNull("Linked baby prototype must survive alongside 18 adult photos", babyProto)
        assertTrue(
            "Baby prototype must stay crisp and un-smeared by adult vectors",
            FaceClusteringEngine.cosineSimilarity(babyProto!!.embedding, babyVec) > 0.98f
        )

        // 2. Binary LPR1 encode -> decode round-trip fidelity
        val encoded = FaceClusteringEngine.encodePrototypes(built)
        val decoded = FaceClusteringEngine.decodePrototypes(encoded)
        assertEquals(built.size, decoded.size)
        for (i in built.indices) {
            assertEquals(built[i].ageBand, decoded[i].ageBand)
            assertEquals(built[i].minEpochMs, decoded[i].minEpochMs)
            assertEquals(built[i].maxEpochMs, decoded[i].maxEpochMs)
            assertEquals(built[i].sampleCount, decoded[i].sampleCount)
            assertEquals(built[i].embedding.size, decoded[i].embedding.size)
            for (k in built[i].embedding.indices) {
                assertEquals(built[i].embedding[k], decoded[i].embedding[k], 1e-5f)
            }
        }

        // 3. Incremental updatePrototypeBank when full (8 slots) compacts same-ageBand pairs
        //    and NEVER collapses the lone adult prototype into a baby prototype!
        var bank = listOf(
            FaceClusteringEngine.FacePrototype(adultVec, FaceClusteringEngine.FaceAgeBand.STANDARD, yr2025, yr2025, 10)
        )
        repeat(FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON) { q ->
            bank = FaceClusteringEngine.updatePrototypeBank(
                existing = bank,
                newEmbedding = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0.9f, 0.1f * (q + 1), 0f)),
                ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = yr2004 + q * 130 * dayMs, // distinct >90d quarters
                maxPrototypes = FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON
            )
        }
        assertEquals(FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON, bank.size)
        val survivingAdult = bank.firstOrNull { it.ageBand == FaceClusteringEngine.FaceAgeBand.STANDARD }
        assertNotNull("Adult prototype must survive baby quarterly compaction", survivingAdult)
        assertTrue(FaceClusteringEngine.cosineSimilarity(survivingAdult!!.embedding, adultVec) > 0.999f)
    }

    @Test
    fun linkedMultiAgePrototypes_matchFutureBabyAndAdultPhotosWhileStillBlockingUnrelatedInfants() {
        val dayMs = 24L * 60L * 60L * 1000L
        val yr2004 = 1_088_640_000_000L
        val yr2025 = 1_751_328_000_000L

        val adultAlexVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val babyAlexVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f))

        // Adult Alex AFTER user linked his 2004 baby photos: holds both adult & baby prototypes!
        val alexWithLinkedBaby = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alex",
            centroid = adultAlexVec,
            sampleCount = 22,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = yr2004,
            maxPhotoEpochMs = yr2025,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(
                    embedding = adultAlexVec,
                    ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                    minEpochMs = yr2025 - 300 * dayMs,
                    maxEpochMs = yr2025,
                    sampleCount = 19
                ),
                FaceClusteringEngine.FacePrototype(
                    embedding = babyAlexVec,
                    ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                    minEpochMs = yr2004,
                    maxEpochMs = yr2004 + 45 * dayMs,
                    sampleCount = 3
                )
            )
        )

        // 1. Newly scanned 2004 baby photo of Alex -> matches Alex automatically via linked baby prototype!
        val new2004BabyAlex = FaceClusteringEngine.l2Normalize(floatArrayOf(0.05f, 0.88f, 0.47f, 0f)) // ~0.88 to babyAlex
        val babyMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = new2004BabyAlex,
            candidates = listOf(alexWithLinkedBaby),
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            photoEpochMs = yr2004 + 60 * dayMs
        )
        assertEquals("p_alex", babyMatch?.personId)

        // 2. Newly scanned 2025 adult photo of Alex -> matches Alex automatically via adult prototype!
        val new2025AdultAlex = FaceClusteringEngine.l2Normalize(floatArrayOf(0.86f, 0.05f, 0.50f, 0f))
        val adultMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = new2025AdultAlex,
            candidates = listOf(alexWithLinkedBaby),
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = yr2025 + 10 * dayMs
        )
        assertEquals("p_alex", adultMatch?.personId)

        // 3. A 2025 photo of a DIFFERENT baby (even visually close to babyAlexVec!) MUST NOT attach to
        //    Alex because the 2004 baby prototype's 120-day temporal guard blocks 2025 AND the adult
        //    prototype's hard adult-vs-infant firewall blocks infants!
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = new2004BabyAlex,
                candidates = listOf(alexWithLinkedBaby),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = yr2025 + 5 * dayMs
            )
        )
    }

    @Test
    fun youthContextMatching_boostsSameBurstAndParentCoOccurrenceWhilePreservingVisualFloorAndSiblingSeparation() {
        val minMs = 60L * 1000L
        val t0 = 1_735_689_600_000L // Jan 1 2025
        val miaVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        // Cosine 0.71: below raw 0.75 infant bar, above 0.62 visual floor -> needs genuine burst/parent context
        val miaBurstAngleVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.71f, 0.704f, 0f, 0f))
        // Cosine 0.50: below 0.62 visual floor -> NEVER eligible for context boost!
        val unrelatedBabyVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.50f, 0.866f, 0f, 0f))

        val miaCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "baby_mia",
            centroid = miaVec,
            sampleCount = 4,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 10 * minMs,
            companionAdultCounts = mapOf("p_mom" to 3, "p_dad" to 2),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = t0 + 2 * minMs,
                    albumId = "album_camera",
                    city = "Amsterdam"
                )
            )
        )

        val strongContext = FaceClusteringEngine.PhotoMatchContext(
            photoEpochMs = t0 + 6 * minMs, // 4 min after previous Mia photo
            albumId = "album_camera",
            city = "Amsterdam",
            coOccurringAdultIds = setOf("p_mom", "p_dad")
        )

        // 1. Direct bonus check: capped at MAX_CONTEXT_SIMILARITY_BONUS (0.070) for 0.71 face, 0.0 for 0.50 face
        val validBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            context = strongContext,
            candidate = miaCluster,
            rawVisualSimilarity = 0.71f
        )
        assertEquals(FaceClusteringEngine.MAX_CONTEXT_SIMILARITY_BONUS, validBonus, 1e-4f)

        val blockedBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            context = strongContext,
            candidate = miaCluster,
            rawVisualSimilarity = 0.50f
        )
        assertEquals(0f, blockedBonus, 1e-4f)

        // 2. Outside the burst/outing window & without parent context, 0.71 infant face stays unmatched;
        //    WITH same-burst + parent context it attaches cleanly!
        val dayMs = 24L * 60L * 60L * 1000L
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = miaBurstAngleVec,
                candidates = listOf(miaCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = t0 + 5 * dayMs
            )
        )
        val matchedWithContext = FaceClusteringEngine.findBestMatchingCluster(
            embedding = miaBurstAngleVec,
            candidates = listOf(miaCluster),
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            photoEpochMs = t0 + 6 * minMs,
            context = strongContext
        )
        assertEquals("baby_mia", matchedWithContext?.personId)

        // 3. Unrelated baby at 0.50 in the exact same burst with Mom & Dad STILL never attaches!
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = unrelatedBabyVec,
                candidates = listOf(miaCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = t0 + 6 * minMs,
                context = strongContext
            )
        )

        // 4. Two twin/sibling babies sharing Mom & Dad + same burst: even when rawSim (0.78 vs 0.76)
        //    plus +0.07 shared context pushes effSim to 0.85 vs 0.83, the ambiguity guard checks raw
        //    visual similarity (< 0.84) and gap (0.02 < 0.080) and BLOCKS mixing siblings!
        val siblingNoel = miaCluster.copy(
            personId = "baby_noel",
            centroid = FaceClusteringEngine.l2Normalize(floatArrayOf(0.85f, 0.5268f, 0f, 0f))
        )
        // dot with mia(1,0,0,0) = 0.78; dot with noel(0.85,0.5268,0,0) = 0.78*0.85 + 0.20*0.5268 = 0.768
        val ambiguousBetweenSiblings = FaceClusteringEngine.l2Normalize(floatArrayOf(0.78f, 0.20f, 0.593f, 0f))
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = ambiguousBetweenSiblings,
                candidates = listOf(miaCluster, siblingNoel),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                photoEpochMs = t0 + 6 * minMs,
                context = strongContext
            )
        )
    }

    @Test
    fun ageProgressionMergeSuggestionsAndLinkCandidateRanking_surfaceFamilyBridgesAndEarlierEras() {
        val yrMs = 365L * 24L * 60L * 60L * 1000L
        val yr2004 = 1_088_640_000_000L
        val yr2021 = 1_625_097_600_000L
        val yr2023 = yr2021 + 2 * yrMs
        val yr2025 = yr2021 + 4 * yrMs

        val babyLeoVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        // Cosine 0.56: below solo infant 0.68 bar, but strong enough for a family-backed Age-Bridge prompt!
        val childLeoVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.56f, 0.828f, 0f, 0f))

        val babyLeo = FaceClusteringEngine.ClusterCandidate(
            personId = "p_baby_leo",
            centroid = babyLeoVec,
            sampleCount = 4,
            isNamed = false,
            photoIds = setOf("b1", "b2", "b3", "b4"),
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = yr2021,
            maxPhotoEpochMs = yr2021 + 90L * 24L * 60L * 60L * 1000L,
            companionAdultCounts = mapOf("p_mom" to 3, "p_dad" to 2)
        )
        val childLeo = FaceClusteringEngine.ClusterCandidate(
            personId = "p_child_leo",
            centroid = childLeoVec,
            sampleCount = 6,
            isNamed = true,
            photoIds = setOf("c1", "c2", "c3", "c4", "c5", "c6"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = yr2023,
            maxPhotoEpochMs = yr2023 + 120L * 24L * 60L * 60L * 1000L,
            companionAdultCounts = mapOf("p_mom" to 4, "p_dad" to 3)
        )

        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(childLeo, babyLeo))
        assertEquals(1, suggestions.size)
        assertEquals(FaceClusteringEngine.MergeSuggestionReason.AGE_PROGRESSION_BRIDGE, suggestions[0].reason)
        assertEquals("p_child_leo", suggestions[0].targetPersonId)
        assertEquals("p_baby_leo", suggestions[0].sourcePersonId)

        // Ranking candidates for Adult Alex's "Link baby / earlier photos" picker:
        val adultAlex = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alex",
            centroid = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f)),
            sampleCount = 20,
            isNamed = true,
            photoIds = setOf("a1", "a2", "p_family_dinner"),
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = yr2023,
            maxPhotoEpochMs = yr2025,
            companionAdultCounts = mapOf("p_mom" to 5, "p_dad" to 4)
        )
        val oldBabyAlex = FaceClusteringEngine.ClusterCandidate(
            personId = "p_old_baby_alex",
            centroid = FaceClusteringEngine.l2Normalize(floatArrayOf(0.2f, 0.2f, 0.95f, 0f)),
            sampleCount = 5,
            isNamed = false,
            photoIds = setOf("old1", "old2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = yr2004,
            maxPhotoEpochMs = yr2004 + yrMs,
            companionAdultCounts = mapOf("p_mom" to 3, "p_dad" to 2)
        )
        val momSamePhoto = FaceClusteringEngine.ClusterCandidate(
            personId = "p_mom",
            centroid = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f)),
            sampleCount = 30,
            isNamed = true,
            photoIds = setOf("p_family_dinner", "m2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = yr2004,
            maxPhotoEpochMs = yr2025
        )
        val randomCoworker = FaceClusteringEngine.ClusterCandidate(
            personId = "p_coworker",
            centroid = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 0f, 1f)),
            sampleCount = 8,
            isNamed = true,
            photoIds = setOf("w1", "w2"),
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = yr2025,
            maxPhotoEpochMs = yr2025
        )
        val familyDog = FaceClusteringEngine.ClusterCandidate(
            personId = "p_dog",
            centroid = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f)),
            sampleCount = 8,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            photoIds = setOf("d1")
        )

        val ranked = FaceClusteringEngine.rankLinkableEarlierCandidates(
            target = adultAlex,
            otherClusters = listOf(randomCoworker, momSamePhoto, familyDog, oldBabyAlex)
        )
        assertEquals(listOf("p_old_baby_alex", "p_coworker"), ranked.map { it.personId })
        assertTrue(ranked[0].isEarlierEra)
        assertTrue(ranked[0].isYouthCluster)
        assertEquals(2, ranked[0].sharedFamilyCount)
    }

    @Test
    fun faceCropLuminanceStabilizationAndYearSpanFormatting_normalizeDarkScansWithoutAlteringNormalLighting() {
        fun packRgb(r: Int, g: Int, b: Int): Int =
            (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

        // 1. Well-exposed portrait spanning 20..235 -> zero-allocation passthrough
        val wellLit = IntArray(100) { i ->
            val v = 20 + (i * 215) / 99
            packRgb(v, v, v)
        }
        val unchanged = FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(wellLit)
        assertTrue("Well-exposed crop must pass through untouched", unchanged === wellLit)

        // 2. Dim, low-contrast scanned baby photo spanning 20..85 -> brightened & contrast-expanded
        val dimOldScan = IntArray(100) { i ->
            val v = 20 + (i * 65) / 99
            packRgb(v, v, v)
        }
        val stabilized = FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(dimOldScan)
        val oldBrightest = dimOldScan.maxOf { (it shr 16) and 0xFF }
        val newBrightest = stabilized.maxOf { (it shr 16) and 0xFF }
        assertTrue(
            "Expected dim scan brightest channel to increase significantly (was $oldBrightest, now $newBrightest)",
            newBrightest > oldBrightest + 40
        )
        assertEquals(0xFF, (stabilized[50] ushr 24) and 0xFF)

        // 3. PersonSummary.formatYearSpan
        val jul2004 = 1_088_640_000_000L
        val jul2025 = 1_751_328_000_000L
        assertNull(PersonSummary.formatYearSpan(0L, 0L))
        assertEquals("2004", PersonSummary.formatYearSpan(jul2004, jul2004 + 86_400_000L))
        assertEquals("2004–2025", PersonSummary.formatYearSpan(jul2004, jul2025))
    }

    @Test
    fun petRecognition_detectsRabbitsHamstersGuineaPigsAndParrotsWhileBlockingWildRodentsAndWildBirds() {
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        // 1. Domestic Rabbit / Bunny (wood rabbit 330 + Angora 332) -> RABBIT
        val bunnyProbs = probsOf(330 to 0.44f, 332 to 0.34f)
        val bunnyDet = PetRecognitionEngine.detectDomesticPet(
            probs = bunnyProbs,
            analysis = AnimalTaxonomy.analyze(bunnyProbs),
            mlKitLabels = listOf("Rabbit" to 0.88f, "Pet" to 0.72f)
        )
        assertEquals(PetRecognitionEngine.PetSpecies.RABBIT, bunnyDet?.species)

        // 2. Hamster (333) -> SMALL_PET & Guinea pig (338) -> dedicated GUINEA_PIG ("Guinea Pig")
        val hamsterProbs = probsOf(333 to 0.74f)
        assertEquals(
            PetRecognitionEngine.PetSpecies.SMALL_PET,
            PetRecognitionEngine.detectDomesticPet(
                probs = hamsterProbs,
                analysis = AnimalTaxonomy.analyze(hamsterProbs),
                mlKitLabels = listOf("Hamster" to 0.85f, "Pet" to 0.70f)
            )?.species
        )
        val guineaPigProbs = probsOf(338 to 0.72f)
        assertEquals(
            PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            PetRecognitionEngine.detectDomesticPet(
                probs = guineaPigProbs,
                analysis = AnimalTaxonomy.analyze(guineaPigProbs),
                mlKitLabels = listOf("Guinea pig" to 0.82f)
            )?.species
        )

        // 3. Wild rodents (fox squirrel 335, beaver 337, porcupine 334) -> STRICTLY REJECTED!
        for (wildIdx in listOf(334, 335, 336, 337)) {
            val wildProbs = probsOf(wildIdx to 0.86f)
            assertNull(
                "Wild rodent class $wildIdx must never be grouped as a pet",
                PetRecognitionEngine.detectDomesticPet(wildProbs, AnimalTaxonomy.analyze(wildProbs))
            )
        }

        // 4. Pet Parrot (macaw 88 / African grey 87) -> BIRD, while wild outdoor birds (bald eagle 22, flamingo 130) -> REJECTED!
        val macawProbs = probsOf(88 to 0.78f, 89 to 0.08f)
        assertEquals(
            PetRecognitionEngine.PetSpecies.BIRD,
            PetRecognitionEngine.detectDomesticPet(
                probs = macawProbs,
                analysis = AnimalTaxonomy.analyze(macawProbs),
                mlKitLabels = listOf("Parrot" to 0.90f, "Bird" to 0.92f)
            )?.species
        )
        val eagleProbs = probsOf(22 to 0.85f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(eagleProbs, AnimalTaxonomy.analyze(eagleProbs), listOf("Bird" to 0.92f))
        )
        val flamingoProbs = probsOf(130 to 0.88f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(flamingoProbs, AnimalTaxonomy.analyze(flamingoProbs), listOf("Bird" to 0.90f))
        )
    }

    @Test
    fun petSpatialCoatReId_separatesTwoBunniesAndTuxedoVsBlackCatWhileMatchingSamePet() {
        fun pack(r: Int, g: Int, b: Int): Int =
            (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

        fun bandedPixels(topRgb: Triple<Int, Int, Int>, midRgb: Triple<Int, Int, Int>, botRgb: Triple<Int, Int, Int>, size: Int = 64): IntArray {
            return IntArray(size * size) { idx ->
                val y = idx / size
                val fy = y.toFloat() / size
                val (r, g, b) = when {
                    fy < 0.37f -> topRgb
                    fy < 0.66f -> midRgb
                    else -> botRgb
                }
                pack(r, g, b)
            }
        }
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        val rabbitProbs = probsOf(330 to 0.55f, 332 to 0.28f)
        val brownEarBunnyA = bandedPixels(Triple(115, 72, 42), Triple(240, 238, 234), Triple(242, 240, 236))
        val brownEarBunnyB = bandedPixels(Triple(108, 66, 38), Triple(232, 230, 224), Triple(235, 232, 228))
        val solidWhiteBunny = bandedPixels(Triple(244, 242, 240), Triple(242, 240, 238), Triple(240, 238, 236))

        val embBunnyA = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.RABBIT,
            rabbitProbs,
            PetRecognitionEngine.computeCoatColorDescriptor(brownEarBunnyA, 64, 64),
            PetRecognitionEngine.computeSpatialCoatDescriptor(brownEarBunnyA, 64, 64)
        )
        val embBunnyB = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.RABBIT,
            rabbitProbs,
            PetRecognitionEngine.computeCoatColorDescriptor(brownEarBunnyB, 64, 64),
            PetRecognitionEngine.computeSpatialCoatDescriptor(brownEarBunnyB, 64, 64)
        )
        val embSolidWhite = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.RABBIT,
            rabbitProbs,
            PetRecognitionEngine.computeCoatColorDescriptor(solidWhiteBunny, 64, 64),
            PetRecognitionEngine.computeSpatialCoatDescriptor(solidWhiteBunny, 64, 64)
        )

        val sameBunnySim = FaceClusteringEngine.cosineSimilarity(embBunnyA, embBunnyB)
        val diffBunnySim = FaceClusteringEngine.cosineSimilarity(embBunnyA, embSolidWhite)
        assertEquals(PetRecognitionEngine.PET_EMBEDDING_DIM, embBunnyA.size)
        assertTrue("Same brown-eared bunny across lighting should match ($sameBunnySim)", sameBunnySim >= PetRecognitionEngine.PET_SINGLETON_MATCH_THRESHOLD)
        assertTrue("Brown-eared bunny vs solid white bunny should stay separate ($diffBunnySim)", diffBunnySim < PetRecognitionEngine.PET_CLUSTER_MATCH_THRESHOLD)

        // Tuxedo cat (black head + white chest) vs solid black cat -> separated cleanly by spatial zones!
        val catProbs = probsOf(281 to 0.62f, 285 to 0.18f)
        val tuxedoPixels = bandedPixels(Triple(24, 24, 28), Triple(34, 34, 38), Triple(242, 242, 244))
        val solidBlackPixels = bandedPixels(Triple(22, 22, 26), Triple(24, 24, 28), Triple(20, 20, 24))
        val embTuxedo = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.CAT,
            catProbs,
            PetRecognitionEngine.computeCoatColorDescriptor(tuxedoPixels, 64, 64),
            PetRecognitionEngine.computeSpatialCoatDescriptor(tuxedoPixels, 64, 64)
        )
        val embBlack = PetRecognitionEngine.buildPetEmbedding(
            PetRecognitionEngine.PetSpecies.CAT,
            catProbs,
            PetRecognitionEngine.computeCoatColorDescriptor(solidBlackPixels, 64, 64),
            PetRecognitionEngine.computeSpatialCoatDescriptor(solidBlackPixels, 64, 64)
        )
        val tuxedoVsBlack = FaceClusteringEngine.cosineSimilarity(embTuxedo, embBlack)
        assertTrue("Tuxedo cat and solid black cat must not merge ($tuxedoVsBlack)", tuxedoVsBlack < PetRecognitionEngine.PET_CLUSTER_MATCH_THRESHOLD)
    }

    @Test
    fun multiPetLocalizationNmsContextAndOneToOneAssignment_handleMultiplePetsCleanly() {
        val minMs = 60L * 1000L
        val t0 = 1_735_689_600_000L

        // 1. Trigger gate: skips pure landscape/food, triggers on person holding a small bunny (animalMass = 0.08)
        assertFalse(PetRecognitionEngine.shouldRunMultiPetLocalization(null, listOf("Food" to 0.92f, "Pizza" to 0.85f)))
        assertTrue(PetRecognitionEngine.shouldRunMultiPetLocalization(null, listOf("Rabbit" to 0.62f, "Person" to 0.91f), humanFaceCount = 1))
        assertFalse(PetRecognitionEngine.shouldRunMultiPetLocalization(null, listOf("Lion" to 0.88f, "Safari" to 0.80f)))

        // 2. Candidate region generator drops pure human face boxes & preserves two distinct pet object boxes
        val humanFace = PersonMemoryEngine.FaceBox(0.35f, 0.10f, 0.55f, 0.35f)
        val bunnyBox1 = PersonMemoryEngine.FaceBox(0.08f, 0.45f, 0.42f, 0.88f)
        val bunnyBox2 = PersonMemoryEngine.FaceBox(0.56f, 0.46f, 0.92f, 0.90f)
        val regions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 1280,
            imageHeight = 960,
            mlKitObjectBoxes = listOf(humanFace, bunnyBox1, bunnyBox2),
            humanFaceBoxes = listOf(humanFace)
        )
        assertTrue("Both tight bunny object boxes must be kept", regions.count { it.fromObjectDetector } == 2)
        assertFalse("Pure human face box must be filtered out", regions.any { PersonMemoryEngine.computeIoU(it.box, humanFace) > 0.5f })

        // 3. NMS deduplicates overlapping duplicate of Bunny 1 while keeping Bunny 2 & Cat sitting beside them!
        data class PetDet(val id: String, val box: PersonMemoryEngine.FaceBox, val sp: PetRecognitionEngine.PetSpecies, val score: Float)
        val deduped = PetRecognitionEngine.deduplicatePetDetections(
            items = listOf(
                PetDet("b1_obj", bunnyBox1, PetRecognitionEngine.PetSpecies.RABBIT, 0.92f),
                PetDet("b1_tile", PersonMemoryEngine.FaceBox(0.02f, 0.40f, 0.48f, 0.92f), PetRecognitionEngine.PetSpecies.RABBIT, 0.78f),
                PetDet("b2_obj", bunnyBox2, PetRecognitionEngine.PetSpecies.RABBIT, 0.89f)
            ),
            boxOf = { it.box },
            speciesOf = { it.sp },
            scoreOf = { it.score }
        )
        assertEquals(setOf("b1_obj", "b2_obj"), deduped.map { it.id }.toSet())

        // 4. Optimal 1-to-1 multi-pet assignment + multi-prototype + burst/owner context boost
        fun petVec(x: Float, y: Float, z: Float = 0f): FloatArray {
            val arr = FloatArray(PetRecognitionEngine.PET_EMBEDDING_DIM)
            arr[0] = x; arr[1] = y; arr[2] = z
            return FaceClusteringEngine.l2Normalize(arr)
        }

        val bunny1Vec = petVec(1f, 0f)
        val bunny2Vec = petVec(0f, 1f)
        val bunny1Cluster = FaceClusteringEngine.ClusterCandidate(
            personId = "pet_bunny_1",
            centroid = bunny1Vec,
            sampleCount = 4,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_RABBIT,
            companionAdultCounts = mapOf("p_owner" to 3),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(t0, "alb_home", "Utrecht")),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(bunny1Vec, minEpochMs = t0, maxEpochMs = t0, sampleCount = 4))
        )
        val bunny2Cluster = FaceClusteringEngine.ClusterCandidate(
            personId = "pet_bunny_2",
            centroid = bunny2Vec,
            sampleCount = 4,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_RABBIT,
            companionAdultCounts = mapOf("p_owner" to 3),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(t0, "alb_home", "Utrecht")),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(bunny2Vec, minEpochMs = t0, maxEpochMs = t0, sampleCount = 4))
        )

        // Bunny 1 in dim side-angle (rawSim = 0.72 < 0.76 bar, above 0.68 visual floor) gets burst+owner boost (+0.055 -> 0.775 >= 0.76)!
        val dimBunny1 = petVec(0.72f, 0.05f, 0.692f)
        val sharpBunny2 = petVec(0.05f, 0.96f, 0.275f)
        val ctx = FaceClusteringEngine.PhotoMatchContext(t0 + 4 * minMs, "alb_home", "Utrecht", setOf("p_owner"))

        val assigned = PetRecognitionEngine.assignPhotoPetsToClusters(
            pets = listOf(
                PetRecognitionEngine.PhotoPetForAssignment(0, PetRecognitionEngine.PetSpecies.RABBIT, dimBunny1, 0.65f, ctx),
                PetRecognitionEngine.PhotoPetForAssignment(1, PetRecognitionEngine.PetSpecies.RABBIT, sharpBunny2, 0.90f, ctx)
            ),
            candidates = listOf(bunny1Cluster, bunny2Cluster)
        )
        assertEquals("pet_bunny_1", assigned[0]?.personId)
        assertEquals("pet_bunny_2", assigned[1]?.personId)

        // Two nearly identical bunnies sharing owner + burst: ambiguous query (rawSim ~0.80 vs ~0.78) must be BLOCKED!
        val twinBunnyB = bunny1Cluster.copy(
            personId = "pet_bunny_twin",
            centroid = petVec(0.90f, 0.436f),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(petVec(0.90f, 0.436f), minEpochMs = t0, maxEpochMs = t0, sampleCount = 4))
        )
        val ambiguousBunny = petVec(0.80f, 0.16f, 0.578f)
        assertNull(
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.RABBIT,
                embedding = ambiguousBunny,
                candidates = listOf(bunny1Cluster, twinBunnyB),
                context = ctx
            )
        )
    }

    @Test
    fun adultBurstContextSideProfileRecoveryAndVideoKeyframePlanner_boostRecallSafely() {
        val minMs = 60L * 1000L
        val t0 = 1_735_689_600_000L
        val alexVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val alexSunglassesVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.56f, 0.828f, 0f, 0f)) // rawSim 0.56 (< 0.58 adult bar, >= 0.52 floor)
        val alexCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alex",
            centroid = alexVec,
            sampleCount = 6,
            isNamed = true,
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(t0, "cam", "Amsterdam"))
        )

        // 1. Adult 5-minute burst bridges sunglasses candid (0.56 + 0.035 = 0.595 >= 0.58), while 30 minutes later stays blocked!
        val burstMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = alexSunglassesVec,
            candidates = listOf(alexCluster),
            photoEpochMs = t0 + 2 * minMs,
            context = FaceClusteringEngine.PhotoMatchContext(t0 + 2 * minMs, "cam", "Amsterdam")
        )
        assertEquals("p_alex", burstMatch?.personId)
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = alexSunglassesVec,
                candidates = listOf(alexCluster),
                photoEpochMs = t0 + 30 * minMs,
                context = FaceClusteringEngine.PhotoMatchContext(t0 + 30 * minMs, "cam", "Amsterdam")
            )
        )

        // 2. 3/4 side-profile recovery gate accepts 46° turn, rejects 60° turn, and ONLY attaches to established (2+) clusters!
        assertTrue(
            FaceClusteringEngine.isSideProfileRecoveryValid(
                bboxLeft = 200f, bboxTop = 200f, bboxRight = 320f, bboxBottom = 340f,
                imageWidthPx = 1000f, eulerY = 46f, eulerX = 6f,
                eyeA = FaceClusteringEngine.Point2D(240f, 250f),
                eyeB = FaceClusteringEngine.Point2D(280f, 250f),
                nose = FaceClusteringEngine.Point2D(272f, 282f),
                mouth = FaceClusteringEngine.Point2D(268f, 308f)
            )
        )
        assertFalse(
            FaceClusteringEngine.isSideProfileRecoveryValid(
                bboxLeft = 200f, bboxTop = 200f, bboxRight = 320f, bboxBottom = 340f,
                imageWidthPx = 1000f, eulerY = 60f, eulerX = 6f,
                eyeA = FaceClusteringEngine.Point2D(240f, 250f),
                eyeB = FaceClusteringEngine.Point2D(280f, 250f),
                nose = FaceClusteringEngine.Point2D(272f, 282f),
                mouth = FaceClusteringEngine.Point2D(268f, 308f)
            )
        )
        val sideProfileVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.72f, 0.694f, 0f, 0f))
        assertEquals(
            "p_alex",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = sideProfileVec,
                candidates = listOf(alexCluster),
                isSideProfileOnly = true
            )?.personId
        )
        val singletonCluster = alexCluster.copy(personId = "p_single", sampleCount = 1)
        assertNull(
            "Side-profile recovery must never attach to unestablished 1-photo singleton clusters",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = sideProfileVec,
                candidates = listOf(singletonCluster),
                isSideProfileOnly = true
            )
        )

        // 3. Multi-frame video timestamp planner scales cleanly with clip duration
        assertEquals(1, FaceClusteringEngine.computeVideoSampleTimesUs(1_200L).size)
        assertEquals(3, FaceClusteringEngine.computeVideoSampleTimesUs(6_000L).size)
        val longClipFrames = FaceClusteringEngine.computeVideoSampleTimesUs(20_000L)
        assertEquals(4, longClipFrames.size)
        assertTrue(longClipFrames.first() < longClipFrames.last())
    }

    @Test
    fun foregroundSalience_filtersTinyAndBlurredBackgroundStrangersWhilePreservingGroupPhotos() {
        // 1. Portrait with main foreground subject (18% width, sharp) + tiny background tourist (3.8% width)
        //    + portrait-mode bokeh bystander (6.2% width, very blurry)
        val portraitSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = PersonMemoryEngine.FaceBox(0.32f, 0.18f, 0.50f, 0.42f),
                    sharpnessScore = 54f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1,
                    box = PersonMemoryEngine.FaceBox(0.78f, 0.34f, 0.818f, 0.39f),
                    sharpnessScore = 40f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2,
                    box = PersonMemoryEngine.FaceBox(0.10f, 0.30f, 0.162f, 0.39f),
                    sharpnessScore = 9f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, portraitSalience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, portraitSalience[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, portraitSalience[2])

        // 2. Genuine 5-person group photo at uniform distance (6%..8.2% widths, sharp) -> ALL stay primary!
        val groupInputs = listOf(0.08f, 0.24f, 0.42f, 0.60f, 0.78f).mapIndexed { i, x ->
            val w = 0.064f + (i % 2) * 0.014f
            FaceClusteringEngine.FaceSalienceInput(
                index = i,
                box = PersonMemoryEngine.FaceBox(x, 0.28f, x + w, 0.40f),
                sharpnessScore = 36f
            )
        }
        val groupSalience = FaceClusteringEngine.classifyFaceSalience(groupInputs)
        assertTrue(groupSalience.values.all { it == FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT })

        // 3. Background passerby attaches ONLY to an established/named person at high similarity,
        //    never to a 1-photo tentative cluster or weak match.
        val momVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val momCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_mom",
            centroid = momVec,
            sampleCount = 6,
            isNamed = true
        )
        val strangerCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_stranger",
            centroid = momVec,
            sampleCount = 1,
            isNamed = false
        )
        val bgStrongVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.75f, 0.66f, 0f, 0f)) // ~0.75 cosine
        val bgWeakVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.60f, 0.80f, 0f, 0f)) // 0.60 cosine
        assertEquals(
            "p_mom",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = bgStrongVec,
                candidates = listOf(momCluster),
                isBackgroundPasserby = true
            )?.personId
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = bgWeakVec,
                candidates = listOf(momCluster),
                isBackgroundPasserby = true
            )
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = bgStrongVec,
                candidates = listOf(strangerCluster),
                isBackgroundPasserby = true
            )
        )
    }

    @Test
    fun foregroundGate_keepsLargeMainSubjectWithMissingMouthOrClassificationAndRanksCandidates() {
        // Large foreground subject (180px on 1280px photo = 14% width) wearing sunglasses
        // (hasClassification = false) and holding a coffee cup over mouth (mouth = null) MUST PASS!
        assertTrue(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 420f,
                bboxTop = 180f,
                bboxRight = 600f,
                bboxBottom = 400f,
                imageWidthPx = 1280f,
                eulerY = 12f,
                eulerX = 4f,
                eyeA = FaceClusteringEngine.Point2D(472f, 255f),
                eyeB = FaceClusteringEngine.Point2D(548f, 255f),
                nose = FaceClusteringEngine.Point2D(510f, 308f),
                mouth = null,
                hasClassification = false,
                minFacePx = 44f,
                isGroupPhoto = false,
                allowPartialForegroundLandmarks = true
            )
        )

        // Even with partial landmarks enabled for foreground, small non-group faces missing mouth or
        // classification must STILL be rejected to avoid noise
        assertFalse(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 100f,
                bboxTop = 100f,
                bboxRight = 154f,
                bboxBottom = 166f,
                imageWidthPx = 1280f,
                eulerY = 4f,
                eulerX = 2f,
                eyeA = FaceClusteringEngine.Point2D(115f, 122f),
                eyeB = FaceClusteringEngine.Point2D(139f, 122f),
                nose = FaceClusteringEngine.Point2D(127f, 138f),
                mouth = null,
                hasClassification = false,
                minFacePx = 44f,
                isGroupPhoto = false,
                allowPartialForegroundLandmarks = true
            )
        )

        // Center portrait rescue tile ensures a centered main subject is never split by 2x2 seams
        val tilesWithoutCenter = FaceClusteringEngine.computeGroupTileRegions(1600, 1200, 1, hasSmallFaces = true)
        val tilesWithCenter = FaceClusteringEngine.computeGroupTileRegions(
            1600, 1200, 1, hasSmallFaces = true, includeCenterPortraitTile = true
        )
        assertEquals(tilesWithoutCenter.size + 1, tilesWithCenter.size)
        val centerTile = tilesWithCenter.last()
        assertTrue(centerTile.left < 800 && centerTile.right > 800)
        assertTrue(centerTile.top < 600 && centerTile.bottom > 600)

        // Interactive candidate ranking sorts by highest prototype/centroid similarity
        val query = FaceClusteringEngine.l2Normalize(floatArrayOf(0.95f, 0.31f, 0f, 0f))
        val c1 = FaceClusteringEngine.ClusterCandidate("p_a", FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f)), 4, true)
        val c2 = FaceClusteringEngine.ClusterCandidate("p_b", FaceClusteringEngine.l2Normalize(floatArrayOf(0.96f, 0.28f, 0f, 0f)), 4, true)
        val c3 = FaceClusteringEngine.ClusterCandidate("p_c", FaceClusteringEngine.l2Normalize(floatArrayOf(0.70f, 0.71f, 0f, 0f)), 4, true)
        val ranked = FaceClusteringEngine.rankCandidateClustersForFace(query, listOf(c1, c2, c3), limit = 3)
        assertEquals(listOf("p_b", "p_c", "p_a"), ranked.map { it.personId })
        assertTrue(ranked[0].similarity > 0.99f)
    }

    @Test
    fun blurryAndLowResBackgroundGate_dropsUnreadableSmudgesWhileKeepingSharpGroupAndMainFaces() {
        // 1. Heavily blurred bokeh background face (even medium size) -> DROPPED
        assertTrue(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 80f, faceHeightPx = 92f, imageWidthPx = 1280f,
                sharpnessScore = 4.8f, contrastScore = 24f, isGroupPhoto = false
            )
        )
        // 2. Low-res soft distant background face in group scene -> DROPPED
        assertTrue(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 42f, faceHeightPx = 46f, imageWidthPx = 1280f,
                sharpnessScore = 9.5f, contrastScore = 22f, isGroupPhoto = true
            )
        )
        // 3. Washed-out barely visible ghost face (ultra-low contrast) -> DROPPED
        assertTrue(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 64f, faceHeightPx = 74f, imageWidthPx = 1280f,
                sharpnessScore = 13.0f, contrastScore = 9.5f, isGroupPhoto = true
            )
        )
        // 4. Tiny speck (< 3.2% width) without crisp sharpness -> DROPPED
        assertTrue(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 38f, faceHeightPx = 42f, imageWidthPx = 1400f,
                sharpnessScore = 14.0f, contrastScore = 24f, isGroupPhoto = true
            )
        )
        // 5. Crisp in-focus group-photo member (52px, sharp & well-contrasted) -> KEPT
        assertFalse(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 56f, faceHeightPx = 64f, imageWidthPx = 1280f,
                sharpnessScore = 24.0f, contrastScore = 36f, isGroupPhoto = true
            )
        )
        // 6. Main foreground portrait -> KEPT
        assertFalse(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 220f, faceHeightPx = 250f, imageWidthPx = 1280f,
                sharpnessScore = 28.0f, contrastScore = 42f, isGroupPhoto = false
            )
        )
    }

    @Test
    fun cosplayerNextToGiantPlushAndPoster_isKeptWhileRealPlushOrToyStillVetoed() {
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        // Giant inflatable Totoro fills whole photo -> high wholePhoto.fakeFaceMass (balloon 417 + teddy 850)
        val giantTotoroWhole = AnimalTaxonomy.analyze(probsOf(417 to 0.35f, 850 to 0.28f))
        // Real cosplayer face crop: ML Kit confirms real human face, crop itself has no toy/animal mass
        val cosplayerCrop = AnimalTaxonomy.analyze(probsOf(614 to 0.25f /* kimono */, 903 to 0.10f /* wig */))
        assertFalse(
            "Real person posing next to a giant plush/balloon must NEVER be vetoed",
            AnimalTaxonomy.isNonHumanFace(
                crop = cosplayerCrop,
                wholePhoto = giantTotoroWhole,
                mlKitHumanConfidence = 0.82f,
                hasMlKitCropLabels = true
            )
        )
        assertFalse(
            "Confirmed human cosplayer in front of a printed banner/poster must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Face" to 0.88f, "Person" to 0.80f, "Poster" to 0.54f),
                cropImageNetLabels = listOf("comic book" to 0.32f, "kimono" to 0.24f),
                wholePhotoMlKitLabels = listOf("Toy" to 0.80f, "Balloon" to 0.72f, "Plush" to 0.68f)
            )
        )

        // Meanwhile, the giant Totoro plush face itself MUST still be vetoed!
        val totoroFaceCrop = AnimalTaxonomy.analyze(probsOf(850 to 0.42f, 417 to 0.22f))
        assertTrue(
            AnimalTaxonomy.isNonHumanFace(
                crop = totoroFaceCrop,
                wholePhoto = giantTotoroWhole,
                mlKitHumanConfidence = 0.10f,
                hasMlKitCropLabels = true
            )
        )
        assertTrue(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Plush" to 0.82f, "Toy" to 0.75f),
                cropImageNetLabels = listOf("teddy" to 0.45f),
                wholePhotoMlKitLabels = listOf("Toy" to 0.80f, "Balloon" to 0.72f)
            )
        )
    }

    @Test
    fun blazeFaceFullRangeDecoder_decodesAnchorsLetterboxWeightedNmsAndPoseAccurately() {
        // 1. Anchor generator matches MediaPipe's exact 48x48 = 2304 SSD grid
        val anchors = BlazeFaceFullRangeDecoder.generateAnchorCenters()
        assertEquals(BlazeFaceFullRangeDecoder.NUM_ANCHORS * 2, anchors.size)
        assertEquals(0.5f / 48f, anchors[0], 1e-5f)
        assertEquals(0.5f / 48f, anchors[1], 1e-5f)
        assertEquals(47.5f / 48f, anchors[anchors.size - 2], 1e-5f)
        assertEquals(47.5f / 48f, anchors[anchors.size - 1], 1e-5f)

        // 2. Portrait photo (768x1024) letterbox pads left/right symmetrically and fills full 192 height
        val portraitLb = BlazeFaceFullRangeDecoder.computeLetterbox(768, 1024)
        assertEquals(192f, portraitLb.drawHeight, 0.01f)
        assertEquals(144f, portraitLb.drawWidth, 0.01f)
        assertEquals(24f, portraitLb.drawLeft, 0.01f)
        assertEquals(0f, portraitLb.drawTop, 0.01f)

        // 3. Synthetic full-range face detection at grid cell (24, 24) + overlapping duplicate -> weighted NMS collapses to 1 crisp face
        val regressors = Array(BlazeFaceFullRangeDecoder.NUM_ANCHORS) { FloatArray(BlazeFaceFullRangeDecoder.NUM_COORDS) }
        val scores = Array(BlazeFaceFullRangeDecoder.NUM_ANCHORS) { floatArrayOf(-12f) }
        val idxA = 24 * 48 + 24
        val idxB = 24 * 48 + 25 // adjacent overlapping cell
        scores[idxA][0] = 3.2f // sigmoid ~ 0.96
        regressors[idxA] = floatArrayOf(
            0f, 0f, 36f, 36f,      // box centered at anchor, 36px in 192-space
            -7f, -4f,              // right eye (viewer left)
            7f, -4f,               // left eye (viewer right)
            0f, 2f,                // nose centered -> ~0° yaw
            0f, 9f,                // mouth
            -14f, 0f,              // right ear
            14f, 0f                // left ear
        )
        scores[idxB][0] = 2.1f // sigmoid ~ 0.89, overlapping box
        regressors[idxB] = floatArrayOf(
            -4f, 0f, 36f, 36f,
            -11f, -4f,
            3f, -4f,
            -4f, 2f,
            -4f, 9f,
            -18f, 0f,
            10f, 0f
        )

        val decoded = BlazeFaceFullRangeDecoder.decodeDetections(
            regressors = regressors,
            scores = scores,
            sourceWidth = 768,
            sourceHeight = 1024,
            minScore = 0.62f
        )
        assertEquals("Weighted NMS must merge adjacent overlapping detections of the same face", 1, decoded.size)
        val face = decoded[0]
        assertTrue("Confidence should be > 0.9", face.score > 0.9f)
        assertTrue("Unprojected center should sit near center of 768x1024 photo", ((face.left + face.right) * 0.5f) in 360f..420f)
        assertTrue("Unprojected vertical center should sit near 512", ((face.top + face.bottom) * 0.5f) in 495f..545f)
        assertTrue("Frontal symmetric keypoints should yield near-0° yaw", kotlin.math.abs(face.estimatedEulerY) < 8f)
        assertTrue("Level eyes should yield near-0° roll", kotlin.math.abs(face.estimatedEulerZ) < 5f)
    }

    @Test
    fun appearanceDiverseSubPrototypes_keepCrispCosplayAndGlassesTemplatesUpTo8Slots() {
        val now = 1_751_328_000_000L
        val everyday = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        // Cosplay look: same era, cosine ~ 0.64 (< 0.72 merge bar) -> MUST open its own crisp sub-prototype!
        val cosplay = FaceClusteringEngine.l2Normalize(floatArrayOf(0.64f, 0.768f, 0f, 0f))
        val sunglasses = FaceClusteringEngine.l2Normalize(floatArrayOf(0.63f, 0f, 0.776f, 0f))

        var bank = listOf(
            FaceClusteringEngine.FacePrototype(everyday, FaceClusteringEngine.FaceAgeBand.STANDARD, now, now, 10)
        )
        bank = FaceClusteringEngine.updatePrototypeBank(bank, cosplay, FaceClusteringEngine.FaceAgeBand.STANDARD, now + 3_600_000L)
        bank = FaceClusteringEngine.updatePrototypeBank(bank, sunglasses, FaceClusteringEngine.FaceAgeBand.STANDARD, now + 7_200_000L)

        assertEquals(32, FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON)
        assertEquals("Distinct everyday, cosplay, and sunglasses looks should stay crisp separate sub-prototypes", 3, bank.size)
        assertTrue(bank.any { FaceClusteringEngine.cosineSimilarity(it.embedding, everyday) > 0.99f })
        assertTrue(bank.any { FaceClusteringEngine.cosineSimilarity(it.embedding, cosplay) > 0.99f })
        assertTrue(bank.any { FaceClusteringEngine.cosineSimilarity(it.embedding, sunglasses) > 0.99f })

        // Rebuilding bank from mixed everyday + cosplay seeds must preserve crisp prototypes for BOTH looks
        val mixedSeeds = buildList {
            repeat(6) {
                add(FaceClusteringEngine.FacePrototypeSeed(everyday, FaceClusteringEngine.FaceAgeBand.STANDARD, now, 0.85f))
            }
            repeat(3) {
                add(FaceClusteringEngine.FacePrototypeSeed(cosplay, FaceClusteringEngine.FaceAgeBand.STANDARD, now + 10_000L, 0.82f))
            }
        }
        val rebuilt = FaceClusteringEngine.buildPrototypeBankFromFaces(mixedSeeds, maxPrototypes = 4)
        assertTrue(rebuilt.any { FaceClusteringEngine.cosineSimilarity(it.embedding, everyday) > 0.98f })
        assertTrue(rebuilt.any { FaceClusteringEngine.cosineSimilarity(it.embedding, cosplay) > 0.98f })
    }

    @Test
    fun prototypeGraphConsolidationAndOutlierPruning_reuniteDiverseSplitsAndEjectDriftedOutliersSafely() {
        val everyday = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val cosplay = FaceClusteringEngine.l2Normalize(floatArrayOf(0.55f, 0.835f, 0f, 0f))
        val cosplaySplit = FaceClusteringEngine.l2Normalize(floatArrayOf(0.58f, 0.814f, 0f, 0f)) // ~0.999 to cosplay proto, 0.58 to everyday centroid!

        // 1. Prototype-aware auto-consolidation reunites an unnamed cosplay split with the main person who has a cosplay sub-prototype
        val mainCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_main",
            centroid = everyday,
            sampleCount = 12,
            isNamed = true,
            photoIds = setOf("a1", "a2"),
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(everyday, FaceClusteringEngine.FaceAgeBand.STANDARD, 0L, 0L, 10),
                FaceClusteringEngine.FacePrototype(cosplay, FaceClusteringEngine.FaceAgeBand.STANDARD, 0L, 0L, 2)
            )
        )
        val splitCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_split",
            centroid = cosplaySplit,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("c1", "c2"),
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(cosplaySplit, FaceClusteringEngine.FaceAgeBand.STANDARD, 0L, 0L, 2)
            )
        )
        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(mainCluster, splitCluster))
        assertEquals(1, merges.size)
        assertEquals("p_main", merges[0].targetPersonId)
        assertEquals("p_split", merges[0].sourcePersonId)

        // 2. Self-healing outlier pruning ejects ONE drifted stranger while sparing 2-photo linked sub-eras!
        val stranger = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f))
        val clusterWithOutlier = listOf(
            "f1" to FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0.02f, 0f, 0f)),
            "f2" to FaceClusteringEngine.l2Normalize(floatArrayOf(0.99f, 0.10f, 0f, 0f)),
            "f3" to FaceClusteringEngine.l2Normalize(floatArrayOf(0.98f, -0.12f, 0f, 0f)),
            "f4" to FaceClusteringEngine.l2Normalize(floatArrayOf(0.99f, 0.05f, 0f, 0f)),
            "f5" to FaceClusteringEngine.l2Normalize(floatArrayOf(0.97f, -0.08f, 0f, 0f)),
            "f_stranger" to stranger
        )
        assertEquals(listOf("f_stranger"), FaceClusteringEngine.findOutlierFaceIds(clusterWithOutlier))

        // Linked 2-photo baby/cosplay subgroup protects each other via bestPeerSim -> 0 false ejections!
        val linkedBaby1 = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 0.99f, 0.14f))
        val linkedBaby2 = FaceClusteringEngine.l2Normalize(floatArrayOf(0f, 0f, 0.98f, -0.10f))
        val clusterWithLinkedEra = clusterWithOutlier.dropLast(1) + listOf("b1" to linkedBaby1, "b2" to linkedBaby2)
        assertTrue(
            "2+ photo linked sub-era must NEVER be falsely ejected as outliers",
            FaceClusteringEngine.findOutlierFaceIds(clusterWithLinkedEra).isEmpty()
        )
    }

    @Test
    fun outingTorsoClothingReId_recoversTurnedAwaySameOutingAndExpiresAfterOuting() {
        fun pack(r: Int, g: Int, b: Int): Int = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        fun outfitPatch(topRgb: Triple<Int, Int, Int>, botRgb: Triple<Int, Int, Int>): IntArray {
            val size = 32
            val px = IntArray(size * size)
            for (y in 0 until size) {
                val (r, g, b) = if (y < size / 2) topRgb else botRgb
                for (x in 0 until size) px[y * size + x] = pack(r, g, b)
            }
            return px
        }

        // Distinctive red/white cosplay outfit vs dark blue jacket
        val redWhiteCosplay = FaceClusteringEngine.computeTorsoClothingDescriptor(
            outfitPatch(Triple(235, 235, 235), Triple(210, 35, 40)), 32, 32
        )
        val sameCosplay = FaceClusteringEngine.computeTorsoClothingDescriptor(
            outfitPatch(Triple(225, 225, 228), Triple(198, 42, 46)), 32, 32
        )
        val blueJacket = FaceClusteringEngine.computeTorsoClothingDescriptor(
            outfitPatch(Triple(28, 55, 165), Triple(24, 48, 150)), 32, 32
        )
        assertEquals(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, redWhiteCosplay.size)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(redWhiteCosplay, sameCosplay) > 0.92f)
        assertTrue(FaceClusteringEngine.computeTorsoSimilarity(redWhiteCosplay, blueJacket) < 0.25f)

        val t0 = 1_751_328_000_000L
        val hrMs = 60L * 60L * 1000L
        val girlVec = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        // Turned-away convention candid: raw face sim 0.54 (< 0.58 adult bar, >= 0.50 torso floor)
        val candidVec = FaceClusteringEngine.l2Normalize(floatArrayOf(0.54f, 0.8416f, 0f, 0f))
        val cluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_cosplayer",
            centroid = girlVec,
            sampleCount = 5,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(t0, "comic_con", "Utrecht", torsoDescriptor = redWhiteCosplay)
            )
        )

        // 1. Same outfit 90 minutes later at the same event -> matches cleanly with rawVisualSimilarity preserved!
        val outingMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = candidVec,
            candidates = listOf(cluster),
            photoEpochMs = t0 + (1.5 * hrMs).toLong(),
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = t0 + (1.5 * hrMs).toLong(),
                albumId = "comic_con",
                city = "Utrecht",
                torsoDescriptor = sameCosplay
            )
        )
        assertEquals("p_cosplayer", outingMatch?.personId)
        assertTrue((outingMatch?.rawVisualSimilarity ?: 1f) < FaceClusteringEngine.CLUSTER_MATCH_THRESHOLD)

        // 2. Different outfit at the same event -> NO torso boost -> stays cleanly blocked!
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = candidVec,
                candidates = listOf(cluster),
                photoEpochMs = t0 + (1.5 * hrMs).toLong(),
                context = FaceClusteringEngine.PhotoMatchContext(
                    photoEpochMs = t0 + (1.5 * hrMs).toLong(),
                    albumId = "comic_con",
                    city = "Utrecht",
                    torsoDescriptor = blueJacket
                )
            )
        )

        // 3. Same outfit 3 days later -> outing window expired -> stays cleanly blocked!
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = candidVec,
                candidates = listOf(cluster),
                photoEpochMs = t0 + 72 * hrMs,
                context = FaceClusteringEngine.PhotoMatchContext(
                    photoEpochMs = t0 + 72 * hrMs,
                    albumId = "comic_con",
                    city = "Utrecht",
                    torsoDescriptor = sameCosplay
                )
            )
        )
    }

    @Test
    fun studioCoverAvatarScoring_prefersSharpFrontalOpenEyesOverLargerBlurryOrBlinkingFace() {
        val studioPortrait = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 220f,
            faceHeightPx = 240f,
            imageWidthPx = 1000f,
            eulerY = 4f,
            eulerX = 2f,
            leftEyeOpen = 0.94f,
            rightEyeOpen = 0.92f,
            smilingProb = 0.78f,
            sharpnessScore = 34f
        )
        val largerBlurryBlinking = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 380f,
            faceHeightPx = 410f,
            imageWidthPx = 1000f,
            eulerY = 20f,
            eulerX = 12f,
            leftEyeOpen = 0.12f,
            rightEyeOpen = 0.18f,
            smilingProb = 0.15f,
            sharpnessScore = 10f
        )
        assertTrue(
            "Studio sharp frontal open-eyes portrait ($studioPortrait) must decisively outrank larger blurry blinking shot ($largerBlurryBlinking)",
            studioPortrait > largerBlurryBlinking + 0.25f
        )
    }

    @Test
    fun fullBodyPortraitScanParity_acceptsSolo46PxFaceWithoutClassificationAndFusesNeuralConfidence() {
        // 1. Solo 768x1024 full-body portrait (cosplay/travel): 46px face (~6% width), all 4 landmarks
        //    present, ML Kit omitted eye-open/smile classification -> MUST PASS Gate 1!
        assertTrue(
            "Solo full-body 46px face with all 4 clean landmarks must pass Gate 1 even without classification",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 220f,
                bboxTop = 450f,
                bboxRight = 266f,
                bboxBottom = 504f,
                imageWidthPx = 768f,
                eulerY = 5f,
                eulerX = 2f,
                eyeA = FaceClusteringEngine.Point2D(234f, 470f),
                eyeB = FaceClusteringEngine.Point2D(252f, 470f),
                nose = FaceClusteringEngine.Point2D(243f, 481f),
                mouth = FaceClusteringEngine.Point2D(243f, 493f),
                hasClassification = false,
                minFacePx = 36f,
                isGroupPhoto = false,
                allowPartialForegroundLandmarks = true
            )
        )

        // 2. Smooth-skinned full-body portrait (50px wide on 768px, sharpness 9.8, contrast 28) -> MUST NOT drop as blurry!
        assertFalse(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 50f,
                faceHeightPx = 56f,
                imageWidthPx = 768f,
                sharpnessScore = 9.8f,
                contrastScore = 28f,
                isGroupPhoto = false
            )
        )

        // 3. Solo 1-face full-body subject (4.5% width) stays PRIMARY_SUBJECT so it isn't silently dropped!
        val soloSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = PersonMemoryEngine.FaceBox(0.30f, 0.44f, 0.345f, 0.50f),
                    sharpnessScore = 13f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, soloSalience[0])

        // 4. NMS mergeDuplicate preserves BlazeFace's neuralConfidence onto the winning ML Kit candidate
        val mlKitCand = FaceEmbeddingEngine.DetectedFaceCandidate(
            left = 220f, top = 450f, right = 266f, bottom = 504f,
            eulerX = 2f, eulerY = 5f, eulerZ = 0f,
            leftEye = FaceClusteringEngine.Point2D(234f, 470f),
            rightEye = FaceClusteringEngine.Point2D(252f, 470f),
            nose = FaceClusteringEngine.Point2D(243f, 481f),
            mouthLeft = FaceClusteringEngine.Point2D(236f, 493f),
            mouthRight = FaceClusteringEngine.Point2D(250f, 493f),
            mouthBottom = FaceClusteringEngine.Point2D(243f, 495f),
            leftEyeOpenProb = 0.9f, rightEyeOpenProb = 0.9f, smilingProb = 0.6f,
            neuralConfidence = null
        )
        val blazeCand = mlKitCand.copy(
            leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
            neuralConfidence = 0.91f
        )
        val fused = FaceClusteringEngine.deduplicateDetectedFaces(
            items = listOf(mlKitCand, blazeCand),
            boxOf = { it.toNormalizedBox(768f, 1024f) },
            scoreOf = { if (it.hasClassification) 20f else 18f },
            mergeDuplicate = { kept, dup ->
                kept.copy(neuralConfidence = maxOf(kept.neuralConfidence ?: 0f, dup.neuralConfidence ?: 0f))
            }
        )
        assertEquals(1, fused.size)
        assertTrue(fused[0].hasClassification)
        assertEquals(0.91f, fused[0].neuralConfidence ?: 0f, 1e-4f)

        // 5. Dual BlazeFace-confirmed human cosplayer (neuralFaceConfidence = 0.88) survives Gate 2
        //    even if ML Kit's generic crop labeler missed human tags on a small crop in front of banners!
        assertFalse(
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Poster" to 0.55f, "Art" to 0.50f),
                cropImageNetLabels = listOf("kimono" to 0.28f),
                wholePhotoMlKitLabels = listOf("Toy" to 0.80f, "Balloon" to 0.72f),
                neuralFaceConfidence = 0.88f
            )
        )
    }

    @Test
    fun huddledGroupNeighborBandAndNeonEdgeCroppedCloseup_recoverAllFacesAccurately() {
        // 1. Photo 1 scenario (3 huddled boys under arch, 1024x683): middle boy found in Pass 1 ->
        //    computeNeighborBandTileRegion MUST frame ALL 3 boys (left=43..52%, mid=55..63%, right=61..69%)!
        val middleBoy = PersonMemoryEngine.FaceBox(0.55f, 0.11f, 0.63f, 0.24f)
        val band = FaceClusteringEngine.computeNeighborBandTileRegion(1024, 683, listOf(middleBoy))
        assertNotNull("Neighbor-band tile must be created around small/medium Pass-1 face", band)
        assertTrue("Band must cover left boy (x=440..532)", band!!.left <= 430 && band.right >= 710)
        assertTrue("Band must cover upper eye-level row (y=55..165)", band.top <= 50 && band.bottom >= 170)

        // Huddled right boy (8% width) partially occluded mouth in group photo passes Gate 1
        assertTrue(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 625f, bboxTop = 55f, bboxRight = 707f, bboxBottom = 143f,
                imageWidthPx = 1024f, eulerY = 8f, eulerX = 3f,
                eyeA = FaceClusteringEngine.Point2D(648f, 92f),
                eyeB = FaceClusteringEngine.Point2D(684f, 92f),
                nose = FaceClusteringEngine.Point2D(666f, 110f),
                mouth = null,
                hasClassification = true,
                minFacePx = 34f,
                isGroupPhoto = true,
                allowPartialForegroundLandmarks = true
            )
        )

        // Roll-invariant BlazeFace yaw estimator: a head rolled 25° looking straight at camera still reports ~0° yaw!
        val rad = Math.toRadians(25.0)
        val c = cos(rad).toFloat()
        val s = sin(rad).toFloat()
        fun rot(dx: Float, dy: Float) = FaceClusteringEngine.Point2D(500f + dx * c - dy * s, 300f + dx * s + dy * c)
        val rolledYaw = BlazeFaceFullRangeDecoder.estimateYawDegrees(
            eyeA = rot(-20f, -12f),
            eyeB = rot(20f, -12f),
            nose = rot(0f, 14f),
            earA = rot(-42f, -4f),
            earB = rot(42f, -4f)
        )
        assertTrue("Tilted frontal face must have near-0° yaw, got $rolledYaw", kotlin.math.abs(rolledYaw) < 3f)

        // 2. Photo 2 scenario (neon blue/purple close-up selfie, 768x1024, RGB=(99.9, 12.5, 136.4)):
        assertTrue(FaceClusteringEngine.isExtremeColorCast(meanR = 99.9f, meanG = 12.5f, meanB = 136.4f))
        assertFalse(FaceClusteringEngine.isExtremeColorCast(meanR = 136.0f, meanG = 126.4f, meanB = 120.8f))

        // Channel-balanced monochrome stretches dim purple-blue pixels into high-contrast neutral gray (R=G=B)
        val purplePixels = IntArray(64) { idx ->
            val v = 40 + (idx * 3).coerceAtMost(180)
            (0xFF shl 24) or ((v * 3 / 4) shl 16) or (10 shl 8) or v
        }
        val mono = FaceClusteringEngine.convertToChannelBalancedMonochrome(purplePixels)
        val firstR = (mono.first() ushr 16) and 0xFF
        val firstG = (mono.first() ushr 8) and 0xFF
        val firstB = mono.first() and 0xFF
        val lastR = (mono.last() ushr 16) and 0xFF
        assertEquals("Neutralized pixel must be grayscale R=G", firstR, firstG)
        assertEquals("Neutralized pixel must be grayscale G=B", firstG, firstB)
        assertTrue("Auto-contrast stretch must expand dynamic range: $firstR..$lastR", lastR - firstR >= 180)

        // Giant edge-cropped close-up face on left (453x963, aspect 0.47, touching left edge, 42° wide-angle yaw) MUST PASS Gate 1 & Blur Gate!
        assertTrue(
            "Giant edge-cropped close-up selfie must pass Gate 1",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 0f, bboxTop = 20f, bboxRight = 453f, bboxBottom = 983f,
                imageWidthPx = 768f, eulerY = 42f, eulerX = 8f,
                eyeA = FaceClusteringEngine.Point2D(62f, 205f),
                eyeB = FaceClusteringEngine.Point2D(390f, 315f),
                nose = FaceClusteringEngine.Point2D(310f, 445f),
                mouth = FaceClusteringEngine.Point2D(290f, 675f),
                hasClassification = false,
                minFacePx = 36f,
                isGroupPhoto = true,
                allowPartialForegroundLandmarks = true
            )
        )
        assertFalse(
            "Giant neon-lit foreground close-up with soft contrast (11.5) must NOT be dropped as background ghost",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 453f, faceHeightPx = 963f, imageWidthPx = 768f,
                sharpnessScore = 11.0f, contrastScore = 11.5f, isGroupPhoto = true
            )
        )
    }

    @Test
    fun waterproofEdgeCases_neonEmbeddingColorBalance360AndSingleEyeAlignmentMatchingOutfits3x2TilingAndBackfill() {
        // 1. Neon / heavily purple-lit face crop MUST neutralize color cast inside stabilizeFaceCropPixelsIfNeeded
        fun packRgb(r: Int, g: Int, b: Int): Int =
            (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

        val neonCrop = IntArray(128) { idx ->
            val v = 45 + (idx * 170) / 127
            packRgb((v * 0.78f).toInt(), 14, v)
        }
        val neutralized = FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(neonCrop)
        assertFalse("Neon crop must not pass through untouched", neutralized === neonCrop)
        val meanR = neutralized.map { (it ushr 16) and 0xFF }.average().toFloat()
        val meanG = neutralized.map { (it ushr 8) and 0xFF }.average().toFloat()
        val meanB = neutralized.map { it and 0xFF }.average().toFloat()
        assertFalse(
            "Neutralized neon crop must no longer have extreme color cast (R=$meanR, G=$meanG, B=$meanB)",
            FaceClusteringEngine.isExtremeColorCast(meanR, meanG, meanB)
        )
        assertTrue("Dead green channel must be restored for MobileFaceNet (was 14, now $meanG)", meanG > 90f)

        // Normal daylight skin-tone portrait must remain zero-allocation untouched
        val daylightCrop = IntArray(128) { idx ->
            val v = 24 + (idx * 208) / 127
            packRgb(v, (v * 0.92f).toInt(), (v * 0.85f).toInt())
        }
        assertTrue(
            "Daylight portrait must pass through untouched",
            FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(daylightCrop) === daylightCrop
        )

        // 2. 360° anatomical eye ordering & Procrustes alignment on a 90° lying-down baby AND 180° upside-down head
        fun rotateAround(p: FaceClusteringEngine.Point2D, cx: Float, cy: Float, deg: Double): FaceClusteringEngine.Point2D {
            val r = Math.toRadians(deg)
            val dx = p.x - cx
            val dy = p.y - cy
            return FaceClusteringEngine.Point2D(
                x = (cx + dx * cos(r) - dy * sin(r)).toFloat(),
                y = (cy + dx * sin(r) + dy * cos(r)).toFloat()
            )
        }
        val uprightL = FaceClusteringEngine.Point2D(260f, 250f)
        val uprightR = FaceClusteringEngine.Point2D(340f, 250f)
        val uprightNose = FaceClusteringEngine.Point2D(300f, 295f)
        val uprightMouthL = FaceClusteringEngine.Point2D(272f, 336f)
        val uprightMouthR = FaceClusteringEngine.Point2D(328f, 336f)
        val uprightMouthB = FaceClusteringEngine.Point2D(300f, 340f)

        for (angle in doubleArrayOf(90.0, -90.0, 180.0)) {
            val eL = rotateAround(uprightL, 300f, 300f, angle)
            val eR = rotateAround(uprightR, 300f, 300f, angle)
            val nose = rotateAround(uprightNose, 300f, 300f, angle)
            val mL = rotateAround(uprightMouthL, 300f, 300f, angle)
            val mR = rotateAround(uprightMouthR, 300f, 300f, angle)
            val mB = rotateAround(uprightMouthB, 300f, 300f, angle)

            // Even if detector swaps eyeA/eyeB, anatomical ordering recovers exact viewer-left -> viewer-right!
            val (orderedL, orderedR) = FaceClusteringEngine.orderAnatomicalEyePair(eR, eL, nose, mB)
            assertEquals("Angle $angle viewerLeft.x", eL.x, orderedL.x, 0.05f)
            assertEquals("Angle $angle viewerLeft.y", eL.y, orderedL.y, 0.05f)
            assertEquals("Angle $angle viewerRight.x", eR.x, orderedR.x, 0.05f)
            assertEquals("Angle $angle viewerRight.y", eR.y, orderedR.y, 0.05f)

            val pairs = FaceClusteringEngine.buildCanonicalAlignmentPointPairs(
                eyeA = eR, eyeB = eL, nose = nose, mouthLeft = mR, mouthRight = mL, mouthBottom = mB
            )
            assertNotNull("Expected 5-point alignment pairs at $angle°", pairs)
            val xform = FaceClusteringEngine.solveSimilarityTransform(pairs!!.srcPoints, pairs.dstPoints, 112)
            assertNotNull("Expected valid similarity transform at $angle°", xform)
            val mappedNoseX = xform!!.a * nose.x - xform.b * nose.y + xform.tx
            val mappedNoseY = xform.b * nose.x + xform.a * nose.y + xform.ty
            assertEquals("Aligned nose X at $angle°", FaceClusteringEngine.CANONICAL_112_NOSE.x, mappedNoseX, 4.5f)
            assertEquals("Aligned nose Y at $angle°", FaceClusteringEngine.CANONICAL_112_NOSE.y, mappedNoseY, 4.5f)

            // Lying-down face MUST pass Gate 1 when allowLargeRoll = true
            assertTrue(
                "Rotated face at $angle° must pass Gate 1 with allowLargeRoll = true",
                FaceClusteringEngine.isHumanFaceGeometryValid(
                    bboxLeft = 200f, bboxTop = 200f, bboxRight = 400f, bboxBottom = 400f,
                    imageWidthPx = 800f, eulerY = 4f, eulerX = 2f,
                    eyeA = eR, eyeB = eL, nose = nose, mouth = mB,
                    hasClassification = true,
                    allowLargeRoll = true
                )
            )
        }

        // 3. Single-eye + nose + mouth 3-point Procrustes alignment for border-cropped selfies
        val singleRightEyePairs = FaceClusteringEngine.buildCanonicalAlignmentPointPairs(
            eyeA = null,
            eyeB = uprightR,
            nose = uprightNose,
            mouthLeft = null,
            mouthRight = null,
            mouthBottom = uprightMouthB
        )
        assertNotNull("Single visible right eye + nose + mouth must yield 3-point alignment", singleRightEyePairs)
        assertEquals(3, singleRightEyePairs!!.srcPoints.size)
        assertEquals(FaceClusteringEngine.CANONICAL_112_RIGHT_EYE, singleRightEyePairs.dstPoints[0])
        val singleLeftEyePairs = FaceClusteringEngine.buildCanonicalAlignmentPointPairs(
            eyeA = uprightL,
            eyeB = null,
            nose = uprightNose,
            mouthLeft = null,
            mouthRight = null,
            mouthBottom = uprightMouthB
        )
        assertNotNull("Single visible left eye + nose + mouth must yield 3-point alignment", singleLeftEyePairs)
        assertEquals(FaceClusteringEngine.CANONICAL_112_LEFT_EYE, singleLeftEyePairs!!.dstPoints[0])

        // 4. Matching-outfit distinctiveness guard: matching hoodies on 2 brothers suppress clothing Re-ID bonus!
        fun unitVec(dim: Int, vararg entries: Pair<Int, Float>): FloatArray {
            val v = FloatArray(dim)
            for ((i, x) in entries) v[i] = x
            return FaceClusteringEngine.l2Normalize(v)
        }
        val matchingRedHoodie = unitVec(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 0 to 0.85f, 10 to 0.52f)
        val uniqueGreenJacket = unitVec(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, 3 to 0.90f, 11 to 0.43f)
        val outingEpoch = 1_760_000_000_000L
        val brotherAEmb = unitVec(128, 0 to 1.0f)
        val brotherBEmb = unitVec(128, 0 to 0.50f, 1 to 0.866f)
        val borderlineShotNearA = unitVec(128, 0 to 0.56f, 2 to 0.828f) // raw cosine to A = 0.56 (< 0.58 threshold!)

        val brotherA = FaceClusteringEngine.ClusterCandidate(
            personId = "brother_a",
            centroid = brotherAEmb,
            sampleCount = 4,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = outingEpoch,
                    albumId = "trip",
                    torsoDescriptor = matchingRedHoodie
                )
            )
        )
        val brotherB = FaceClusteringEngine.ClusterCandidate(
            personId = "brother_b",
            centroid = brotherBEmb,
            sampleCount = 4,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = outingEpoch + 60_000L,
                    albumId = "trip",
                    torsoDescriptor = matchingRedHoodie
                )
            )
        )
        val uniqueContext = FaceClusteringEngine.PhotoMatchContext(
            photoEpochMs = outingEpoch + 30 * 60_000L,
            albumId = "trip",
            torsoDescriptor = matchingRedHoodie
        )
        // With ONLY brother A wearing the hoodie -> clothing Re-ID lifts 0.56 over 0.58 and matches brother A
        assertFalse(FaceClusteringEngine.isOutingOutfitAmbiguousAcrossPeople(matchingRedHoodie, uniqueContext, listOf(brotherA)))
        val matchedUnique = FaceClusteringEngine.findBestMatchingCluster(
            embedding = borderlineShotNearA,
            candidates = listOf(brotherA),
            context = uniqueContext
        )
        assertEquals("Unique outfit should enable clothing Re-ID bridge", "brother_a", matchedUnique?.personId)

        // When BOTH brother A and brother B wear matching hoodies -> clothing bonus MUST be suppressed!
        assertTrue(FaceClusteringEngine.isOutingOutfitAmbiguousAcrossPeople(matchingRedHoodie, uniqueContext, listOf(brotherA, brotherB)))
        val matchedAmbiguous = FaceClusteringEngine.findBestMatchingCluster(
            embedding = borderlineShotNearA,
            candidates = listOf(brotherA, brotherB),
            context = uniqueContext
        )
        assertNull("Matching hoodies across two siblings must suppress clothing Re-ID bias", matchedAmbiguous)

        // Same-photo matching hoodies in assignPhotoFacesToClusters also suppress clothing bonus on photo #1
        val samePhotoMatches = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(
                    faceIndex = 0,
                    embedding = borderlineShotNearA,
                    qualityScore = 0.75f,
                    photoEpochMs = outingEpoch + 30 * 60_000L,
                    context = uniqueContext
                ),
                FaceClusteringEngine.PhotoFaceForAssignment(
                    faceIndex = 1,
                    embedding = unitVec(128, 3 to 1.0f),
                    qualityScore = 0.75f,
                    photoEpochMs = outingEpoch + 30 * 60_000L,
                    context = uniqueContext
                )
            ),
            candidates = listOf(brotherA)
        )
        assertTrue(
            "Same-photo matching outfits must suppress clothing Re-ID bias even when only 1 sibling cluster exists",
            samePhotoMatches.isEmpty()
        )
        // Meanwhile a different unique outfit in the same outing is NOT flagged ambiguous
        assertFalse(
            FaceClusteringEngine.isOutingOutfitAmbiguousAcrossPeople(
                uniqueGreenJacket,
                uniqueContext.copy(torsoDescriptor = uniqueGreenJacket),
                listOf(brotherA, brotherB)
            )
        )

        // 5. Crowded 6+ person group photo escalates to fine 3×2 overlapping tiles
        val crowdedTiles = FaceClusteringEngine.computeGroupTileRegions(
            imageWidth = 1600,
            imageHeight = 1200,
            faceCountPass1 = 6,
            hasSmallFaces = true
        )
        assertEquals("6+ person crowded group must generate 3×2 = 6 tiles", 6, crowdedTiles.size)
        assertTrue("3×2 tiles must overlap horizontally", crowdedTiles[0].right > crowdedTiles[1].left + 60)
        assertTrue("3×2 tiles must overlap vertically", crowdedTiles[0].bottom > crowdedTiles[3].top + 60)

        // 6. Non-destructive missed-face backfill keeps ONLY novel faces & never duplicates/resurrects existing ones
        val existingMiddleBoy = PersonMemoryEngine.FaceBox(0.55f, 0.08f, 0.63f, 0.23f)
        val excludedGhostBox = PersonMemoryEngine.FaceBox(0.05f, 0.10f, 0.12f, 0.22f)
        val boy1 = PersonMemoryEngine.FaceBox(0.43f, 0.08f, 0.51f, 0.23f)
        val boy2Redetected = PersonMemoryEngine.FaceBox(0.555f, 0.082f, 0.632f, 0.228f)
        val boy3 = PersonMemoryEngine.FaceBox(0.61f, 0.07f, 0.69f, 0.21f)
        val ghostRedetected = PersonMemoryEngine.FaceBox(0.055f, 0.105f, 0.118f, 0.215f)
        val novel = FaceClusteringEngine.filterNewlyDiscoveredFaceCandidates(
            candidates = listOf(
                "boy1" to boy1,
                "boy2" to boy2Redetected,
                "boy3" to boy3,
                "ghost" to ghostRedetected
            ),
            existingBoxes = listOf(existingMiddleBoy, excludedGhostBox),
            boxOf = { it.second }
        )
        assertEquals(
            "Backfill must add ONLY boy1 and boy3 without duplicating boy2 or resurrecting excluded ghost",
            listOf("boy1", "boy3"),
            novel.map { it.first }
        )
    }

    @Test
    fun directTapOnWallRejectsDistantOrExistingFacesWhileExplicitAddManualSquareAllowsLinking() {
        val portraitFace = PersonMemoryEngine.FaceBox(0.30f, 0.20f, 0.55f, 0.55f)
        val missedFriend = PersonMemoryEngine.FaceBox(0.68f, 0.28f, 0.78f, 0.42f)

        // 1. Clicking a wall 15% away from a portrait face MUST NOT match that face!
        assertFalse(
            "Wall tap 15% away from face must return false (nothing detected)",
            FaceClusteringEngine.doesDirectTapMatchUndetectedFace(
                tapNormX = 0.14f,
                tapNormY = 0.35f,
                candidateBox = portraitFace,
                existingPhotoFaceBoxes = emptyList()
            )
        )
        // 2. Clicking near an ALREADY-detected face must NOT silently hijack it as a newly detected face
        assertFalse(
            "Already-detected face overlapping candidate must be ignored on empty-area tap",
            FaceClusteringEngine.doesDirectTapMatchUndetectedFace(
                tapNormX = 0.42f,
                tapNormY = 0.36f,
                candidateBox = portraitFace,
                existingPhotoFaceBoxes = listOf(portraitFace)
            )
        )
        // 3. Tapping directly on an undetected missed face (or right at its edge) matches cleanly
        assertTrue(
            "Direct tap on an undetected face must match",
            FaceClusteringEngine.doesDirectTapMatchUndetectedFace(
                tapNormX = 0.73f,
                tapNormY = 0.34f,
                candidateBox = missedFriend,
                existingPhotoFaceBoxes = listOf(portraitFace)
            )
        )
        assertTrue(
            "Slightly off-edge finger tap on missed face must match within small margin",
            FaceClusteringEngine.doesDirectTapMatchUndetectedFace(
                tapNormX = 0.665f,
                tapNormY = 0.34f,
                candidateBox = missedFriend,
                existingPhotoFaceBoxes = listOf(portraitFace)
            )
        )

        // 4. TargetedFaceScanResult.canLink strictly separates wall taps vs explicit + Add manual squares
        val wallTapEmpty = com.luminagallery.drive.data.repository.ai.TargetedFaceScanResult(
            box = PersonMemoryEngine.FaceBox(0.10f, 0.10f, 0.22f, 0.22f),
            entityKind = PersonClusterEntity.KIND_HUMAN,
            existingFaceId = null,
            currentPersonId = null,
            embedding = null,
            cropPath = null,
            qualityScore = 0f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            foundByDetector = false,
            isManualBoxSelection = false,
            rankedMatches = emptyList(),
            statusLabel = "Nothing detected here"
        )
        assertFalse("Undetected direct tap on wall must NEVER be linkable", wallTapEmpty.canLink)

        val explicitAddManualSquare = wallTapEmpty.copy(
            isManualBoxSelection = true,
            statusLabel = "Manual square · Choose who to link"
        )
        assertTrue("Explicit + Add drawn/clicked square MUST be linkable even if nothing detected", explicitAddManualSquare.canLink)
    }

    @Test
    fun drawingsStencilsAndIllustrations_areRejectedByBothLabelsAndPixelAnalysisWhileRealPhotosPass() {
        // 1. Drawing / stencil / sketch / graffiti / painting MUST be vetoed even with high BlazeFace
        //    neural confidence and geometric "Face"/"Eye"/"Hair" ML Kit labels!
        assertTrue(
            "Drawing labeled with Drawing + Face + high BlazeFace must be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Drawing" to 0.78f, "Art" to 0.85f, "Face" to 0.76f, "Eye" to 0.68f),
                cropImageNetLabels = emptyList(),
                neuralFaceConfidence = 0.95f
            )
        )
        assertTrue(
            "Graffiti/illustration on a wall must be vetoed even in a street scene labeled People",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Illustration" to 0.68f, "Monochrome" to 0.82f, "Portrait" to 0.74f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = listOf("People" to 0.85f),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.92f
            )
        )
        assertTrue(
            "Black-and-white Art + Monochrome + Paper crop with no living human cues must be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Art" to 0.56f, "Monochrome" to 0.78f, "Paper" to 0.62f),
                cropImageNetLabels = emptyList(),
                neuralFaceConfidence = 0.91f
            )
        )
        assertTrue(
            "Sketch / line-art anime character must be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Sketch" to 0.66f, "Line art" to 0.72f, "Smile" to 0.75f),
                cropImageNetLabels = listOf("comic book" to 0.52f),
                neuralFaceConfidence = 0.94f
            )
        )

        // 2. Real human portrait (even artistic/monochrome photo with living human cues) MUST PASS
        assertFalse(
            "Real B&W human portrait with living human cues must not be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Person" to 0.92f, "Face" to 0.88f, "Monochrome" to 0.84f, "Black and white" to 0.80f),
                cropImageNetLabels = listOf("suit" to 0.34f),
                neuralFaceConfidence = 0.91f
            )
        )

        // 3. Pixel-level graphic analyzer catches high-contrast B&W/sepia ink stencil drawing (even with zero ML labels!)
        fun pack(r: Int, g: Int, b: Int): Int = (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)
        val sz = 48
        val stencilPixels = IntArray(sz * sz) { idx ->
            val x = idx % sz
            val y = idx / sz
            // Cream/beige wall background (212, 200, 186) with crisp solid black ink facial shapes (20, 18, 16)
            val isInk = (y in 8..13 && (x in 10..20 || x in 27..37)) || // dark eyebrows/eyes
                (y in 20..26 && x in 22..25) ||                         // nose shadow
                (y in 32..37 && x in 16..31) ||                         // dark lips
                (x < 6 || x > 41 || y < 5)                              // stencil hair border
            if (isInk) pack(20, 18, 16) else pack(212, 200, 186)
        }
        val stencilMetrics = FaceClusteringEngine.analyzeGraphicFaceCrop(stencilPixels, sz, sz)
        assertTrue(
            "Ink stencil drawing must be caught by pixel graphic detector: $stencilMetrics",
            FaceClusteringEngine.isLikelyDrawnOrGraphicFace(stencilMetrics)
        )

        // 4. Pixel-level graphic analyzer preserves BOTH real smooth-shaded B&W portrait AND real color portrait!
        val realBwPhotoPixels = IntArray(sz * sz) { idx ->
            val x = idx % sz
            val y = idx / sz
            val dx = (x - 24f) / 24f
            val dy = (y - 24f) / 24f
            // Smooth 3D Lambertian shading across cheek/forehead/nose + subtle natural features
            val dome = (1f - (dx * dx * 0.65f + dy * dy * 0.55f)).coerceIn(0f, 1f)
            var v = (65f + dome * 145f + ((x * 7 + y * 11) % 9) - 4f)
            if ((y in 16..18) && (x in 13..18 || x in 29..34)) v *= 0.45f // soft eyes
            val g = v.toInt().coerceIn(20, 235)
            pack(g, g, g)
        }
        val bwMetrics = FaceClusteringEngine.analyzeGraphicFaceCrop(realBwPhotoPixels, sz, sz)
        assertFalse(
            "Real smooth-shaded B&W human photograph must NEVER be flagged as a drawing: $bwMetrics",
            FaceClusteringEngine.isLikelyDrawnOrGraphicFace(
                metrics = bwMetrics,
                hasStrongLivingHumanLabel = false,
                hasArtOrMonochromeLabel = true
            )
        )
    }

    @Test
    fun tinyDistantBackgroundAndBlurryFaces_areSkippedAutomaticallyWhileManualAddingAndCleanupWork() {
        // 1. Screenshot 2 scenario: lone distant market face (3.82% width, 3.03% height) on 1440x1920 portrait photo
        //    -> MUST be rejected automatically in Gate 1!
        assertFalse(
            "Tiny 3.8% x 3.0% solo distant background face must be rejected automatically",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 170f, bboxTop = 740f, bboxRight = 225f, bboxBottom = 798f, // 55x58 on 1440x1920
                imageWidthPx = 1440f,
                imageHeightPx = 1920f,
                eulerY = 8f, eulerX = 2f,
                eyeA = FaceClusteringEngine.Point2D(187f, 760f),
                eyeB = FaceClusteringEngine.Point2D(208f, 760f),
                nose = FaceClusteringEngine.Point2D(197f, 773f),
                mouth = FaceClusteringEngine.Point2D(197f, 786f),
                hasClassification = true,
                minFacePx = 76.8f,
                isGroupPhoto = false
            )
        )
        // Same tiny distant face STILL succeeds when user explicitly targets it interactively!
        assertTrue(
            "User-targeted interactive scan must still allow manually selecting a small face",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 170f, bboxTop = 740f, bboxRight = 225f, bboxBottom = 798f,
                imageWidthPx = 1440f,
                imageHeightPx = 1920f,
                eulerY = 8f, eulerX = 2f,
                eyeA = FaceClusteringEngine.Point2D(187f, 760f),
                eyeB = FaceClusteringEngine.Point2D(208f, 760f),
                nose = FaceClusteringEngine.Point2D(197f, 773f),
                mouth = FaceClusteringEngine.Point2D(197f, 786f),
                hasClassification = true,
                minFacePx = 22f,
                isGroupPhoto = true,
                minRelSizeOverride = FaceClusteringEngine.INTERACTIVE_MANUAL_MIN_RELATIVE_FACE_SIZE
            )
        )

        // 2. Blurry background faces (matching real 48x48 blurry crops: sharp=4.2..5.4, edge=22..31) -> DROPPED automatically
        assertTrue(
            "Out-of-focus medium background face (sharp=5.2, p90=26) must be dropped automatically",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 92f, faceHeightPx = 104f, imageWidthPx = 1280f,
                sharpnessScore = 5.2f, contrastScore = 34f, isGroupPhoto = false,
                imageHeightPx = 1600f, edgeAcuityScore = 26f
            )
        )
        assertTrue(
            "Small soft background head (4.8% width, sharp=9.5, p90=24) must be dropped automatically",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 61f, faceHeightPx = 66f, imageWidthPx = 1280f,
                sharpnessScore = 9.5f, contrastScore = 28f, isGroupPhoto = false,
                imageHeightPx = 960f, edgeAcuityScore = 24f
            )
        )
        // Clear portrait (matching Screenshot 1 headphones face: sharp=17.0, p90=50) -> KEPT
        assertFalse(
            "Clear human portrait must pass blur & clarity gate cleanly",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 160f, faceHeightPx = 180f, imageWidthPx = 1280f,
                sharpnessScore = 17.0f, contrastScore = 44f, isGroupPhoto = false,
                imageHeightPx = 1600f, edgeAcuityScore = 50f
            )
        )
        // Clear sunset / indoor group faces at 2560px Rescan (7-18.5% width, canonical 48x48 sharp=6.5..11.0) -> KEPT
        assertFalse(
            "Clear sunset couple portrait (7.0% width, sharp=6.8, c=21, edge=24) must NOT be dropped as blurry",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 134f, faceHeightPx = 158f, imageWidthPx = 1920f,
                sharpnessScore = 6.8f, contrastScore = 21f, isGroupPhoto = true,
                imageHeightPx = 2560f, edgeAcuityScore = 24f
            )
        )
        assertFalse(
            "Clear indoor dinner foreground man (18.5% width, sharp=7.2, c=27, edge=28) must NOT be dropped as blurry",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 474f, faceHeightPx = 490f, imageWidthPx = 2560f,
                sharpnessScore = 7.2f, contrastScore = 27f, isGroupPhoto = true,
                imageHeightPx = 1920f, edgeAcuityScore = 28f
            )
        )

        // 3. Lone tiny background stray (3.8% x 3.0%) classified as BACKGROUND_PASSERBY (never spawns new cluster!)
        val tinyLoneSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = PersonMemoryEngine.FaceBox(0.117f, 0.380f, 0.155f, 0.410f),
                    sharpnessScore = 18f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, tinyLoneSalience[0])

        // 4. Saved-avatar cleanup helper catches blurry/tiny unnamed singletons and spares crisp portraits
        assertTrue(
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 4.6f, contrast48 = 46f, edgeAcuity48 = 29f,
                bboxWidth = 0.08f, bboxHeight = 0.09f, qualityScore = 0.45f
            )
        )
        assertTrue(
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 18f, contrast48 = 45f, edgeAcuity48 = 52f,
                bboxWidth = 0.038f, bboxHeight = 0.030f, qualityScore = 0.45f
            )
        )
        assertFalse(
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 6.4f, contrast48 = 22f, edgeAcuity48 = 25f,
                bboxWidth = 0.070f, bboxHeight = 0.065f, qualityScore = 0.48f
            )
        )
        assertFalse(
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 14.6f, contrast48 = 43f, edgeAcuity48 = 50.4f,
                bboxWidth = 0.12f, bboxHeight = 0.14f, qualityScore = 0.62f
            )
        )
    }

    @Test
    fun sunsetAndIndoorDinnerRealFaces_passDirectTapForeheadAndCropVerification() {
        // 1. Direct tap on forehead / bald crown above ML Kit's eyebrow-level top edge MUST hit the face
        val sunsetManEyebrowBox = PersonMemoryEngine.FaceBox(0.615f, 0.438f, 0.700f, 0.500f)
        assertTrue(
            "Tapping a person's forehead/hairline slightly above eyebrow box top must match",
            FaceClusteringEngine.doesDirectTapMatchUndetectedFace(
                tapNormX = 0.655f,
                tapNormY = 0.413f,
                candidateBox = sunsetManEyebrowBox,
                existingPhotoFaceBoxes = emptyList()
            )
        )
        val baldManEyebrowBox = PersonMemoryEngine.FaceBox(0.305f, 0.390f, 0.388f, 0.465f)
        assertTrue(
            "Tapping a bald person's crown/upper forehead above eyebrow box top must match",
            FaceClusteringEngine.doesDirectTapMatchUndetectedFace(
                tapNormX = 0.373f,
                tapNormY = 0.350f,
                candidateBox = baldManEyebrowBox,
                existingPhotoFaceBoxes = emptyList()
            )
        )

        // 2. Real indoor dinner / sunset faces MUST NOT be falsely vetoed by noisy ML Kit background labels
        assertFalse(
            "Indoor face near wooden table with Wood + Furniture labels and strong BlazeFace must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Wood" to 0.76f, "Furniture" to 0.65f, "Room" to 0.62f),
                cropImageNetLabels = emptyList(),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.90f
            )
        )
        assertFalse(
            "Backlit glasses face labeled Glasses + Art must NOT be vetoed as artwork",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Glasses" to 0.78f, "Art" to 0.68f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = listOf("Sunset" to 0.90f, "Sky" to 0.88f, "Art" to 0.75f),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.85f
            )
        )
        assertFalse(
            "Indoor portrait in front of a wall labeled Wall + Art + strong BlazeFace must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Wall" to 0.74f, "Art" to 0.66f),
                cropImageNetLabels = emptyList(),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.86f
            )
        )

        // 3. Continuous-tone dim indoor boy (activeToneBins=11, mid=0.22, ext=0.67) must NOT trigger graphic veto
        val indoorBoyMetrics = FaceClusteringEngine.GraphicFaceCropMetrics(
            dynamicRange = 124f,
            midToneFraction = 0.22f,
            extremeToneFraction = 0.67f,
            activeToneBins = 11,
            flatRegionFraction = 0.48f,
            hardEdgeFraction = 0.11f,
            meanChroma = 24f,
            topQuantizedColorShare = 0.63f
        )
        assertFalse(
            "Continuous-tone indoor face (11 active bins) must never be flagged as a drawing",
            FaceClusteringEngine.isLikelyDrawnOrGraphicFace(
                metrics = indoorBoyMetrics,
                hasStrongLivingHumanLabel = false,
                hasArtOrMonochromeLabel = true
            )
        )

        // 4. Dinner-table group salience keeps 6.5% boy sitting across the table as PRIMARY_SUBJECT
        val dinnerSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.305f, 0.365f, 0.388f, 0.465f), 11f),
                FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.585f, 0.375f, 0.650f, 0.470f), 9f),
                FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.720f, 0.425f, 0.905f, 0.680f), 11f)
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, dinnerSalience[1])
    }

    @Test
    fun noisyMlKitDogAndHelmetTagsNeverVetoConfirmedHumanFaces() {
        // Real curly-haired boy in theater: ML Kit VisionIca emits noisy "Dog" (0.67) alongside
        // strong human anatomy ("Skin" 0.93, "Smile" 0.69) while EfficientNet animalMass is 0.04!
        assertFalse(
            "Confirmed human face with noisy ML Kit Dog tag and low ImageNet animalMass must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf(
                    "Skin" to 0.93f, "Mouth" to 0.80f, "Ear" to 0.79f,
                    "Flesh" to 0.70f, "Smile" to 0.69f, "Dog" to 0.67f, "Eyelash" to 0.66f
                ),
                cropImageNetLabels = emptyList(),
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.78f,
                cropAnimalMass = 0.04f
            )
        )
        // Real bald man wearing glasses at dinner: ML Kit emits "Helmet" (0.62), "Dog" (0.56), "Goggles" (0.48)
        assertFalse(
            "Human face wearing glasses with noisy ML Kit Helmet/Goggles/Dog tags must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf(
                    "Skin" to 0.93f, "Ear" to 0.78f, "Mouth" to 0.76f,
                    "Helmet" to 0.62f, "Dog" to 0.56f, "Goggles" to 0.48f
                ),
                cropImageNetLabels = listOf("loupe" to 0.21f),
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.78f,
                cropAnimalMass = 0.02f
            )
        )
        // Woman in sunset with ImageNet "bearskin" (tall military fur hat, not a bear) + ML Kit noisy "Dog"
        assertFalse(
            "Human portrait with ImageNet bearskin hat and noisy ML Kit Dog must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Skin" to 0.93f, "Mouth" to 0.81f, "Smile" to 0.78f, "Dog" to 0.70f),
                cropImageNetLabels = listOf("bearskin" to 0.18f),
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.94f,
                cropAnimalMass = 0.06f
            )
        )
        // Real dog crop (no human anatomy cues, low neural conf) MUST still be vetoed!
        assertTrue(
            "Real dog face crop without human anatomy cues must remain vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Dog" to 0.88f, "Fur" to 0.76f, "Ear" to 0.70f),
                cropImageNetLabels = emptyList(),
                neuralFaceConfidence = 0.52f,
                cropAnimalMass = 0.10f
            )
        )
        // ImageNet-corroborated animal crop MUST still be vetoed even if ML Kit also fired Skin/Smile!
        assertTrue(
            "Animal crop corroborated by high EfficientNet animalMass must remain vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Dog" to 0.84f, "Skin" to 0.60f),
                cropImageNetLabels = emptyList(),
                neuralFaceConfidence = 0.78f,
                cropAnimalMass = 0.62f
            )
        )
    }

    @Test
    fun semanticAnimalInstanceSelectionAndHumanExcludingPetProposals() {
        // Stale legacy loose box spanning kneeling owner + dog + brick pavement
        val staleLooseBox = PersonMemoryEngine.FaceBox(0.314f, 0.318f, 0.945f, 0.947f)
        val ownerFaceBox = PersonMemoryEngine.FaceBox(0.510f, 0.388f, 0.616f, 0.449f)
        val tightDogBox = PersonMemoryEngine.FaceBox(0.596f, 0.450f, 0.824f, 0.794f)
        val distantBirdBox = PersonMemoryEngine.FaceBox(0.05f, 0.05f, 0.16f, 0.15f)

        val picked = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.selectBestAnimalInstance(
            instances = listOf(distantBirdBox to 0.80f, tightDogBox to 0.68f),
            boxOf = { it.first },
            scoreOf = { it.second },
            targetBox = staleLooseBox
        )
        assertEquals(tightDogBox, picked?.first)

        // Pet proposal builder must prioritize tight semantic dog box and drop loose owner-swallowing box
        val regions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 471,
            imageHeight = 804,
            mlKitObjectBoxes = listOf(staleLooseBox),
            humanFaceBoxes = listOf(ownerFaceBox),
            semanticAnimalBoxes = listOf(tightDogBox)
        )
        assertEquals(1, regions.size)
        assertTrue(regions[0].fromSemanticMask)
        assertEquals(tightDogBox, regions[0].box)
    }

    @Test
    fun sharpOvercastSmallGroupFaceSurvivesBlurFilterWhileSmudgeIsRejected() {
        // Middle boy under brick arch: 37×36px on 471×314 photo, sharp edges (s=18.1, e=27.3), overcast contrast 15.6
        assertFalse(
            "Sharp overcast small group face must not be falsely dropped as blurry",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 37f,
                faceHeightPx = 36f,
                imageWidthPx = 471f,
                sharpnessScore = 18.1f,
                contrastScore = 15.6f,
                isGroupPhoto = true,
                imageHeightPx = 314f,
                edgeAcuityScore = 27.3f
            )
        )
        // Blurry low-contrast background smudge must still be rejected
        assertTrue(
            "Blurry low-contrast small face smudge must still be rejected",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 37f,
                faceHeightPx = 36f,
                imageWidthPx = 471f,
                sharpnessScore = 8.5f,
                contrastScore = 15.2f,
                isGroupPhoto = true,
                imageHeightPx = 314f,
                edgeAcuityScore = 17.0f
            )
        )
    }

    @Test
    fun preservedPetBoxTightening_fixesStaleOwnerSwallowingBoxWithoutJumpingToOtherPets() {
        val ownerFace = PersonMemoryEngine.FaceBox(0.510f, 0.388f, 0.616f, 0.449f)
        val staleBabsBox = PersonMemoryEngine.FaceBox(0.314f, 0.318f, 0.945f, 0.947f)
        val tightBabsBox = PersonMemoryEngine.FaceBox(0.596f, 0.450f, 0.824f, 0.794f)
        val alreadyTightBox = PersonMemoryEngine.FaceBox(0.585f, 0.445f, 0.835f, 0.800f)
        val otherPetBox = PersonMemoryEngine.FaceBox(0.05f, 0.45f, 0.25f, 0.78f)

        assertTrue(
            "Stale oversized pet box swallowing owner + pavement must tighten to YOLOv8n-seg dog box",
            SmartRecognitionManager.shouldTightenPreservedPetBox(
                oldBox = staleBabsBox,
                tightBox = tightBabsBox,
                humanFaceBoxes = listOf(ownerFace)
            )
        )
        assertFalse(
            "Already tight pet box must not churn needlessly",
            SmartRecognitionManager.shouldTightenPreservedPetBox(
                oldBox = alreadyTightBox,
                tightBox = tightBabsBox,
                humanFaceBoxes = listOf(ownerFace)
            )
        )
        assertFalse(
            "Disjoint animal elsewhere in the photo must never overwrite this pet's preserved box",
            SmartRecognitionManager.shouldTightenPreservedPetBox(
                oldBox = staleBabsBox,
                tightBox = otherPetBox,
                humanFaceBoxes = listOf(ownerFace)
            )
        )
    }

    @Test
    fun v5FaceAndPetBackfillUpgrade_selectsOldGroupAndPetPhotosWhileSkippingDocumentsAndFreshItems() {
        val now = 2_000L
        val oldTime = 1_000L
        val freshTime = 2_500L

        val emptyExif = ExifMetadata(null, null, null, null, null, null, null, "")
        fun photo(id: String) = MediaItem(
            id = id,
            parentId = "local_bucket_cam",
            name = "$id.jpg",
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = 1024L,
            createdTimeEpochMs = 500L,
            monthYearLabel = "Dec 2026",
            fullDateLabel = "Dec 2, 2026",
            thumbnailLink = null,
            width = 1000,
            height = 1000,
            rotation = 0,
            durationMillis = null,
            exif = emptyExif,
            isLocal = true,
            localContentUri = "content://media/$id"
        )

        val groupPhoto = photo("group_old")
        val petPhoto = photo("pet_old")
        val docPhoto = photo("receipt_old")
        val freshPhoto = photo("fresh_pet")

        val entries = listOf(
            PhotoSmartIndexEntity("group_old", 500L, faceCount = 2, labelsCsv = "Person,Smile", labelSearchTokens = "person smile", isDriveItem = false, indexedAtEpochMs = oldTime),
            PhotoSmartIndexEntity("pet_old", 500L, faceCount = 0, labelsCsv = "Dog,Animal", labelSearchTokens = "dog animal", isDriveItem = false, indexedAtEpochMs = oldTime),
            PhotoSmartIndexEntity("receipt_old", 500L, faceCount = 0, labelsCsv = "Document,Receipt,Text", labelSearchTokens = "document receipt text", isDriveItem = false, indexedAtEpochMs = oldTime),
            PhotoSmartIndexEntity("fresh_pet", 500L, faceCount = 1, labelsCsv = "Dog,Person", labelSearchTokens = "dog person", isDriveItem = false, indexedAtEpochMs = freshTime)
        )

        val plan = SmartRecognitionManager.planFaceDetectionUpgrade(
            eligible = listOf(groupPhoto, petPhoto, docPhoto, freshPhoto),
            entries = entries,
            previousCutoff = 0L,
            cutoff = 0L,
            familyCutoff = 0L,
            failedDecodeCutoff = 0L,
            burst = null,
            petAndVetoCutoff = now
        )

        val recheckIds = plan.photosToRecheck.map { it.first.id }.toSet()
        assertTrue("Old group photo must re-check in v5 upgrade", "group_old" in recheckIds)
        assertTrue("Old pet photo must re-check in v5 upgrade", "pet_old" in recheckIds)
        assertFalse("Pure document/receipt must be skipped by v5 upgrade", "receipt_old" in recheckIds)
        assertFalse("Freshly indexed photo must be up-to-date", "fresh_pet" in recheckIds)
        assertEquals(2, plan.upToDateCount)
    }

    @Test
    fun contourBinaryCodec_roundTripsPreciselyAndRejectsCorruptPayloads() {
        val original = List(64) { i ->
            val a = (2.0 * Math.PI * i) / 64.0
            FaceClusteringEngine.Point2D(
                x = (0.5f + 0.32f * kotlin.math.cos(a).toFloat()).coerceIn(0f, 1f),
                y = (0.5f + 0.28f * kotlin.math.sin(a).toFloat()).coerceIn(0f, 1f)
            )
        }
        val bytes = SmartRecognitionManager.encodeContourBinary(original)
        assertNotNull(bytes)
        assertEquals(6 + 64 * 4, bytes!!.size)
        val decoded = SmartRecognitionManager.decodeContourBinary(bytes)
        assertEquals(original.size, decoded.size)
        for (i in original.indices) {
            assertEquals(original[i].x, decoded[i].x, 0.0001f)
            assertEquals(original[i].y, decoded[i].y, 0.0001f)
        }
        assertTrue(SmartRecognitionManager.decodeContourBinary(byteArrayOf(1, 2, 3, 4)).isEmpty())
        assertNull(SmartRecognitionManager.encodeContourBinary(original.take(4)))
    }

    @Test
    fun companionContextMergeSuggestion_catchesBorderlineSunglassesOrNeonDuplicatesSafely() {
        // Two adult clusters of the same friend (normal lighting vs neon/sunglasses -> sim ~0.46)
        // sharing 2 common companions across non-overlapping photos -> suggested with COMPANION_CONTEXT!
        val vNormal = FaceClusteringEngine.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val vNeon = FaceClusteringEngine.l2Normalize(floatArrayOf(0.46f, 0.888f, 0f, 0f))
        val named = FaceClusteringEngine.ClusterCandidate(
            personId = "p_corne",
            centroid = vNormal,
            sampleCount = 8,
            isNamed = true,
            photoIds = setOf("ph1", "ph2"),
            companionAdultCounts = mapOf("p_mom" to 3, "p_dad" to 2)
        )
        val neonDup = FaceClusteringEngine.ClusterCandidate(
            personId = "p_unnamed_neon",
            centroid = vNeon,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("ph3"),
            companionAdultCounts = mapOf("p_mom" to 1, "p_dad" to 1)
        )
        val suggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(named, neonDup))
        assertEquals(1, suggestions.size)
        assertEquals(FaceClusteringEngine.MergeSuggestionReason.COMPANION_CONTEXT, suggestions[0].reason)

        // Two clusters appearing in the EXACT same photo must NEVER be suggested as the same person
        val coOccurring = neonDup.copy(personId = "p_same_photo", photoIds = setOf("ph1"))
        assertTrue(FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(named, coOccurring)).isEmpty())
    }

    @Test
    fun fallbackSubjectContour_excludesHumanFaceRectanglesAndHugsNonCocoPetCleanly() {
        // 64×64 synthetic image: dark gray background (40,40,40), bright brown rabbit in center-right
        // (x=28..52, y=22..48), and an overlapping human face in top-left (x=10..34, y=10..30) that
        // MUST be excluded from the non-COCO pet contour!
        val w = 64
        val h = 64
        val pixels = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val color = when {
                    x in 10 until 34 && y in 10 until 30 -> (0xFF shl 24) or (225 shl 16) or (185 shl 8) or 160 // human skin
                    x in 30 until 52 && y in 24 until 48 -> (0xFF shl 24) or (190 shl 16) or (145 shl 8) or 95 // pet fur
                    else -> (0xFF shl 24) or (42 shl 16) or (46 shl 8) or 44 // dark background
                }
                pixels[y * w + x] = color
            }
        }
        val humanFaceRect = intArrayOf(10, 10, 34, 30)
        val pts = FaceClusteringEngine.extractFallbackSubjectContour(
            pixels = pixels,
            width = w,
            height = h,
            innerLeft = 18,
            innerTop = 16,
            innerRight = 54,
            innerBottom = 50,
            targetVertexCount = 48,
            excludedRects = listOf(humanFaceRect)
        )
        assertTrue("Expected valid non-COCO pet contour, got ${pts.size} pts", pts.size >= 12)
        // Verify contour centroid sits cleanly inside the pet region (x >= 30), NOT pulled into the excluded human face!
        val avgX = pts.map { it.x }.average().toFloat()
        val avgY = pts.map { it.y }.average().toFloat()
        assertTrue("Pet contour centroid x=$avgX should stay in pet body (>= 33)", avgX >= 33f)
        assertTrue("Pet contour centroid y=$avgY should stay in pet body (>= 28)", avgY >= 28f)
    }

    @Test
    fun yoloSceneAnimalVetoAndCatSpeciesDisambiguation_stopsCatDetectedAsHumanOrDog() {
        val catBody = PersonMemoryEngine.FaceBox(0.16f, 0.36f, 0.80f, 0.72f)
        val catFace = PersonMemoryEngine.FaceBox(0.28f, 0.43f, 0.56f, 0.60f)
        val catScene = listOf(
            SemanticSegmentationEngine.SceneAnimal(catBody, score = 0.76f, cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT)
        )
        // Dim cat's face inside YOLOv8n-seg cat instance with zero person instances -> HARD VETO as human!
        assertTrue(
            "Cat face inside YOLOv8n-seg cat box without any person must be hard-vetoed from People",
            SemanticSegmentationEngine.isCandidateInsideAnimalWithoutPerson(
                faceBox = catFace,
                animals = catScene,
                persons = emptyList()
            )
        )

        // Real human face standing above a held parrot with confident YOLOv8n-seg person -> PROTECTED!
        val personBox = PersonMemoryEngine.FaceBox(0.38f, 0.35f, 0.88f, 0.92f)
        val humanFace = PersonMemoryEngine.FaceBox(0.45f, 0.40f, 0.74f, 0.59f)
        val parrotBox = PersonMemoryEngine.FaceBox(0.16f, 0.52f, 0.52f, 0.74f)
        assertFalse(
            "Human face wrapped by confident YOLOv8n-seg person must never be vetoed by nearby bird",
            SemanticSegmentationEngine.isCandidateInsideAnimalWithoutPerson(
                faceBox = humanFace,
                animals = listOf(SemanticSegmentationEngine.SceneAnimal(parrotBox, 0.82f, SemanticSegmentationEngine.COCO_CLASS_BIRD)),
                persons = listOf(SemanticSegmentationEngine.ScenePerson(personBox, 0.88f))
            )
        )

        // Dim indoor cat: ImageNet splits mass between dog breeds (0.36) and cat (0.28), while YOLOv8n-seg
        // explicitly detected COCO_CLASS_CAT (0.68) -> MUST resolve cleanly as CAT (never DOG!).
        val dimCatProbs = FloatArray(1000).apply {
            this[281] = 0.18f // tabby
            this[285] = 0.10f // Egyptian cat
            this[151] = 0.20f // Chihuahua
            this[258] = 0.16f // Samoyed
        }
        val dimCatDet = PetRecognitionEngine.detectDomesticPet(
            probs = dimCatProbs,
            analysis = AnimalTaxonomy.analyze(dimCatProbs),
            mlKitLabels = listOf("Cat" to 0.62f, "Pet" to 0.70f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.68f
        )
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, dimCatDet?.species)
        val lowLight = FloatArray(1000).apply { this[281] = 0.03f }
        val repeatedCat = PetRecognitionEngine.detectDomesticPet(lowLight, AnimalTaxonomy.analyze(lowLight),
            emptyList(), isLocalizedCrop = true, semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.78f, repeatedInstance = true)
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, repeatedCat?.species)
        val wildlife = PetRecognitionEngine.detectDomesticPet(lowLight, AnimalTaxonomy.analyze(lowLight),
            listOf("tiger" to 0.9f), isLocalizedCrop = true, semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.78f, repeatedInstance = true)
        assertNull(wildlife)

        // AnimalTaxonomy whole-photo animal close-up veto must NOT be defeated by geometry-only neuralBoost!
        val wholeCatProbs = FloatArray(1000).apply { this[281] = 0.78f }
        val cropMuzzleProbs = FloatArray(1000).apply { this[281] = 0.20f }
        assertTrue(
            "Cat muzzle crop inside overwhelmingly feline photo must be vetoed even with high BlazeFace geometry score",
            AnimalTaxonomy.isNonHumanFace(
                crop = AnimalTaxonomy.analyze(cropMuzzleProbs),
                wholePhoto = AnimalTaxonomy.analyze(wholeCatProbs),
                mlKitHumanConfidence = 0f,
                hasMlKitCropLabels = true,
                neuralFaceConfidence = 0.82f,
                yoloPersonScore = 0f
            )
        )
    }

    @Test
    fun figurineFunkoPopAndAnimeStatueVetoes_blockCollectiblesWhileKeepingRealCosplayers() {
        // 1. Funko Pop on shelf with high ML Kit 4-landmark geometry score (0.78) and YOLOv8n person=0 -> VETOED!
        assertTrue(
            "Funko Pop vinyl figurine must be vetoed even when face detector sees 4 landmarks",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Toy" to 0.76f, "Plastic" to 0.68f, "Face" to 0.64f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = listOf("Toy" to 0.84f, "Action figure" to 0.72f, "Plant" to 0.65f),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.78f,
                yoloPersonScore = 0f
            )
        )

        // 2. Blue-haired anime figurine (Rimuru) on shelf with Hair/Anime/Doll cues and weak/absent YOLOv8n person -> VETOED!
        assertTrue(
            "Anime figurine on collectible shelf must be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Hair" to 0.72f, "Anime" to 0.66f, "Fictional character" to 0.58f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = listOf("Action figure" to 0.80f, "Figurine" to 0.75f, "Toy" to 0.78f, "Robot" to 0.62f),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.82f,
                yoloPersonScore = 0.30f
            )
        )

        // 3. Real pink-wig cosplayer standing beside Corné (confident YOLOv8n person=0.86 + living human skin) -> KEPT!
        assertFalse(
            "Real human cosplayer wearing a pink anime wig with confident YOLOv8n person must NEVER be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Skin" to 0.88f, "Person" to 0.82f, "Smile" to 0.74f, "Anime" to 0.54f),
                cropImageNetLabels = listOf("wig" to 0.24f),
                wholePhotoMlKitLabels = listOf("People" to 0.88f, "Person" to 0.85f, "Event" to 0.76f, "Cosplay" to 0.70f),
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.88f,
                yoloPersonScore = 0.86f
            )
        )
    }

    @Test
    fun colorGuidedAnimalMaskRefiner_snapsOffCyanCatBedRimAndHumanHandWhileKeepingDarkCatIntact() {
        val w = 48
        val h = 48
        val total = w * h

        // Scenario A: Gray tabby cat in center (x=10..30, y=10..32) + coarse YOLOv8n bleed onto bright cyan bed rim (x=31..40)!
        val catAnimal = FloatArray(total)
        val catPerson = FloatArray(total)
        val catOther = FloatArray(total)
        val catRgb = IntArray(total)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val isCat = x in 10..30 && y in 10..32
                val isCyanRim = x in 31..44 && y in 8..38
                catRgb[idx] = when {
                    isCat -> (0xFF shl 24) or (122 shl 16) or (120 shl 8) or 118 // neutral gray fur
                    isCyanRim -> (0xFF shl 24) or (92 shl 16) or (202 shl 8) or 232 // bright cyan bed rim
                    else -> (0xFF shl 24) or (135 shl 16) or (115 shl 8) or 95 // warm tan inner cushion
                }
                catAnimal[idx] = when {
                    isCat -> 0.88f
                    x in 31..36 && y in 12..30 -> 0.58f // coarse YOLOv8n mask bleed onto cyan rim!
                    else -> 0.05f
                }
            }
        }
        val refinedCat = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(
            animalProbs = catAnimal,
            personProbs = catPerson,
            otherAnimalProbs = catOther,
            rgbPixels = catRgb,
            width = w,
            height = h
        )
        assertTrue("Sure gray cat fur interior must stay strongly foreground", refinedCat[20 * w + 20] >= 0.80f)
        assertTrue(
            "Bright cyan bed rim bleed must be cleanly trimmed below contour threshold (< 0.45), was ${refinedCat[20 * w + 34]}",
            refinedCat[20 * w + 34] < 0.45f
        )

        // Scenario B: Green parrot perched on warm beige human hand (personProb=0.56, animalProb=0.58)
        val birdAnimal = FloatArray(total)
        val birdPerson = FloatArray(total)
        val birdRgb = IntArray(total)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val isParrot = x in 12..34 && y in 8..24
                val isHand = x in 12..36 && y in 25..42
                birdRgb[idx] = when {
                    isParrot -> (0xFF shl 24) or (62 shl 16) or (168 shl 8) or 58 // emerald green feathers
                    isHand -> (0xFF shl 24) or (204 shl 16) or (158 shl 8) or 134 // warm beige human skin
                    else -> (0xFF shl 24) or (140 shl 16) or (146 shl 8) or 152 // neutral window background
                }
                birdAnimal[idx] = when {
                    isParrot -> 0.90f
                    isHand -> 0.58f // bleed onto hand
                    else -> 0.04f
                }
                birdPerson[idx] = if (isHand) 0.56f else 0.05f
            }
        }
        val refinedBird = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(
            animalProbs = birdAnimal,
            personProbs = birdPerson,
            otherAnimalProbs = FloatArray(total),
            rgbPixels = birdRgb,
            width = w,
            height = h
        )
        assertTrue("Green parrot body must stay strongly foreground", refinedBird[16 * w + 22] >= 0.82f)
        assertTrue("Human hand under parrot must be cleanly carved out (< 0.20)", refinedBird[32 * w + 22] < 0.20f)

        // Scenario C: Dark cat on dark floor (similar dark colors) must NEVER lose its body!
        val darkAnimal = FloatArray(total)
        val darkRgb = IntArray(total)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val isCat = x in 12..34 && y in 12..34
                darkRgb[idx] = if (isCat) {
                    (0xFF shl 24) or (38 shl 16) or (38 shl 8) or 42
                } else {
                    (0xFF shl 24) or (46 shl 16) or (44 shl 8) or 48
                }
                darkAnimal[idx] = if (isCat) 0.86f else 0.06f
            }
        }
        val refinedDark = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(
            animalProbs = darkAnimal,
            personProbs = FloatArray(total),
            otherAnimalProbs = FloatArray(total),
            rgbPixels = darkRgb,
            width = w,
            height = h
        )
        assertTrue("Dark cat on dark rug must remain intact (>= 0.80)", refinedDark[22 * w + 22] >= 0.80f)

        // Scenario D: Bayes color purity prevents high-prob cyan bleed (0.86) from polluting fgProtos!
        catAnimal[20 * w + 32] = 0.86f
        catAnimal[21 * w + 32] = 0.86f
        catAnimal[22 * w + 32] = 0.86f
        val refinedHighProbBleed = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(
            animalProbs = catAnimal,
            personProbs = FloatArray(total),
            otherAnimalProbs = FloatArray(total),
            rgbPixels = catRgb,
            width = w,
            height = h
        )
        assertTrue(
            "High-prob alien cyan bleed must still be trimmed below contour threshold (< 0.45), was ${refinedHighProbBleed[21 * w + 32]}",
            refinedHighProbBleed[21 * w + 32] < 0.45f
        )
    }

    @Test
    fun peerParrotRescue_detectsSecondPartiallyOccludedParrotWhileBlockingWildBirds() {
        // Second green parrot partially tucked on Corné's shoulder: modest parrotMass=0.29, COCO_CLASS_BIRD=0.34
        val partialParrotProbs = FloatArray(1000).apply {
            this[90] = 0.29f // lorikeet
            this[841] = 0.18f // sweatshirt behind bird
        }
        val rescued = PetRecognitionEngine.detectDomesticPet(
            probs = partialParrotProbs,
            analysis = AnimalTaxonomy.analyze(partialParrotProbs),
            mlKitLabels = listOf("Bird" to 0.55f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_BIRD,
            semanticScore = 0.34f,
            hasConfirmedSameSpeciesPeer = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.BIRD, rescued?.species)

        // Wild non-parrot bird (seagull/duck) MUST still be strictly rejected even with peer flag!
        val wildBirdProbs = FloatArray(1000).apply {
            this[97] = 0.55f // drake / wild duck
            this[90] = 0.10f
        }
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = wildBirdProbs,
                analysis = AnimalTaxonomy.analyze(wildBirdProbs),
                mlKitLabels = listOf("Bird" to 0.85f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_BIRD,
                semanticScore = 0.72f,
                hasConfirmedSameSpeciesPeer = true
            )
        )
    }

    @Test
    fun personGuidedUnmatchedHeadTiles_recoversHuggingBeachPartnerAndStandingHarborMan() {
        // 1. Two women hugging on beach merged into one wide YOLOv8n person box, only right woman detected
        val mergedCouple = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.42f, 0.44f, 0.76f, 0.88f),
            score = 0.88f
        )
        val rightWomanFace = PersonMemoryEngine.FaceBox(0.62f, 0.49f, 0.69f, 0.57f)
        val coupleTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
            persons = listOf(mergedCouple),
            existingFaceBoxes = listOf(rightWomanFace),
            imageWidth = 1000,
            imageHeight = 1000
        )
        assertEquals("Empty left half of hugging couple box must produce a targeted head rescue tile", 1, coupleTiles.size)
        assertTrue("Rescue tile must cover left woman's head (x ~ 550)", coupleTiles[0].left <= 480 && coupleTiles[0].right >= 600)

        // 2. Standing harbor man looking slightly down at vintage car (unmatched person box)
        val harborMan = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.54f, 0.28f, 0.72f, 0.58f),
            score = 0.82f
        )
        val harborTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
            persons = listOf(harborMan),
            existingFaceBoxes = listOf(PersonMemoryEngine.FaceBox(0.24f, 0.30f, 0.31f, 0.37f)),
            imageWidth = 1000,
            imageHeight = 1200
        )
        assertEquals(1, harborTiles.size)
        assertTrue("Rescue tile must frame harbor man's head", harborTiles[0].left <= 540 && harborTiles[0].right >= 720)

        // 3. Downward-gazing face (-36° pitch looking at vintage car) passes group face geometry gate
        assertTrue(
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 570f, bboxTop = 300f, bboxRight = 626f, bboxBottom = 364f,
                imageWidthPx = 1000f, eulerY = -12f, eulerX = -36f,
                eyeA = FaceClusteringEngine.Point2D(584f, 322f),
                eyeB = FaceClusteringEngine.Point2D(612f, 322f),
                nose = FaceClusteringEngine.Point2D(598f, 338f),
                mouth = FaceClusteringEngine.Point2D(598f, 352f),
                hasClassification = true,
                minFacePx = 36f,
                isGroupPhoto = true,
                imageHeightPx = 1200f
            )
        )
    }

    @Test
    fun motionBlurGateAndForegroundSalience_rejectConventionPassersbyWhileKeepingBacklitBeachWoman() {
        // 1. Heavily motion-blurred woman walking across right edge (medium-large 10.5% width, low edge acuity & sharpness) -> DROPPED!
        assertTrue(
            "Heavily motion-blurred right-edge walker must be dropped by blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 105f, faceHeightPx = 122f, imageWidthPx = 1000f,
                sharpnessScore = 7.4f, contrastScore = 34f, isGroupPhoto = true,
                imageHeightPx = 1333f, edgeAcuityScore = 15.8f
            )
        )

        // 2. Crisp backlit beach woman with glasses (small 5.2% width, modest shadow contrast 16.5, sharp edges 25.5) -> KEPT!
        assertFalse(
            "Crisp backlit beach woman with glasses must survive blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 52f, faceHeightPx = 60f, imageWidthPx = 1000f,
                sharpnessScore = 11.4f, contrastScore = 16.5f, isGroupPhoto = true,
                imageHeightPx = 750f, edgeAcuityScore = 25.5f
            )
        )

        // 3. Convention hall salience: Corné + pink-wig cosplayer stay PRIMARY_SUBJECT while BOTH the small
        //    background guy behind Corné's shoulder AND the motion-blurred right-edge walker become BACKGROUND_PASSERBY!
        val conventionSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = PersonMemoryEngine.FaceBox(0.52f, 0.42f, 0.62f, 0.50f), // Corné
                    sharpnessScore = 22f,
                    edgeAcuityScore = 44f,
                    matchedPersonHeight = 0.42f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1,
                    box = PersonMemoryEngine.FaceBox(0.41f, 0.46f, 0.51f, 0.54f), // Pink-wig cosplayer
                    sharpnessScore = 20f,
                    edgeAcuityScore = 40f,
                    matchedPersonHeight = 0.36f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2,
                    box = PersonMemoryEngine.FaceBox(0.70f, 0.45f, 0.752f, 0.495f), // Small bg guy behind shoulder
                    sharpnessScore = 14f,
                    edgeAcuityScore = 28f,
                    matchedPersonHeight = 0.14f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 3,
                    box = PersonMemoryEngine.FaceBox(0.86f, 0.47f, 0.965f, 0.56f), // Motion-blurred right-edge walker
                    sharpnessScore = 10.5f,
                    edgeAcuityScore = 20f,
                    matchedPersonHeight = 0.30f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, conventionSalience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, conventionSalience[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, conventionSalience[2])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, conventionSalience[3])
    }

    @Test
    fun recognitionLearningUpgrades_1_to_7_prototypeBankConsensusCalibrationRepulsionSocialGraphAndMaskedPets() {
        fun basis512(vararg entries: Pair<Int, Float>): FloatArray {
            val v = FloatArray(512)
            for ((idx, w) in entries) v[idx] = w
            return FaceClusteringEngine.l2Normalize(v)
        }

        // ── #1: 32-Prototype Bank + Top-K Consensus Bonus (512-dim ArcFace #7) ──
        assertEquals(32, FaceClusteringEngine.MAX_PROTOTYPES_PER_PERSON)
        assertEquals(24, FaceClusteringEngine.MAX_PROTOTYPES_PER_PET)
        var bank = emptyList<FaceClusteringEngine.FacePrototype>()
        for (k in 0 until 32) {
            bank = FaceClusteringEngine.updatePrototypeBank(
                existing = bank,
                newEmbedding = basis512(k to 1f),
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                photoEpochMs = 1_700_000_000_000L + k * 86_400_000L
            )
        }
        assertEquals("Human prototype bank must expand up to 32 distinct looks", 32, bank.size)
        val roundTrippedProtos = FaceClusteringEngine.decodePrototypes(FaceClusteringEngine.encodePrototypes(bank))
        assertEquals("All 32 prototypes must survive binary encode/decode", 32, roundTrippedProtos.size)

        // Tough candid shot with rawSim ~ 0.445 against 4 prototypes (just below 0.46 ArcFace base):
        // 1-prototype cluster rejects, while rich 4-prototype established cluster matches via Top-K consensus!
        val p1 = basis512(0 to 0.72f, 1 to 0.69f)
        val p2 = basis512(0 to 0.72f, 2 to 0.69f)
        val p3 = basis512(0 to 0.72f, 3 to 0.69f)
        val p4 = basis512(0 to 0.72f, 4 to 0.69f)
        // Query shares dim 0 with all 4 prototypes -> dot ~ 0.445 with each prototype
        val toughQuery = basis512(0 to 0.62f, 50 to 0.785f)
        val singleProtoSim = FaceClusteringEngine.cosineSimilarity(toughQuery, p1)
        assertTrue("Query raw sim should be right below 0.46 ArcFace base: $singleProtoSim", singleProtoSim in 0.43f..0.455f)

        val sparseCandidate = FaceClusteringEngine.ClusterCandidate(
            personId = "p_sparse",
            centroid = p1,
            sampleCount = 3,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(p1, sampleCount = 3))
        )
        assertNull(
            "Sparse 1-prototype cluster must NOT match tough 0.445 query without consensus",
            FaceClusteringEngine.findBestMatchingCluster(toughQuery, listOf(sparseCandidate), requireAmbiguityMargin = false)
        )
        val richCandidate = FaceClusteringEngine.ClusterCandidate(
            personId = "p_rich",
            centroid = p1,
            sampleCount = 24,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(p1, sampleCount = 6),
                FaceClusteringEngine.FacePrototype(p2, sampleCount = 6),
                FaceClusteringEngine.FacePrototype(p3, sampleCount = 6),
                FaceClusteringEngine.FacePrototype(p4, sampleCount = 6)
            )
        )
        val consensusHit = FaceClusteringEngine.findBestMatchingCluster(toughQuery, listOf(richCandidate), requireAmbiguityMargin = false)
        assertNotNull("Rich 24-photo multi-prototype cluster must match via Top-K consensus + calibration", consensusHit)
        assertEquals("p_rich", consensusHit!!.personId)

        // ── #2: Per-Person Adaptive Threshold Self-Calibration (Unique vs Twin Rival) ──
        val twinA = FaceClusteringEngine.ClusterCandidate(
            personId = "twin_a",
            centroid = basis512(10 to 0.90f, 11 to 0.436f),
            sampleCount = 20,
            isNamed = true,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(basis512(10 to 0.90f, 11 to 0.436f), sampleCount = 10),
                FaceClusteringEngine.FacePrototype(basis512(10 to 0.88f, 12 to 0.475f), sampleCount = 10)
            )
        )
        val twinB = FaceClusteringEngine.ClusterCandidate(
            personId = "twin_b",
            centroid = basis512(10 to 0.50f, 13 to 0.866f), // ~0.45 sim to twinA (close sibling rival on 512d!)
            sampleCount = 18,
            isNamed = true,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(basis512(10 to 0.50f, 13 to 0.866f), sampleCount = 18))
        )
        val calibrations = FaceClusteringEngine.computeClusterCalibrations(listOf(richCandidate, twinA, twinB))
        assertTrue(
            "Unique diverse cluster with no close rival must relax threshold (delta < 0): ${calibrations["p_rich"]}",
            (calibrations["p_rich"]?.thresholdDelta ?: 0f) < -0.01f
        )
        assertTrue(
            "Cluster with close look-alike rival must tighten threshold (delta > 0): ${calibrations["twin_a"]}",
            (calibrations["twin_a"]?.thresholdDelta ?: 0f) > 0.015f
        )
        assertTrue(
            "Cluster with close look-alike rival must add extra ambiguity margin: ${calibrations["twin_a"]}",
            (calibrations["twin_a"]?.extraAmbiguityMargin ?: 0f) > 0.01f
        )

        // ── #3: Hard-Negative Prototype Repulsion ──
        val aliceVec = basis512(20 to 0.88f, 21 to 0.475f)
        val lookAlikeBob1 = basis512(20 to 0.58f, 22 to 0.815f) // shares 0.51 with Alice!
        val lookAlikeBob2 = basis512(20 to 0.55f, 22 to 0.835f) // another photo of Bob (~0.998 to Bob1, ~0.484 to Alice!)
        val realAliceShot = basis512(20 to 0.86f, 21 to 0.51f)  // real Alice (~0.999 to Alice, ~0.50 to Bob1)

        val negBank = FaceClusteringEngine.updateNegativePrototypeBank(emptyList(), lookAlikeBob1)
        val decodedNegs = FaceClusteringEngine.decodeNegativePrototypes(FaceClusteringEngine.encodeNegativePrototypes(negBank))
        assertEquals(1, decodedNegs.size)

        val aliceWithRepulsion = FaceClusteringEngine.ClusterCandidate(
            personId = "alice",
            centroid = aliceVec,
            sampleCount = 10,
            isNamed = true,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(aliceVec, sampleCount = 10)),
            negativePrototypes = decodedNegs
        )
        assertNull(
            "Rejecting Bob1 must actively repel Bob2 from Alice's cluster",
            FaceClusteringEngine.findBestMatchingCluster(lookAlikeBob2, listOf(aliceWithRepulsion), requireAmbiguityMargin = false)
        )
        val aliceRealMatch = FaceClusteringEngine.findBestMatchingCluster(realAliceShot, listOf(aliceWithRepulsion), requireAmbiguityMargin = false)
        assertNotNull("Genuine Alice photo must still match cleanly despite Bob repulsion", aliceRealMatch)
        assertEquals("alice", aliceRealMatch!!.personId)

        // Hard-negative must also block auto-consolidation with Bob's cluster
        val bobCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "bob",
            centroid = lookAlikeBob2,
            sampleCount = 2,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(lookAlikeBob2, sampleCount = 2))
        )
        assertTrue(
            "Hard-negative repulsion must prevent auto-consolidation between Alice and rejected look-alike Bob",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(aliceWithRepulsion, bobCluster)).isEmpty()
        )

        // ── #5: Adult Social-Graph Co-Occurrence Learning + 2-Pass Group Photo Propagation ──
        val corneVec = basis512(30 to 1f)
        val partnerVec = basis512(31 to 1f)
        val corneCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "corne",
            centroid = corneVec,
            sampleCount = 30,
            isNamed = true,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(corneVec, sampleCount = 30)),
            companionAdultCounts = mapOf("partner" to 12)
        )
        val partnerCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "partner",
            centroid = partnerVec,
            sampleCount = 15,
            isNamed = true,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(partnerVec, sampleCount = 15)),
            companionAdultCounts = mapOf("corne" to 12)
        )
        // Borderline sunglasses shot of partner (~0.45 raw sim — just shy of 0.46 solo, passes with +0.016 social prior!)
        val partnerSunglasses = basis512(31 to 0.45f, 32 to 0.893f)
        assertNull(
            "Borderline 0.45 partner shot alone without companion should stay unassigned",
            FaceClusteringEngine.findBestMatchingCluster(partnerSunglasses, listOf(corneCluster, partnerCluster))
        )
        val groupAssigned = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(faceIndex = 0, embedding = corneVec, qualityScore = 0.9f),
                FaceClusteringEngine.PhotoFaceForAssignment(faceIndex = 1, embedding = partnerSunglasses, qualityScore = 0.7f)
            ),
            candidates = listOf(corneCluster, partnerCluster)
        )
        assertEquals("Pass 1 must lock Corné cleanly", "corne", groupAssigned[0]?.personId)
        assertEquals(
            "Pass 2 must propagate Corné into coOccurringAdultIds and unlock frequent companion Partner!",
            "partner",
            groupAssigned[1]?.personId
        )

        // ── #4: Face-Level Retroactive Pulling & Borderline Possible Matches ──
        val strandedStrongFace = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "f_strong",
            itemId = "photo_strong",
            sourcePersonId = "unnamed_small",
            embedding = basis512(30 to 0.65f, 40 to 0.76f), // strong 0.65 ArcFace match to Corné
            qualityScore = 0.8f
        )
        val borderlineFace = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "f_border",
            itemId = "photo_border",
            sourcePersonId = "unnamed_border",
            embedding = basis512(30 to 0.41f, 41 to 0.912f), // gray-zone 0.41 match -> Review possible matches!
            qualityScore = 0.75f
        )
        val unnamedSmallCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "unnamed_small",
            centroid = strandedStrongFace.embedding,
            sampleCount = 1,
            photoIds = setOf("photo_strong")
        )
        val unnamedBorderCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "unnamed_border",
            centroid = borderlineFace.embedding,
            sampleCount = 1,
            photoIds = setOf("photo_border")
        )
        val allGroup = listOf(corneCluster, partnerCluster, unnamedSmallCluster, unnamedBorderCluster)
        val retroPulls = FaceClusteringEngine.findRetroactiveFacesForAnchor(
            anchor = corneCluster,
            allClusters = allGroup,
            candidateFaces = listOf(strandedStrongFace, borderlineFace)
        )
        assertEquals("Retroactive sweep must pull unmistakable strong face only", listOf("f_strong"), retroPulls.map { it.faceId })

        val possibleReviews = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = corneCluster,
            allClusters = allGroup,
            candidateFaces = listOf(borderlineFace)
        )
        assertEquals("Borderline gray-zone match must surface in Review possible matches", listOf("f_border"), possibleReviews.map { it.faceId })

        // ── #6: Background-Free Masked LAB Coat + Illumination Invariance + 480-dim Deep Pet Re-ID ──
        fun packRgb(r: Int, g: Int, b: Int): Int =
            (0xFF shl 24) or ((r.coerceIn(0, 255)) shl 16) or ((g.coerceIn(0, 255)) shl 8) or (b.coerceIn(0, 255))

        val w = 48
        val h = 48
        val catMask = FloatArray(w * h)
        val catOnCyanBed = IntArray(w * h)
        val catOnGreenGrassWarmLamp = IntArray(w * h)
        val gingerCatOnCyanBed = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dx = (x - 24f) / 14f
                val dy = (y - 24f) / 14f
                val insideCat = (dx * dx + dy * dy) <= 1f
                catMask[y * w + x] = if (insideCat) 0.95f else 0.02f
                if (insideCat) {
                    // Gray-and-white tuxedo tabby cat (dark gray head/top, crisp white chest/bottom)
                    val isChest = y >= 26
                    val baseR = if (isChest) 212 else 98
                    val baseG = if (isChest) 212 else 98
                    val baseB = if (isChest) 214 else 102
                    catOnCyanBed[y * w + x] = packRgb(baseR, baseG, baseB)
                    // Same cat under warm yellow indoor lamp (R*1.16, G*1.02, B*0.76)
                    catOnGreenGrassWarmLamp[y * w + x] = packRgb((baseR * 1.16f).toInt(), (baseG * 1.02f).toInt(), (baseB * 0.76f).toInt())
                    // Distinct vivid orange ginger cat
                    gingerCatOnCyanBed[y * w + x] = packRgb(222, 122, 42)
                } else {
                    catOnCyanBed[y * w + x] = packRgb(40, 210, 235)             // bright cyan cat bed
                    catOnGreenGrassWarmLamp[y * w + x] = packRgb(35, 195, 45)   // bright green grass
                    gingerCatOnCyanBed[y * w + x] = packRgb(40, 210, 235)       // same cyan cat bed!
                }
            }
        }
        val coatCyan = PetRecognitionEngine.computeMaskedLabCoatDescriptor(catOnCyanBed, w, h, catMask, w, h)
        val coatWarmGrass = PetRecognitionEngine.computeMaskedLabCoatDescriptor(catOnGreenGrassWarmLamp, w, h, catMask, w, h)
        val coatGinger = PetRecognitionEngine.computeMaskedLabCoatDescriptor(gingerCatOnCyanBed, w, h, catMask, w, h)
        val sameCatSim = FaceClusteringEngine.cosineSimilarity(coatCyan, coatWarmGrass)
        val diffCatSim = FaceClusteringEngine.cosineSimilarity(coatCyan, coatGinger)
        assertTrue("Masked LAB coat must keep same cat tightly aligned across cyan bed vs warm grass ($sameCatSim)", sameCatSim >= 0.88f)
        assertTrue("Masked LAB coat must clearly separate gray/white tabby from ginger cat on identical cyan bed ($sameCatSim vs $diffCatSim)", sameCatSim > diffCatSim + 0.25f)

        // Verify PetVisualEmbeddingEngine 1024 -> 256 Johnson-Lindenstrauss projection preserves cosine geometry
        val rawA = FloatArray(1024) { if (it % 4 == 0) 1f else 0f }
        val rawANoisy = FloatArray(1024) { if (it % 4 == 0) 0.95f else if (it % 17 == 0) 0.25f else 0f }
        val rawB = FloatArray(1024) { if (it % 4 == 1) 1f else 0f }
        val projA = PetVisualEmbeddingEngine.projectToCompactSubspace(rawA, PetRecognitionEngine.PET_VISUAL_SLOTS)
        val projANoisy = PetVisualEmbeddingEngine.projectToCompactSubspace(rawANoisy, PetRecognitionEngine.PET_VISUAL_SLOTS)
        val projB = PetVisualEmbeddingEngine.projectToCompactSubspace(rawB, PetRecognitionEngine.PET_VISUAL_SLOTS)
        assertEquals(PetRecognitionEngine.PET_VISUAL_SLOTS, projA.size)
        val projSame = FaceClusteringEngine.cosineSimilarity(projA, projANoisy)
        val projOrtho = FaceClusteringEngine.cosineSimilarity(projA, projB)
        assertTrue("JL projection must preserve same-vector similarity ($projSame)", projSame >= 0.88f)
        assertTrue("JL projection must preserve orthogonality ($projOrtho)", projOrtho < 0.25f)

        // Verify 480-dim deep pet embedding matches cleanly and respects hard-negative repulsion
        val catProbs = FloatArray(1000).apply { this[281] = 0.85f }
        val deepMuis1 = PetRecognitionEngine.buildDeepPetEmbedding(
            PetRecognitionEngine.PetSpecies.CAT, catProbs, coatCyan,
            PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(catOnCyanBed, w, h, catMask, w, h),
            projA
        )
        val deepMuis2 = PetRecognitionEngine.buildDeepPetEmbedding(
            PetRecognitionEngine.PetSpecies.CAT, catProbs, coatWarmGrass,
            PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(catOnGreenGrassWarmLamp, w, h, catMask, w, h),
            projANoisy
        )
        val deepOtherCat = PetRecognitionEngine.buildDeepPetEmbedding(
            PetRecognitionEngine.PetSpecies.CAT, catProbs, coatGinger,
            PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(gingerCatOnCyanBed, w, h, catMask, w, h),
            projB
        )
        assertEquals(PetRecognitionEngine.PET_DEEP_EMBEDDING_DIM, deepMuis1.size)
        val muisCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "muis",
            centroid = deepMuis1,
            sampleCount = 4,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(deepMuis1, sampleCount = 4))
        )
        val muisMatch = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.CAT,
            embedding = deepMuis2,
            candidates = listOf(muisCluster)
        )
        assertNotNull("480-dim deep masked pet Re-ID must match Muis across cyan bed & warm grass", muisMatch)
        assertEquals("muis", muisMatch!!.personId)
        assertNull(
            "480-dim deep masked pet Re-ID must reject distinct ginger cat even on the same cyan bed",
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = deepOtherCat,
                candidates = listOf(muisCluster)
            )
        )
    }

    @Test
    fun speedAndBatteryOptimizations_skipPureNonSubjectSegmentationAndPaceThermalLoad() {
        // 1. Pure non-subject scenes (food, receipts, landscapes, cars, plants) skip heavy 640x640 YOLOv8n-seg
        val emptyProbs = FloatArray(1000)
        val noAnimal = AnimalTaxonomy.analyze(emptyProbs)
        assertFalse(
            "Pure food plate with 0 faces & 0 animal mass should skip heavy YOLOv8n-seg",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = listOf("Food" to 0.92f, "Dish" to 0.85f, "Tableware" to 0.71f),
                wholeAnimal = noAnimal
            )
        )
        assertFalse(
            "Pure mountain sunset landscape with 0 human/pet cues should skip heavy YOLOv8n-seg",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = listOf("Sky" to 0.90f, "Mountain" to 0.84f, "Sunset" to 0.78f),
                wholeAnimal = noAnimal
            )
        )
        assertFalse(
            "Pure receipt/screenshot should skip heavy YOLOv8n-seg",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = listOf("Document" to 0.88f, "Text" to 0.82f),
                wholeAnimal = noAnimal
            )
        )

        // 2. ANY human, clothing, beach, pet, face, child burst, or animal mass MUST still run YOLOv8n-seg!
        assertTrue(
            "Detected face must ALWAYS run scene segmentation",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 1,
                rawMlLabels = listOf("Food" to 0.90f),
                wholeAnimal = noAnimal
            )
        )
        assertTrue(
            "Scenic beach photo with clothing/beach cue must NEVER skip scene segmentation",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = listOf("Sky" to 0.90f, "Beach" to 0.76f, "Clothing" to 0.45f),
                wholeAnimal = noAnimal
            )
        )
        val slightCatProbs = FloatArray(1000).apply { this[281] = 0.08f }
        assertTrue(
            "Any ImageNet animal mass >= 0.05 must run scene segmentation even on a bed/room scene",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = listOf("Bed" to 0.88f, "Room" to 0.72f),
                wholeAnimal = AnimalTaxonomy.analyze(slightCatProbs)
            )
        )
        assertTrue(
            "Empty/unknown ML labels must safely run scene segmentation",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = emptyList(),
                wholeAnimal = noAnimal
            )
        )
        assertTrue(
            "Nearby child burst hint must run scene segmentation",
            SmartRecognitionManager.shouldRunSceneSegmentation(
                detectedFaceCount = 0,
                rawMlLabels = listOf("Room" to 0.85f),
                wholeAnimal = noAnimal,
                hasNearbyChildHint = true
            )
        )

        // 3. Thermal & battery-aware cooperative pacing
        assertEquals(
            "Cool device while charging runs at full speed (0ms delay)",
            0L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 0, isCharging = true, isPowerSaveMode = false, runningInBackground = true
            )
        )
        assertEquals(
            "Unplugged Battery Saver applies gentle 300ms throttle",
            300L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 0, isCharging = false, isPowerSaveMode = true, runningInBackground = true
            )
        )
        assertEquals(
            "Moderate thermal status unplugged applies 220ms cooldown",
            220L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 2, isCharging = false, isPowerSaveMode = false, runningInBackground = true
            )
        )
        assertEquals(
            "Severe thermal status in background returns pause sentinel (-1L)",
            SmartRecognitionManager.THERMAL_PAUSE_SENTINEL_MS,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 3, isCharging = false, isPowerSaveMode = false, runningInBackground = true
            )
        )
        assertTrue(
            "Severe thermal status in foreground cools down without abruptly aborting",
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 3, isCharging = false, isPowerSaveMode = false, runningInBackground = false
            ) >= 1000L
        )

        // 4. Multi-pass rotated + 7-tile face rescue fast-exit when all detectors confirm zero humans
        assertTrue(
            "Pure mountain landscape with 0 faces & 0 human cues skips 10-pass rotated/tiled rescue",
            SmartRecognitionManager.shouldSkipMultiPassFaceRescue(
                pass1CandidateCount = 0,
                forceDeepRescue = false,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasScenePersons = false,
                sceneRanAndFoundZeroPersons = false,
                hasNeonColorCast = false,
                rawMlLabels = listOf("Sky" to 0.90f, "Mountain" to 0.85f),
                wholeAnimal = noAnimal
            )
        )
        assertTrue(
            "Empty outdoor scene where YOLOv8n-seg ran and confirmed 0 persons skips 10-pass rescue",
            SmartRecognitionManager.shouldSkipMultiPassFaceRescue(
                pass1CandidateCount = 0,
                forceDeepRescue = false,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasScenePersons = false,
                sceneRanAndFoundZeroPersons = true,
                hasNeonColorCast = false,
                rawMlLabels = listOf("Beach" to 0.82f),
                wholeAnimal = noAnimal
            )
        )
        assertFalse(
            "Scene where YOLOv8n-seg found a person (e.g., beach sunset couple or cosplay) MUST run full rescue",
            SmartRecognitionManager.shouldSkipMultiPassFaceRescue(
                pass1CandidateCount = 0,
                forceDeepRescue = false,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasScenePersons = true,
                sceneRanAndFoundZeroPersons = false,
                hasNeonColorCast = false,
                rawMlLabels = listOf("Sky" to 0.90f, "Beach" to 0.82f),
                wholeAnimal = noAnimal
            )
        )
        assertFalse(
            "User-triggered deep Rescan or dark neon club lighting MUST NEVER skip multi-pass rescue",
            SmartRecognitionManager.shouldSkipMultiPassFaceRescue(
                pass1CandidateCount = 0,
                forceDeepRescue = false,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasScenePersons = false,
                sceneRanAndFoundZeroPersons = true,
                hasNeonColorCast = true,
                rawMlLabels = listOf("Room" to 0.80f),
                wholeAnimal = noAnimal
            )
        )
    }

    @Test
    fun darkRedLegoTowerPareidolia_isRejectedWhileRealNeonClubPortraitsSurvive() {
        // 1. Dark red-lit Lego Sauron tower spire: tiny 6% crop, extreme red color cast, YOLOv8n saw 0 persons,
        //    no ML Kit human cues -> MUST be rejected as pareidolia!
        assertTrue(
            "Dark red-lit Lego tower spire with zero YOLOv8n person must be rejected as pareidolia",
            FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = 0.062f,
                hasExtremeColorCast = true,
                yoloPersonScore = 0f,
                mlKitHumanConfidence = 0f,
                cropHumanCueMass = 0f,
                detectedByMlKit = false,
                hasClassification = false,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = 0.78f,
                isConfirmedHumanGroupScene = false,
                cropMeanLuma = 22f
            )
        )
        assertTrue(
            "Even single-detector ML Kit hallucination without classification on red-lit inanimate spire must be rejected",
            FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = 0.065f,
                hasExtremeColorCast = true,
                yoloPersonScore = 0f,
                mlKitHumanConfidence = 0f,
                cropHumanCueMass = 0f,
                detectedByMlKit = true,
                hasClassification = false,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = 0f,
                isConfirmedHumanGroupScene = false,
                cropMeanLuma = 35f
            )
        )

        // 2. Real neon/purple club portrait wrapped by YOLOv8n person (or confirmed by ML Kit human cues) -> KEPT!
        assertFalse(
            "Real purple club portrait with YOLOv8n person confirmation must survive cleanly",
            FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = 0.14f,
                hasExtremeColorCast = true,
                yoloPersonScore = 0.74f,
                mlKitHumanConfidence = 0.30f,
                cropHumanCueMass = 0f,
                detectedByMlKit = true,
                hasClassification = true,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = 0.82f,
                cropMeanLuma = 58f
            )
        )
        assertFalse(
            "Real neon close-up portrait with ML Kit human labels must survive even if YOLO missed",
            FaceClusteringEngine.isUnconfirmedDarkOrColorCastPareidolia(
                relWidth = 0.24f,
                hasExtremeColorCast = true,
                yoloPersonScore = 0f,
                mlKitHumanConfidence = 0.68f,
                cropHumanCueMass = 0f,
                detectedByMlKit = true,
                hasClassification = true,
                landmarkCompletenessCount = 4,
                neuralFaceConfidence = 0.84f,
                cropMeanLuma = 48f
            )
        )

        // 3. Dark red inanimate ML Kit labels & empty-label high inanimate mass with zero YOLO person -> VETOED!
        assertTrue(
            "Dark red tower/lighting crop without human cues or YOLO person must be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Darkness" to 0.78f, "Red" to 0.72f, "Tower" to 0.56f),
                cropImageNetLabels = listOf("beacon" to 0.28f),
                neuralFaceConfidence = 0.78f,
                yoloPersonScore = 0f
            )
        )
        val towerProbs = FloatArray(1000).apply { this[437] = 0.68f } // beacon/lighthouse inanimate object
        assertTrue(
            "High inanimate ImageNet crop with empty ML Kit labels and zero YOLO person must be vetoed",
            AnimalTaxonomy.isNonHumanFace(
                crop = AnimalTaxonomy.analyze(towerProbs),
                wholePhoto = null,
                mlKitHumanConfidence = 0f,
                hasMlKitCropLabels = false,
                neuralFaceConfidence = 0.78f,
                yoloPersonScore = 0f
            )
        )
    }

    @Test
    fun contrastInvariantBokehBlurAndConventionBystanders_areDroppedWhileSharpPortraitsSurvive() {
        // 1. Out-of-focus bokeh woman with black headband (high Sobel=34.9 & contrast=47.1 from headband,
        //    yet collapsed 2nd-derivative Laplacian=6.1 -> sharp/edge=0.175, sharp/contrast=0.130) -> DROPPED!
        assertTrue(
            "High-contrast bokeh background woman must be dropped by contrast-invariant blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 110f, faceHeightPx = 126f, imageWidthPx = 1280f,
                sharpnessScore = 6.1f, contrastScore = 47.1f, isGroupPhoto = true,
                imageHeightPx = 1600f, edgeAcuityScore = 34.9f
            )
        )
        assertTrue(
            "Saved high-contrast bokeh background woman avatar must be pruned on cleanup",
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 6.1f, contrast48 = 47.1f, edgeAcuity48 = 34.9f,
                bboxWidth = 0.09f, bboxHeight = 0.10f, qualityScore = 0.52f
            )
        )
        // 2. Out-of-focus blurry child face (sharp=7.1, contrast=39.7, edge=38.2 -> ratios 0.186 & 0.179) -> DROPPED!
        assertTrue(
            "Out-of-focus blurry child background face must be dropped",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 96f, faceHeightPx = 108f, imageWidthPx = 1280f,
                sharpnessScore = 7.1f, contrastScore = 39.7f, isGroupPhoto = true,
                imageHeightPx = 1600f, edgeAcuityScore = 38.2f
            )
        )
        assertTrue(
            "Saved out-of-focus blurry child avatar must be pruned on cleanup",
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 7.1f, contrast48 = 39.7f, edgeAcuity48 = 38.2f,
                bboxWidth = 0.08f, bboxHeight = 0.09f, qualityScore = 0.45f
            )
        )
        // 3. Motion-blurred right-edge convention walker (sharp=6.8, edge=19.0, horizontal smear gx90=9.5 vs gy90=21.0) -> DROPPED!
        assertTrue(
            "Motion-blurred right-edge convention walker must be dropped at blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 128f, faceHeightPx = 148f, imageWidthPx = 1280f,
                sharpnessScore = 6.8f, contrastScore = 16.1f, isGroupPhoto = true,
                imageHeightPx = 1700f, edgeAcuityScore = 19.0f,
                minAxisEdgeAcuity = 9.5f, maxAxisEdgeAcuity = 21.0f
            )
        )
        // 4. Real sharp named portraits (Raymond, Corné) -> KEPT cleanly!
        assertFalse(
            "Sharp portrait Raymond (sharp=11.5, contrast=37.9, edge=33.5) must pass blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 140f, faceHeightPx = 160f, imageWidthPx = 1280f,
                sharpnessScore = 11.5f, contrastScore = 37.9f, isGroupPhoto = false,
                imageHeightPx = 1600f, edgeAcuityScore = 33.5f
            )
        )
        assertFalse(
            "Sharp portrait Corné (sharp=13.5, contrast=42.4, edge=48.7) must survive saved avatar check",
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 13.5f, contrast48 = 42.4f, edgeAcuity48 = 48.7f,
                bboxWidth = 0.14f, bboxHeight = 0.16f, qualityScore = 0.72f
            )
        )
        // 5. Convention hall salience with realistic full-res measurements: Corné & Sara stay PRIMARY_SUBJECT,
        //    while BOTH the small turned-away background guy behind Corné AND the right-edge walker become BACKGROUND_PASSERBY!
        val salience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = PersonMemoryEngine.FaceBox(0.52f, 0.43f, 0.618f, 0.495f),
                    sharpnessScore = 14.5f, edgeAcuityScore = 31.9f, matchedPersonHeight = 0.39f, absEulerY = 4f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1, box = PersonMemoryEngine.FaceBox(0.415f, 0.465f, 0.512f, 0.525f),
                    sharpnessScore = 12.8f, edgeAcuityScore = 26.3f, matchedPersonHeight = 0.35f, absEulerY = 7f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2, box = PersonMemoryEngine.FaceBox(0.705f, 0.455f, 0.761f, 0.495f),
                    sharpnessScore = 12.9f, edgeAcuityScore = 24.8f, matchedPersonHeight = 0.22f, absEulerY = 28f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 3, box = PersonMemoryEngine.FaceBox(0.86f, 0.475f, 0.96f, 0.535f),
                    sharpnessScore = 9.0f, edgeAcuityScore = 19.0f, matchedPersonHeight = 0.28f, absEulerY = 20f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, salience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, salience[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, salience[2])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, salience[3])
    }

    @Test
    fun birdZoomLocalizationAndPersonMaskSubtraction_keepOutlinesTightOnBirdsNeverOnHairOrHands() {
        // 1. Greenhouse portrait (Sara on right, green parrot on left shoulder): giant legacy top-half
        //    tile (0.03, 0, 0.97, 0.58) must generate a focused left-shoulder zoomed search crop!
        val giantTopHalf = PersonMemoryEngine.FaceBox(0.03f, 0.0f, 0.97f, 0.58f)
        val saraFaceRight = PersonMemoryEngine.FaceBox(0.48f, 0.28f, 0.88f, 0.49f)
        val zoomedCrops = SemanticSegmentationEngine.computeZoomedAnimalSearchCrops(
            targetBox = giantTopHalf,
            humanFaceBoxes = listOf(saraFaceRight)
        )
        assertTrue("Expected zoomed search crops for giant top-half bird tile", zoomedCrops.isNotEmpty())
        assertTrue(
            "First zoomed crop should tightly focus on the left shoulder beside Sara's face (right <= 0.62)",
            zoomedCrops.first().right <= 0.62f && zoomedCrops.first().left <= 0.05f
        )

        // 2. Multi-pet zoom discovery bands cover BOTH arm/hand band (2 parrots selfie) AND shoulder band!
        val selfieFaces = listOf(
            PersonMemoryEngine.FaceBox(0.02f, 0.46f, 0.29f, 0.63f), // Sara left
            PersonMemoryEngine.FaceBox(0.44f, 0.39f, 0.76f, 0.59f)  // Corné right
        )
        val selfieBands = SemanticSegmentationEngine.computeMultiPetZoomSearchBands(selfieFaces)
        assertTrue(
            "Selfie with 2 faces must include lower hand/arm band covering both perched parrots",
            selfieBands.any { it.top >= 0.40f && it.bottom >= 0.90f && it.width >= 0.90f }
        )
        val greenhouseBands = SemanticSegmentationEngine.computeMultiPetZoomSearchBands(listOf(saraFaceRight))
        assertTrue(
            "Greenhouse portrait with Sara on right must include left-shoulder band covering the perched parrot",
            greenhouseBands.any { it.left <= 0.05f && it.right <= 0.66f && it.top <= 0.25f }
        )

        // 3. Fallback refinement sub-windows split giant top-half box cleanly without swallowing Sara's face!
        val subWindows = PetRecognitionEngine.computeRefinementSubWindows(giantTopHalf, listOf(saraFaceRight))
        assertTrue("Must produce tight non-human refinement sub-windows", subWindows.isNotEmpty())
        assertTrue(
            "Every refinement sub-window must be strictly smaller than giant tile and avoid Sara's face center",
            subWindows.all { w ->
                w.area < giantTopHalf.area * 0.72f &&
                    !PersonMemoryEngine.containsPoint(w, saraFaceRight.centerX, saraFaceRight.centerY)
            }
        )

        // 4. Tier-2 fallback contour with YOLOv8n-seg `excludedPixelMask` (hair + hand) stays 100% on the
        //    green parrot and NEVER wraps over the person's hair or bare hand!
        val w = 64
        val h = 64
        val pixels = IntArray(w * h)
        val personMask = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val isParrot = x in 14..32 && y in 16..38
                val isHumanHairOrHand = (x in 34..58 && y in 8..46) || (x in 12..44 && y in 39..58)
                if (isHumanHairOrHand) personMask[idx] = 0.92f
                pixels[idx] = when {
                    isParrot -> (0xFF shl 24) or (54 shl 16) or (178 shl 8) or 68 // emerald parrot feathers
                    isHumanHairOrHand -> (0xFF shl 24) or (196 shl 16) or (150 shl 8) or 126 // warm skin / hair
                    else -> (0xFF shl 24) or (46 shl 16) or (50 shl 8) or 56 // dark coat / glass bg
                }
            }
        }
        val pts = FaceClusteringEngine.extractFallbackSubjectContour(
            pixels = pixels,
            width = w,
            height = h,
            innerLeft = 10,
            innerTop = 10,
            innerRight = 56,
            innerBottom = 56,
            targetVertexCount = 48,
            excludedPixelMask = personMask
        )
        assertTrue("Expected valid bird silhouette contour with person mask subtraction", pts.size >= 12)
        val maxX = pts.maxOf { it.x }
        val maxY = pts.maxOf { it.y }
        assertTrue("Bird contour must NOT bleed right into person's hair (maxX=$maxX <= 36)", maxX <= 36f)
        assertTrue("Bird contour must NOT bleed down onto person's hand/arm (maxY=$maxY <= 42)", maxY <= 42f)

        // 5. RGB mask refiner aggressively carves out touching hand even at moderate person prob (0.38)
        val aProbs = FloatArray(w * h)
        val pProbs = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val isParrot = x in 14..32 && y in 16..38
                val isHand = x in 12..40 && y in 39..56
                aProbs[idx] = when {
                    isParrot -> 0.88f
                    isHand -> 0.50f
                    else -> 0.04f
                }
                pProbs[idx] = if (isHand) 0.38f else 0.04f
            }
        }
        val refined = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(
            animalProbs = aProbs,
            personProbs = pProbs,
            otherAnimalProbs = FloatArray(w * h),
            rgbPixels = pixels,
            width = w,
            height = h
        )
        assertTrue("Parrot interior must stay foreground (>= 0.80)", refined[26 * w + 22] >= 0.80f)
        assertTrue("Touching human hand at p=0.38 must be carved out (< 0.20), was ${refined[46 * w + 24]}", refined[46 * w + 24] < 0.20f)
    }

    @Test
    fun duplicateSameNameAndSameMemoryPeople_areAlwaysMergedAndBadHairOrSunglassesCoversDemoted() {
        // 1. Two "Sara ❤️" groups (15 photos + 1 photo, BOTH favorited & linked to same memory, even colliding on 1 photo!)
        val sara15 = PersonMemoryEngine.ActiveClusterSnapshot(
            personId = "p_sara_main",
            memoryId = "mem_sara",
            name = "Sara ❤️",
            isFavorite = true,
            isHidden = false,
            coverFaceId = "f1",
            coverPhotoId = "img1",
            sampleCount = 15,
            photoIds = (1..15).map { "img$it" }.toSet(),
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        val sara1SameMem = PersonMemoryEngine.ActiveClusterSnapshot(
            personId = "p_sara_dup",
            memoryId = "mem_sara",
            name = "Sara ❤️",
            isFavorite = true,
            isHidden = false,
            coverFaceId = "f_dup",
            coverPhotoId = "img1", // overlaps img1!
            sampleCount = 1,
            photoIds = setOf("img1"),
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        val sara1DiffMem = sara1SameMem.copy(personId = "p_sara_dup2", memoryId = "mem_sara_other", photoIds = setOf("img99"))
        val petNamedSame = sara1SameMem.copy(personId = "p_pet_sara", memoryId = null, entityKind = PersonClusterEntity.KIND_PET_CAT)

        val dupMerges = PersonMemoryEngine.planDuplicateIdentityMerges(
            listOf(sara1SameMem, sara15, sara1DiffMem, petNamedSame)
        )
        assertEquals("Both duplicate human Sara ❤️ clusters must merge into p_sara_main", 2, dupMerges.size)
        assertTrue(dupMerges.all { it.targetPersonId == "p_sara_main" })
        assertEquals(setOf("p_sara_dup", "p_sara_dup2"), dupMerges.map { it.sourcePersonId }.toSet())
        assertTrue("Different entityKind (pet) must NOT be merged into human cluster", dupMerges.none { it.sourcePersonId == "p_pet_sara" })

        // 2. planReconciliation also merges two clusters explicitly sharing the SAME memoryId even on overlapping photo
        val saraMemory = SavedPersonMemoryEntity(
            memoryId = "mem_sara",
            name = "Sara ❤️",
            isFavorite = true,
            updatedAtEpochMs = 1000L
        )
        val recPlan = PersonMemoryEngine.planReconciliation(
            memories = listOf(saraMemory),
            anchors = emptyList(),
            clusters = listOf(sara15, sara1SameMem),
            faces = emptyList()
        )
        assertTrue(
            "Reconciliation must merge duplicate clusters sharing identical memoryId even with photo overlap",
            recPlan.merges.any { it.targetPersonId == "p_sara_main" && it.sourcePersonId == "p_sara_dup" }
        )

        // 3. Pink wig / pure-hair crop without facial anatomy is flagged as hair-only (never accepted as BlazeFace/cover!)
        assertTrue(
            "Pure pink cosplay wig crop with Hair/Wig/Flower and zero facial anatomy must be flagged",
            SmartObjectVocabulary.isHairOnlyWithoutFaceAnatomy(
                listOf("Hair" to 0.92f, "Wig" to 0.84f, "Flower" to 0.71f, "Pink" to 0.65f)
            )
        )
        assertFalse(
            "Real cosplayer portrait showing skin & smile alongside pink wig must NOT be flagged as hair-only",
            SmartObjectVocabulary.isHairOnlyWithoutFaceAnatomy(
                listOf("Hair" to 0.88f, "Skin" to 0.86f, "Smile" to 0.74f, "Wig" to 0.60f)
            )
        )

        // 4. Clean smiling frontal open-eye portrait decisively beats BOTH pink-wig BlazeFace-only crop
        //    AND oversized sunglasses + phone-covering-mouth crop for cover selection!
        val cleanSmilingSara = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 160f, faceHeightPx = 180f, imageWidthPx = 1000f,
            eulerY = 6f, eulerX = 3f,
            leftEyeOpen = 0.92f, rightEyeOpen = 0.90f, smilingProb = 0.85f,
            sharpnessScore = 18f, eulerZ = 4f, detectedByMlKit = true, landmarkCompletenessCount = 4
        )
        val pinkWigOccluded = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 380f, faceHeightPx = 400f, imageWidthPx = 1000f,
            eulerY = 0f, eulerX = 0f,
            leftEyeOpen = null, rightEyeOpen = null, smilingProb = null,
            sharpnessScore = 44f, eulerZ = 34f, detectedByMlKit = false, landmarkCompletenessCount = 4
        )
        val sunglassesPhoneMouth = FaceClusteringEngine.computeFaceQualityScore(
            faceWidthPx = 320f, faceHeightPx = 340f, imageWidthPx = 1000f,
            eulerY = 5f, eulerX = 2f,
            leftEyeOpen = 0.08f, rightEyeOpen = 0.12f, smilingProb = null,
            sharpnessScore = 30f, eulerZ = 2f, detectedByMlKit = true, landmarkCompletenessCount = 3
        )
        assertTrue(
            "Clean smiling portrait ($cleanSmilingSara) must crush occluded pink-wig crop ($pinkWigOccluded)",
            cleanSmilingSara > pinkWigOccluded + 0.35f
        )
        assertTrue(
            "Clean smiling portrait ($cleanSmilingSara) must decisively beat sunglasses+phone crop ($sunglassesPhoneMouth)",
            cleanSmilingSara > sunglassesPhoneMouth + 0.25f
        )
    }

    @Test
    fun beachSunsetLeftLady_andPinkWigCosplayer_surviveDirectionalSmearAndArtworkVetoes() {
        // 1. Crisp frontal beach woman (sharp=18.8, edge=44.2, horizontal eye/brow/lip edges gy90=44.2 vs gx90=20.1,
        //    axisRatio=0.45..0.51) MUST survive blur & saved-avatar checks!
        assertFalse(
            "Crisp beach woman with natural horizontal eye/lip gradient ratio (21.5/44.2) must NOT be killed as motion smear",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 139f, faceHeightPx = 189f, imageWidthPx = 1920f,
                sharpnessScore = 18.8f, contrastScore = 30.0f, isGroupPhoto = true,
                imageHeightPx = 2560f, edgeAcuityScore = 44.2f,
                minAxisEdgeAcuity = 21.5f, maxAxisEdgeAcuity = 44.2f
            )
        )
        assertFalse(
            "Softer-ISP beach woman (sharp=15.3, minAxis=20.1, maxAxis=41.4) must survive blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 139f, faceHeightPx = 189f, imageWidthPx = 1920f,
                sharpnessScore = 15.3f, contrastScore = 29.5f, isGroupPhoto = true,
                imageHeightPx = 2560f, edgeAcuityScore = 41.4f,
                minAxisEdgeAcuity = 20.1f, maxAxisEdgeAcuity = 41.4f
            )
        )
        assertFalse(
            "Beach woman saved avatar must NOT be pruned as directional smear",
            FaceClusteringEngine.isSavedAvatarCropBlurryOrTiny(
                sharpness48 = 18.8f, contrast48 = 30.0f, edgeAcuity48 = 44.2f,
                bboxWidth = 0.072f, bboxHeight = 0.074f, qualityScore = 0.68f,
                minAxisEdgeAcuity48 = 21.5f, maxAxisEdgeAcuity48 = 44.2f
            )
        )
        // True horizontal walking motion-blur smear (sharp=6.8, minAxis=9.5, maxAxis=22.5) MUST still drop!
        assertTrue(
            "Genuine motion-smeared walker must still be dropped",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 110f, faceHeightPx = 130f, imageWidthPx = 1280f,
                sharpnessScore = 8.2f, contrastScore = 24f, isGroupPhoto = true,
                imageHeightPx = 1600f, edgeAcuityScore = 23.0f,
                minAxisEdgeAcuity = 9.5f, maxAxisEdgeAcuity = 23.0f
            )
        )

        // 2. Real human pink-wig cosplayer in convention hall: YOLO person=0.79 + SCRFD=0.79, ML Kit fires
        //    "Anime" @ 0.72 + "Fictional character" @ 0.68 + "Doll" @ 0.52 alongside "Hair"/"Skin" -> KEPT!
        assertFalse(
            "YOLO-confirmed real human pink-wig cosplayer must NOT be killed by Anime/Fictional character/Doll ML Kit tags",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf(
                    "Hair" to 0.85f, "Anime" to 0.72f, "Fictional character" to 0.68f,
                    "Skin" to 0.58f, "Doll" to 0.52f
                ),
                cropImageNetLabels = listOf("wig" to 0.24f),
                wholePhotoMlKitLabels = listOf("Event" to 0.82f, "Anime" to 0.70f, "Cosplay" to 0.68f, "People" to 0.84f),
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.79f,
                yoloPersonScore = 0.79f
            )
        )
        // Shelf anime figurine with weak/absent YOLO person MUST still be strictly vetoed!
        assertTrue(
            "Shelf anime figurine (YOLO person=0.25) with Anime + Doll labels must still be strictly vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Hair" to 0.80f, "Anime" to 0.72f, "Fictional character" to 0.68f, "Doll" to 0.58f),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = listOf("Action figure" to 0.78f, "Toy" to 0.75f),
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.80f,
                yoloPersonScore = 0.25f
            )
        )
    }

    @Test
    fun aiSubjectSaliency_separatesConventionCrowdFromForegroundCoupleWhileLinkingKnownFriend() {
        // 1. Saliency map scoring: central couple pixels = 1.0, background crowd pixels = 0.0
        val w = 32
        val h = 32
        val mask = FloatArray(w * h)
        for (y in 12 until 30) {
            for (x in 11 until 22) {
                mask[y * w + x] = 0.96f
            }
        }
        assertTrue(SubjectSaliencyScorer.normalizeMaskInPlace(mask))
        val coupleGuyScore = SubjectSaliencyScorer.scoreFaceSubjectSaliency(
            mask, w, h, PersonMemoryEngine.FaceBox(0.50f, 0.43f, 0.58f, 0.51f)
        )
        val crowdStrangerScore = SubjectSaliencyScorer.scoreFaceSubjectSaliency(
            mask, w, h, PersonMemoryEngine.FaceBox(0.14f, 0.40f, 0.19f, 0.46f)
        )
        assertTrue("Foreground subject must score high (>= 0.85), was $coupleGuyScore", coupleGuyScore >= 0.85f)
        assertTrue("Background crowd face must score near zero (<= 0.05), was $crowdStrangerScore", crowdStrangerScore <= 0.05f)

        // 2. Salience classification: sharp background crowd member (relW=0.052, sharp=22) demoted to
        //    BACKGROUND_PASSERBY by AI subject saliency, while BOTH couple members stay PRIMARY_SUBJECT!
        val salience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = PersonMemoryEngine.FaceBox(0.51f, 0.43f, 0.59f, 0.51f),
                    sharpnessScore = 26f, edgeAcuityScore = 47f, matchedPersonHeight = 0.59f, aiSubjectSaliency = 0.96f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1, box = PersonMemoryEngine.FaceBox(0.41f, 0.49f, 0.49f, 0.57f),
                    sharpnessScore = 14f, edgeAcuityScore = 30f, matchedPersonHeight = 0.55f, aiSubjectSaliency = 0.99f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2, box = PersonMemoryEngine.FaceBox(0.14f, 0.40f, 0.192f, 0.46f),
                    sharpnessScore = 22f, edgeAcuityScore = 42f, matchedPersonHeight = 0.30f, aiSubjectSaliency = 0.01f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, salience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, salience[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, salience[2])

        // 3. Even though index=2 is BACKGROUND_PASSERBY, if they have a very high ArcFace match to an
        //    already-known person in the gallery, they STILL link cleanly!
        val knownFriendVec = FloatArray(512) { if (it == 7) 1f else 0f }
        val bgFriendVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { if (it == 7) 0.94f else if (it == 8) 0.34f else 0f })
        val knownCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "p_known_friend",
            centroid = knownFriendVec,
            sampleCount = 6,
            isNamed = true,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(knownFriendVec, FaceClusteringEngine.FaceAgeBand.STANDARD))
        )
        val matches = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(
                    faceIndex = 2,
                    embedding = bgFriendVec,
                    qualityScore = 0.6f,
                    isBackgroundPasserby = true
                )
            ),
            candidates = listOf(knownCluster)
        )
        assertEquals("Known friend in background crowd must still link on high ArcFace match", "p_known_friend", matches[2]?.personId)
    }

    @Test
    fun individualCatRecognition_separatesDifferentHouseholdCatsIn480And608DimEmbeddings() {
        // Two different domestic house cats sharing identical generic ImageNet tabby/tiger-cat probabilities
        // (and living with the same owner/city!) MUST stay in separate individual clusters!
        val sharedCatProbs = FloatArray(1000).apply {
            this[281] = 0.55f // tabby
            this[282] = 0.35f // tiger cat
        }
        val coatOrange = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { if (it in 24..35) 0.8f else 0.1f }
        val coatBlack = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { if (it in 0..5) 0.85f else 0.1f }
        val spatialOrange = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { if (it % 3 == 0) 0.7f else 0.15f }
        val spatialBlack = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { if (it % 3 == 2) 0.7f else 0.15f }

        // Test BOTH 480-dim (MV3-Small Bridge) and 608-dim (DINOv2-Small Flagship)!
        for (visDim in listOf(PetRecognitionEngine.PET_VISUAL_SLOTS, PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS)) {
            val visCatA1 = FaceClusteringEngine.l2Normalize(FloatArray(visDim) { if (it % 2 == 0) 1f else -0.2f })
            val visCatA2 = FaceClusteringEngine.l2Normalize(FloatArray(visDim) { if (it % 2 == 0) 0.94f else -0.15f })
            val visCatB = FaceClusteringEngine.l2Normalize(FloatArray(visDim) { if (it % 2 == 1) 0.85f else 0.30f })

            val embA1 = PetRecognitionEngine.buildDeepPetEmbedding(PetRecognitionEngine.PetSpecies.CAT, sharedCatProbs, coatOrange, spatialOrange, visCatA1)
            val embA2 = PetRecognitionEngine.buildDeepPetEmbedding(PetRecognitionEngine.PetSpecies.CAT, sharedCatProbs, coatOrange, spatialOrange, visCatA2)
            val embB = PetRecognitionEngine.buildDeepPetEmbedding(PetRecognitionEngine.PetSpecies.CAT, sharedCatProbs, coatBlack, spatialBlack, visCatB)

            val expectedDim = if (visDim == 384) PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM else PetRecognitionEngine.PET_DEEP_EMBEDDING_DIM
            assertEquals(expectedDim, embA1.size)
            assertTrue(PetRecognitionEngine.isValidPetEmbeddingDim(embA1.size))

            val clusterCatA = FaceClusteringEngine.ClusterCandidate(
                personId = "cat_luna",
                centroid = embA1,
                sampleCount = 4,
                entityKind = PersonClusterEntity.KIND_PET_CAT,
                prototypes = listOf(FaceClusteringEngine.FacePrototype(embA1, FaceClusteringEngine.FaceAgeBand.STANDARD)),
                companionAdultCounts = mapOf("owner_1" to 4),
                recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(1_700_000_000_000L, "camera", "amsterdam"))
            )
            val homeCtx = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = 1_700_000_060_000L,
                albumId = "camera",
                city = "amsterdam",
                coOccurringAdultIds = setOf("owner_1")
            )

            // Same individual cat MUST match!
            val sameMatch = PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = embA2,
                candidates = listOf(clusterCatA),
                context = homeCtx
            )
            assertEquals("Same individual cat (dim=$expectedDim) must match its own cluster", "cat_luna", sameMatch?.personId)

            // Different cat in the SAME household with the SAME owner MUST NOT merge into cat_luna!
            val diffMatch = PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = embB,
                candidates = listOf(clusterCatA),
                context = homeCtx
            )
            assertNull("Different household cat (dim=$expectedDim) must get its own separate cluster, not merge into cat_luna", diffMatch)

            // Auto-consolidation MUST also keep the two cats separate!
            val clusterCatB = FaceClusteringEngine.ClusterCandidate(
                personId = "cat_milo",
                centroid = embB,
                sampleCount = 3,
                entityKind = PersonClusterEntity.KIND_PET_CAT,
                prototypes = listOf(FaceClusteringEngine.FacePrototype(embB, FaceClusteringEngine.FaceAgeBand.STANDARD))
            )
            val autoMerges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(clusterCatA, clusterCatB))
            assertTrue("Auto-consolidation must NOT collapse two different cats (dim=$expectedDim)", autoMerges.isEmpty())
        }
    }

    @Test
    fun githubReleasesUpdater_parsesLarge2GbApkAssetsAndSha256Digests() {
        val hex64 = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
        val releaseJson = """
            {
              "tag_name": "v1.2.0-ai",
              "name": "Lumina AI Flagship Update",
              "draft": false,
              "published_at": "2026-12-03T16:30:00Z",
              "body": "Upgraded to SCRFD-10G, ArcFace ResNet50, DINOv2-Small individual cat & dog Re-ID, and U2-Net-P subject detection.\n\nSHA256:$hex64",
              "assets": [
                {
                  "name": "Lumina-Gallery.apk",
                  "size": 312456789,
                  "digest": "sha256:$hex64",
                  "updated_at": "2026-12-03T16:31:00Z",
                  "browser_download_url": "https://github.com/knetto/Lumina_Gallery/releases/download/v1.2.0-ai/Lumina-Gallery.apk"
                }
              ]
            }
        """.trimIndent()

        val parsed = AppUpdateManager.parseLatestReleaseJson(releaseJson)
        assertNotNull(parsed)
        assertTrue(parsed!!.isGitHubRelease)
        assertEquals("v1.2.0-ai", parsed.releaseTag)
        assertEquals(312456789L, parsed.apkSizeBytes)
        assertEquals(hex64, parsed.apkSha256)
        assertTrue(parsed.downloadUrl.endsWith("/Lumina-Gallery.apk"))
        assertFalse("Machine SHA256 line should be stripped from user-visible release notes", parsed.commitMessage.contains("SHA256:"))

        // Body fallback when GitHub asset.digest is absent
        assertEquals(hex64, AppUpdateManager.extractReleaseSha256(null, "Notes\nSHA256:$hex64"))
        // Draft releases must be ignored
        assertNull(AppUpdateManager.parseLatestReleaseJson(releaseJson.replace("\"draft\": false", "\"draft\": true")))
    }

    @Test
    fun subjectSaliencyScorer_preventsTorsoBleedThroughOntoTinyBackgroundFace() {
        val w = 100
        val h = 100
        val mask = FloatArray(w * h)
        // Salient foreground silhouette sits in the lower-left (y in 70..99, x in 10..40)
        for (y in 70 until h) {
            for (x in 10..40) {
                mask[y * w + x] = 1.0f
            }
        }
        // Tiny distant background crowd face peeks right above that foreground head (y in 56..62, x in 22..25)
        val tinyBgFaceAboveFg = PersonMemoryEngine.FaceBox(0.22f, 0.56f, 0.25f, 0.62f)
        val bgScore = SubjectSaliencyScorer.scoreFaceSubjectSaliency(mask, w, h, tinyBgFaceAboveFg)
        assertTrue("Tiny background face above a foreground person must stay low saliency (was $bgScore)", bgScore <= 0.14f)

        // Real foreground face sitting ON the salient mask still scores high
        val fgFace = PersonMemoryEngine.FaceBox(0.18f, 0.72f, 0.30f, 0.86f)
        val fgScore = SubjectSaliencyScorer.scoreFaceSubjectSaliency(mask, w, h, fgFace)
        assertTrue("Real foreground face must stay high saliency (was $fgScore)", fgScore >= 0.90f)
        assertTrue(SubjectSaliencyScorer.foregroundCoverageFraction(mask) >= 0.08f)
    }

    @Test
    fun classifyFaceSalience_suppressesWideCrowdHallSpecksAndBackOfHeadBystander() {
        // 1. Wide convention crowd hall (4 tiny distant crowd specks + 1 bottom-left turned silhouette) -> ALL 5 BG!
        val crowdSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = PersonMemoryEngine.FaceBox(0.22f, 0.78f, 0.263f, 0.855f),
                    sharpnessScore = 13.6f, edgeAcuityScore = 30.2f, absEulerY = 56.5f,
                    aiSubjectSaliency = 0.80f, maskForegroundFraction = 0.05f, relMaxDim = 0.055f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1, box = PersonMemoryEngine.FaceBox(0.22f, 0.56f, 0.248f, 0.608f),
                    sharpnessScore = 15.0f, edgeAcuityScore = 31.0f, absEulerY = 8f,
                    aiSubjectSaliency = 0.14f, maskForegroundFraction = 0.05f, relMaxDim = 0.036f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2, box = PersonMemoryEngine.FaceBox(0.49f, 0.56f, 0.515f, 0.602f),
                    sharpnessScore = 15.5f, edgeAcuityScore = 32.0f, absEulerY = 12f,
                    aiSubjectSaliency = 0.005f, maskForegroundFraction = 0.05f, relMaxDim = 0.032f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 3, box = PersonMemoryEngine.FaceBox(0.725f, 0.625f, 0.755f, 0.673f),
                    sharpnessScore = 15.0f, edgeAcuityScore = 30.0f, absEulerY = 15f,
                    aiSubjectSaliency = 0.02f, maskForegroundFraction = 0.05f, relMaxDim = 0.038f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 4, box = PersonMemoryEngine.FaceBox(0.935f, 0.57f, 0.967f, 0.622f),
                    sharpnessScore = 16.0f, edgeAcuityScore = 32.0f, absEulerY = 25f,
                    aiSubjectSaliency = 0.001f, maskForegroundFraction = 0.05f, relMaxDim = 0.040f
                )
            )
        )
        for (i in 0..4) {
            assertEquals("Wide crowd speck #$i must be BACKGROUND_PASSERBY", FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, crowdSalience[i])
        }

        // 2. Back-of-head portrait where the real foreground subject faces away (maskForegroundFraction=0.26)
        //    and only 1 distant background girl is visible on the far left (aiSubjectSaliency=0.001) -> BG!
        val backOfHeadSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = PersonMemoryEngine.FaceBox(0.075f, 0.37f, 0.130f, 0.44f),
                    sharpnessScore = 16.0f, edgeAcuityScore = 34.0f, absEulerY = 28f,
                    aiSubjectSaliency = 0.001f, maskForegroundFraction = 0.266f, relMaxDim = 0.060f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, backOfHeadSalience[0])
    }

    @Test
    fun beachLeftLady_survivesFurCoatAnimalMassAndPhoneDenoisedDirectionalSmear() {
        // 1. Standing foreground human (YOLO=0.88, SCRFD=0.86, U2-Net-P=0.998) wearing winter coat
        //    next to a fur-trimmed hood at orange sunset must survive ImageNet "fur coat" & noisy ML Kit labels!
        assertFalse(
            "Winter fur coat + curly hair on YOLO+SCRFD+U2NetP foreground human must NOT be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Fur" to 0.62f, "Fur clothing" to 0.58f, "Painting" to 0.64f, "Hair" to 0.72f),
                cropImageNetLabels = listOf("fur coat" to 0.38f, "wig" to 0.18f, "bearskin" to 0.24f),
                wholePhotoMlKitLabels = listOf("Beach" to 0.85f, "Sunset" to 0.82f, "Sky" to 0.90f),
                isConfirmedHumanGroupScene = true,
                neuralFaceConfidence = 0.86f,
                cropAnimalMass = 0.35f,
                yoloPersonScore = 0.88f,
                aiSubjectSaliency = 0.998f
            )
        )
        // 2. Same foreground human under phone low-light HDR denoising (ratio 0.41, minAxis 16.0, sharp 11.0, edge 39.0)
        assertFalse(
            "AI-confirmed foreground portrait under sunset HDR skin denoise must NOT be killed as motion smear",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 138f,
                faceHeightPx = 175f,
                imageWidthPx = 1920f,
                sharpnessScore = 11.0f,
                contrastScore = 28.0f,
                isGroupPhoto = true,
                imageHeightPx = 2560f,
                edgeAcuityScore = 39.0f,
                minAxisEdgeAcuity = 16.0f,
                maxAxisEdgeAcuity = 39.0f,
                isConfirmedForegroundSubject = true
            )
        )
        // 3. Shelf doll figurine with ZERO YOLO person MUST still be strictly blocked!
        assertTrue(
            "Shelf doll with no YOLO person must still be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf("Doll" to 0.78f, "Toy" to 0.74f),
                cropImageNetLabels = emptyList(),
                neuralFaceConfidence = 0.82f,
                yoloPersonScore = 0.0f,
                aiSubjectSaliency = 0.92f
            )
        )
    }

    @Test
    fun hardwareSafety_cleansSupersededCompactModelsAndThrottlesWarmCharging() {
        val tmpDir = kotlin.io.path.createTempDirectory("lumina_models_test").toFile()
        try {
            val activeR50 = java.io.File(tmpDir, "w600k_r50.onnx").apply { writeText("r50") }
            val staleMbf = java.io.File(tmpDir, "w600k_mbf.onnx").apply { writeText("mbf") }
            val activeScrfd10 = java.io.File(tmpDir, "face_detection_scrfd_10g.onnx").apply { writeText("10g") }
            val staleScrfd25 = java.io.File(tmpDir, "face_detection_scrfd_2.5g.onnx").apply { writeText("25g") }
            val activeU2 = java.io.File(tmpDir, "subject_saliency_u2netp.onnx").apply { writeText("u2") }
            val leftoverTmp = java.io.File(tmpDir, "w600k_r50.onnx.tmp").apply { writeText("partial") }

            val stale = SmartRecognitionManager.listStaleModelFilesToDelete(
                modelsDir = tmpDir,
                activeModelNames = setOf(
                    "w600k_r50.onnx",
                    "face_detection_scrfd_10g.onnx",
                    "pet_embedder_dinov2_small_int8.onnx",
                    "subject_saliency_u2netp.onnx"
                )
            ).map { it.name }.toSet()

            assertEquals(setOf("w600k_mbf.onnx", "face_detection_scrfd_2.5g.onnx", "w600k_r50.onnx.tmp"), stale)
            assertFalse(activeR50.name in stale)
            assertFalse(activeScrfd10.name in stale)
            assertFalse(activeU2.name in stale)
            assertTrue(staleMbf.exists() && staleScrfd25.exists() && leftoverTmp.exists())

            val ada101File = java.io.File(tmpDir, "adaface_ir_101_fp16.onnx").apply { writeText("ada101") }
            val staleGlint = java.io.File(tmpDir, "glintr100_fp16.onnx").apply { writeText("glint") }
            val staleAda50 = java.io.File(tmpDir, "adaface_ir_50.onnx").apply { writeText("ada50") }
            val staleWithAda101 = SmartRecognitionManager.listStaleModelFilesToDelete(
                modelsDir = tmpDir,
                activeModelNames = setOf("adaface_ir_101_fp16.onnx", "face_detection_scrfd_10g.onnx")
            ).map { it.name }.toSet()
            assertEquals(
                setOf("glintr100_fp16.onnx", "w600k_r50.onnx", "w600k_mbf.onnx", "adaface_ir_50.onnx", "face_detection_scrfd_2.5g.onnx", "w600k_r50.onnx.tmp"),
                staleWithAda101
            )
            assertFalse(ada101File.name in staleWithAda101)
            assertTrue(staleGlint.exists() && staleAda50.exists())
        } finally {
            tmpDir.deleteRecursively()
        }

        // Warm charging gets gentler lithium-friendly throttling while cool charging remains full speed
        assertEquals(0L, SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = true, isPowerSaveMode = false, runningInBackground = true))
        assertTrue(SmartRecognitionManager.computeThermalThrottleDelayMs(1, isCharging = true, isPowerSaveMode = false, runningInBackground = true) >= 75L)
        assertTrue(SmartRecognitionManager.computeThermalThrottleDelayMs(2, isCharging = true, isPowerSaveMode = false, runningInBackground = true) >= 220L)
        assertTrue(SmartRecognitionManager.computeThermalThrottleDelayMs(3, isCharging = true, isPowerSaveMode = false, runningInBackground = false) >= 1500L)
        assertEquals(
            SmartRecognitionManager.THERMAL_PAUSE_SENTINEL_MS,
            SmartRecognitionManager.computeThermalThrottleDelayMs(3, isCharging = true, isPowerSaveMode = false, runningInBackground = true)
        )
    }

    @Test
    fun zeroSubjectCrowdFiltering_suppressesPureCrowdSpecksAndPrunesInstantlyWhileLinkingKnownFriends() {
        // 1. Wide convention crowd hall raw U2-Net-P peak = 0.106 (< 0.28): MUST return
        //    NO_FOREGROUND_SUBJECT and zero the entire mask (never stretch noise 10x to 1.0!).
        val crowdMask = FloatArray(16 * 16) { idx -> if (idx == 42) 0.106f else 0.008f }
        val crowdStatus = SubjectSaliencyScorer.normalizeMaskWithSubjectCheck(crowdMask)
        assertEquals(SubjectSaliencyScorer.MaskNormalizationStatus.NO_FOREGROUND_SUBJECT, crowdStatus)
        assertTrue("Zero-subject mask must be zeroed in-place", crowdMask.all { it == 0f })
        assertEquals(0f, SubjectSaliencyScorer.foregroundCoverageFraction(crowdMask), 1e-6f)

        // Real posed portrait (rawMax = 0.96) still normalizes cleanly as HAS_SUBJECT.
        val portraitMask = FloatArray(16 * 16) { idx -> if (idx in 96..160) 0.96f else 0.02f }
        assertEquals(
            SubjectSaliencyScorer.MaskNormalizationStatus.HAS_SUBJECT,
            SubjectSaliencyScorer.normalizeMaskWithSubjectCheck(portraitMask)
        )

        // 2. Pure wide crowd (`hasNoForegroundSubject = true`) demotes even medium crowd people
        //    (relW = 0.055, 0.072) to BACKGROUND_PASSERBY while protecting close-up subjects (>= 0.095).
        val pureCrowdSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = PersonMemoryEngine.FaceBox(0.20f, 0.60f, 0.255f, 0.675f),
                    sharpnessScore = 18f, edgeAcuityScore = 34f, aiSubjectSaliency = 0f,
                    maskForegroundFraction = 0f, relMaxDim = 0.055f,
                    hasNoForegroundSubject = true, scenePersonCount = 14
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1, box = PersonMemoryEngine.FaceBox(0.48f, 0.56f, 0.552f, 0.655f),
                    sharpnessScore = 20f, edgeAcuityScore = 38f, aiSubjectSaliency = 0f,
                    maskForegroundFraction = 0f, relMaxDim = 0.072f,
                    hasNoForegroundSubject = true, scenePersonCount = 14
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2, box = PersonMemoryEngine.FaceBox(0.40f, 0.28f, 0.52f, 0.44f),
                    sharpnessScore = 26f, edgeAcuityScore = 44f, aiSubjectSaliency = 0f,
                    maskForegroundFraction = 0f, relMaxDim = 0.12f,
                    hasNoForegroundSubject = true, scenePersonCount = 14
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, pureCrowdSalience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, pureCrowdSalience[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, pureCrowdSalience[2])

        // 3. Dense crowd (`scenePersonCount = 12`, low saliency `<= 0.20`) demotes mid-small 6.5% bystander,
        //    while genuine 5-person posed group (`sal >= 0.80`) stays 100% PRIMARY_SUBJECT!
        val denseCrowdSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = PersonMemoryEngine.FaceBox(0.15f, 0.48f, 0.215f, 0.56f),
                    sharpnessScore = 19f, edgeAcuityScore = 34f, aiSubjectSaliency = 0.08f,
                    maskForegroundFraction = 0.22f, relMaxDim = 0.065f, scenePersonCount = 12
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1, box = PersonMemoryEngine.FaceBox(0.45f, 0.42f, 0.53f, 0.52f),
                    sharpnessScore = 24f, edgeAcuityScore = 42f, aiSubjectSaliency = 0.92f,
                    maskForegroundFraction = 0.22f, relMaxDim = 0.080f, scenePersonCount = 12
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, denseCrowdSalience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, denseCrowdSalience[1])

        // 4. Gate 2.5 rejects microscopic < 24px face smudges directly.
        assertTrue(
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 20f, faceHeightPx = 21f, imageWidthPx = 1024f,
                sharpnessScore = 24f, contrastScore = 38f, isGroupPhoto = true,
                imageHeightPx = 768f, edgeAcuityScore = 42f
            )
        )

        // 5. Readable background passerby guard: skips tiny 2.1% specks and blurry 5.0% smudges,
        //    while keeping crisp 3.8% known-friend faces eligible for high-confidence matching!
        assertFalse(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = PersonMemoryEngine.FaceBox(0.949f, 0.601f, 0.970f, 0.630f),
                sharpnessScore = 22f, edgeAcuityScore = 40f
            )
        )
        assertFalse(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = PersonMemoryEngine.FaceBox(0.40f, 0.40f, 0.45f, 0.46f),
                sharpnessScore = 8.2f, edgeAcuityScore = 19f
            )
        )
        assertTrue(
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = PersonMemoryEngine.FaceBox(0.40f, 0.40f, 0.438f, 0.450f),
                sharpnessScore = 18.5f, edgeAcuityScore = 36f
            )
        )

        // 6. Tightened ArcFace background-passerby match (raw >= 0.50 curated, raw >= 0.52 recurring 2+ non-burst unnamed):
        val base = FloatArray(512) { if (it == 0) 1f else 0f }
        val vec58 = FaceClusteringEngine.l2Normalize(FloatArray(512) { if (it == 0) 0.58f else if (it == 1) 0.8146f else 0f })
        val vec49 = FaceClusteringEngine.l2Normalize(FloatArray(512) { if (it == 0) 0.49f else if (it == 1) 0.8717f else 0f })
        val namedFriend = FaceClusteringEngine.ClusterCandidate("p_friend", base, sampleCount = 2, isNamed = true)
        val unnamedSingleton = FaceClusteringEngine.ClusterCandidate("p_unnamed1", base, sampleCount = 1, isNamed = false)
        val unnamedBurst = FaceClusteringEngine.ClusterCandidate(
            personId = "p_unnamed_burst",
            centroid = base,
            sampleCount = 3,
            isNamed = false,
            minPhotoEpochMs = 100_000L,
            maxPhotoEpochMs = 105_000L
        )
        val unnamedRecurring = FaceClusteringEngine.ClusterCandidate(
            personId = "p_unnamed_recurring",
            centroid = base,
            sampleCount = 3,
            isNamed = false,
            minPhotoEpochMs = 100_000L,
            maxPhotoEpochMs = 500_000L
        )
        assertEquals(
            "p_friend",
            FaceClusteringEngine.findBestMatchingCluster(vec58, listOf(namedFriend), isBackgroundPasserby = true)?.personId
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(vec49, listOf(namedFriend), isBackgroundPasserby = true)
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(vec58, listOf(unnamedSingleton), isBackgroundPasserby = true)
        )
        assertNull(
            FaceClusteringEngine.findBestMatchingCluster(vec58, listOf(unnamedBurst), isBackgroundPasserby = true)
        )
        assertEquals(
            "p_unnamed_recurring",
            FaceClusteringEngine.findBestMatchingCluster(vec58, listOf(unnamedRecurring), isBackgroundPasserby = true)?.personId
        )

        // 7. Instant startup microscopic crowd speck prune: deletes 1.6%..2.1% specks on uncurated
        //    unnamed clusters immediately while protecting named people, user anchors, manual tags, and normal portraits!
        val tinySpeck = PersonMemoryEngine.FaceBox(0.198f, 0.602f, 0.215f, 0.625f) // 1.7% x 2.3%
        val normalPortrait = PersonMemoryEngine.FaceBox(0.45f, 0.35f, 0.52f, 0.45f) // 7.0% x 10.0%
        assertTrue(SmartRecognitionManager.shouldInstantPruneMicroscopicCrowdFace("item1_f0", tinySpeck, 3, true, false))
        assertFalse(SmartRecognitionManager.shouldInstantPruneMicroscopicCrowdFace("item1_f0", tinySpeck, 3, false, false))
        assertFalse(SmartRecognitionManager.shouldInstantPruneMicroscopicCrowdFace("item1_f0", tinySpeck, 3, true, true))
        assertFalse(SmartRecognitionManager.shouldInstantPruneMicroscopicCrowdFace("item1_manual_1", tinySpeck, 1, true, false))
        assertFalse(SmartRecognitionManager.shouldInstantPruneMicroscopicCrowdFace("item1_pet0", tinySpeck, 1, true, false))
        assertFalse(SmartRecognitionManager.shouldInstantPruneMicroscopicCrowdFace("item1_f0", normalPortrait, 1, true, false))
    }

    @Test
    fun semanticSearch_tokenizerMatchesMobileClipReferenceAndInt8CodecPreservesFidelity() {
        // 1. Load real gzipped CLIP BPE tokenizer asset and verify bit-exact OpenAI/MobileCLIP IDs!
        val assetCandidates = listOf(
            java.io.File("src/main/assets/mobileclip_bpe.txt.gz"),
            java.io.File("app/src/main/assets/mobileclip_bpe.txt.gz")
        )
        val bpeFile = assetCandidates.firstOrNull { it.isFile }
        assertNotNull("mobileclip_bpe.txt.gz asset must exist", bpeFile)
        val tokenizer = bpeFile!!.inputStream().use { ClipBpeTokenizer.loadFromGzipStream(it) }

        val sunsetIds = tokenizer.tokenize("red jacket on beach at sunset")
        assertEquals(77, sunsetIds.size)
        assertEquals(
            listOf(49406L, 736L, 6164L, 525L, 2117L, 536L, 3424L, 49407L, 0L, 0L),
            sunsetIds.take(10)
        )
        val catIds = tokenizer.tokenize("a cute cat")
        assertEquals(
            listOf(49406L, 320L, 2242L, 2368L, 49407L, 0L, 0L, 0L),
            catIds.take(8)
        )

        // 2. Bilingual Dutch -> English semantic query preparation
        assertEquals(
            "red jacket beach sunset",
            SemanticEmbeddingCodec.prepareSemanticQueryText("rode jas strand zonsondergang")
        )

        // 3. 512-byte int8 quantization fidelity (>= 0.998 cosine) & semantic match ranking
        val rng = java.util.Random(150L)
        val rawVec = FloatArray(512) { (rng.nextGaussian()).toFloat() }
        val normVec = FaceClusteringEngine.l2Normalize(rawVec)
        val blob = SemanticEmbeddingCodec.encodeInt8(normVec)
        assertEquals(512, blob.size)
        val selfCos = SemanticEmbeddingCodec.scoreQueryAgainstInt8(normVec, blob)
        assertTrue("Int8 quantization must preserve >= 0.998 cosine fidelity, was $selfCos", selfCos >= 0.998f)

        val ortho = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 2 == 0) -normVec[i] else normVec[i] })
        val weakBlob = SemanticEmbeddingCodec.encodeInt8(ortho)
        val ranked = SemanticEmbeddingCodec.rankMatches(
            queryNorm = normVec,
            photoBlobs = mapOf("p_match" to blob, "p_unrelated" to weakBlob),
            rawQuery = "red jacket on beach at sunset"
        )
        assertEquals(listOf("p_match"), ranked.keys.toList())
    }

    @Test
    fun earlyCrowdTileSkipAndBurstBestShot_pickOptimalShotsAndSkipPureCrowdTiles() {
        // 1. Early zero-subject crowd skip triggers ONLY on dense small-person crowds without Rescan
        assertTrue(
            SmartRecognitionManager.shouldRunEarlyZeroSubjectCrowdCheck(
                forceDeepRescue = false,
                isVideo = false,
                scenePersonCount = 14,
                maxScenePersonHeight = 0.36f,
                maxPass1FaceRelWidth = 0.021f
            )
        )
        // Must NEVER skip when a foreground person is tall (convention couple) or user tapped Rescan!
        assertFalse(
            SmartRecognitionManager.shouldRunEarlyZeroSubjectCrowdCheck(
                forceDeepRescue = false,
                isVideo = false,
                scenePersonCount = 10,
                maxScenePersonHeight = 0.58f,
                maxPass1FaceRelWidth = 0.081f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldRunEarlyZeroSubjectCrowdCheck(
                forceDeepRescue = true,
                isVideo = false,
                scenePersonCount = 14,
                maxScenePersonHeight = 0.36f,
                maxPass1FaceRelWidth = 0.021f
            )
        )

        // 2. Clean-Out Best Shot Picker: picks shot #2 with open eyes/best faces over shot #0
        val (bestFaceShot, faceReason) = LocalMediaRepository.pickBestBurstShot(
            listOf(
                LocalMediaRepository.Companion.BurstShotQualityInput("shot_0", faceQualities = listOf(0.42f, 0.38f), thumbnailSharpness = 14f, sizeBytes = 4_000_000L),
                LocalMediaRepository.Companion.BurstShotQualityInput("shot_1", faceQualities = listOf(0.55f), thumbnailSharpness = 18f, sizeBytes = 4_100_000L),
                LocalMediaRepository.Companion.BurstShotQualityInput("shot_2", faceQualities = listOf(0.84f, 0.81f), thumbnailSharpness = 22f, sizeBytes = 4_200_000L)
            )
        )
        assertEquals("shot_2", bestFaceShot)
        assertEquals("Best faces", faceReason)

        // 3. Landscape burst (no faces): picks sharpest shot #3 over softer earlier shots
        val (bestSharpShot, sharpReason) = LocalMediaRepository.pickBestBurstShot(
            listOf(
                LocalMediaRepository.Companion.BurstShotQualityInput("land_0", thumbnailSharpness = 9.5f, sizeBytes = 5_000_000L),
                LocalMediaRepository.Companion.BurstShotQualityInput("land_1", thumbnailSharpness = 12.0f, sizeBytes = 4_800_000L),
                LocalMediaRepository.Companion.BurstShotQualityInput("land_2", thumbnailSharpness = 26.4f, sizeBytes = 4_900_000L)
            )
        )
        assertEquals("land_2", bestSharpShot)
        assertEquals("Sharpest", sharpReason)
    }

    @Test
    fun v16StorefrontPosterHairBlobHeadTile_andBirdUnification_regressionSuite() {
        // 1. MobileCLIP-S0 storefront/billboard printed poster veto (Swarovski vs 309 real humans)
        assertTrue(
            "Swarovski storefront poster (real=0.204, poster=0.214) must be vetoed",
            SemanticEmbeddingCodec.isPrintedPosterScore(realFaceScore = 0.204f, posterScore = 0.214f)
        )
        assertFalse(
            "Real Beach sunset portrait (real=0.261, poster=0.187) must NEVER be vetoed",
            SemanticEmbeddingCodec.isPrintedPosterScore(realFaceScore = 0.261f, posterScore = 0.187f)
        )
        assertFalse(
            "Real Convention cosplayer (real=0.249, poster=0.198) must NEVER be vetoed",
            SemanticEmbeddingCodec.isPrintedPosterScore(realFaceScore = 0.249f, posterScore = 0.198f)
        )

        // 2. MobileCLIP-S0 back-of-head hair blob veto
        assertTrue(
            "Back-of-head hair blob (real=0.190, hair=0.255) must be vetoed",
            SemanticEmbeddingCodec.isBackOfHeadHairScore(realFaceScore = 0.190f, hairScore = 0.255f)
        )
        assertFalse(
            "Real face (real=0.265, hair=0.210) must NOT be vetoed as back-of-head hair",
            SemanticEmbeddingCodec.isBackOfHeadHairScore(realFaceScore = 0.265f, hairScore = 0.210f)
        )

        // 3. computeUnmatchedPersonHeadTiles skips tiny disembodied low-score fragments (Bar hair blob: h=0.096, score=0.523)
        //    while still generating a head tile for a real standing unmatched person (h=0.45, score=0.86)!
        val tinyFragment = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.18f, 0.34f, 0.29f, 0.436f),
            score = 0.523f
        )
        val standingHuman = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.45f, 0.25f, 0.65f, 0.72f),
            score = 0.86f
        )
        val tiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
            imageWidth = 1000,
            imageHeight = 1400,
            persons = listOf(tinyFragment, standingHuman),
            existingFaceBoxes = emptyList()
        )
        assertEquals("Only the real standing human should get a head-rescue tile", 1, tiles.size)
        assertTrue("Tile must center on standing human (x~550), got left=${tiles[0].left}", tiles[0].left >= 350)

        // 4. Bird-calibrated DINOv2 thresholds unify front/back Rainbow Lorikeet while cats remain strictly individual
        assertEquals(
            0.59f,
            PetRecognitionEngine.clusterThresholdFor(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, PetRecognitionEngine.PetSpecies.BIRD),
            1e-4f
        )
        assertEquals(
            PetRecognitionEngine.PET_DINOV2_CAT_CLUSTER_MATCH_THRESHOLD,
            PetRecognitionEngine.clusterThresholdFor(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, PetRecognitionEngine.PetSpecies.CAT),
            1e-4f
        )
        val dim = PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
        val baseBird = FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> if (i % 2 == 0) 1f else 0.2f })
        val orthBird = FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> if (i % 2 == 0) -0.2f else 1f })
        // Construct a cross-pose bird vector at cosine ~0.62 to baseBird (above BIRD 0.59, well below CAT 0.77!)
        val backPoseBird = FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> 0.62f * baseBird[i] + 0.7846f * orthBird[i] })
        val birdCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "bird_1",
            centroid = baseBird,
            sampleCount = 6,
            entityKind = PersonClusterEntity.KIND_PET_BIRD,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(baseBird, FaceClusteringEngine.FaceAgeBand.STANDARD, sampleCount = 6))
        )
        val birdMatch = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.BIRD,
            embedding = backPoseBird,
            candidates = listOf(birdCluster)
        )
        assertNotNull("Front/back Rainbow Lorikeet (cos=0.62) must stay unified in 1 Pet Bird cluster", birdMatch)
        assertEquals("bird_1", birdMatch?.personId)

        val catCluster = birdCluster.copy(personId = "cat_1", entityKind = PersonClusterEntity.KIND_PET_CAT)
        val catMatch = PetRecognitionEngine.findBestMatchingPetCluster(
            species = PetRecognitionEngine.PetSpecies.CAT,
            embedding = backPoseBird,
            candidates = listOf(catCluster)
        )
        assertNull("Two distinct cats at cos=0.62 must NEVER merge into 1 Cat cluster", catMatch)
    }

    @Test
    fun outlierAuditor_flagsStrayFace_protectsConfirmedAndStyleSubclusters() {
        val dim = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM
        val rng = java.util.Random(160L)
        fun unitVec(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(dim) { rng.nextGaussian().toFloat() })
        fun mix(a: FloatArray, b: FloatArray, cosA: Float): FloatArray {
            val sinA = kotlin.math.sqrt((1f - cosA * cosA).coerceAtLeast(0f))
            // Gram-Schmidt orthogonalize b against a
            val dot = FaceClusteringEngine.cosineSimilarity(a, b)
            val bOrth = FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> b[i] - dot * a[i] })
            return FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> cosA * a[i] + sinA * bOrth[i] })
        }

        val core = unitVec()
        val cosplayBase = mix(core, unitVec(), 0.36f)
        val stranger = mix(core, unitVec(), 0.24f)
        val confirmedEdge = mix(core, unitVec(), 0.26f)

        val members = listOf(
            FaceClusteringEngine.ClusterMemberFace("f1", "p1", mix(core, unitVec(), 0.90f), 0.9f),
            FaceClusteringEngine.ClusterMemberFace("f2", "p2", mix(core, unitVec(), 0.88f), 0.85f),
            FaceClusteringEngine.ClusterMemberFace("f3", "p3", mix(core, unitVec(), 0.86f), 0.8f),
            FaceClusteringEngine.ClusterMemberFace("f4", "p4", mix(core, unitVec(), 0.89f), 0.85f),
            // 2 genuine cosplay photos: low sim to normal core (~0.36) BUT strongly corroborate each other (~0.78)!
            FaceClusteringEngine.ClusterMemberFace("cos1", "p5", mix(cosplayBase, unitVec(), 0.88f), 0.7f),
            FaceClusteringEngine.ClusterMemberFace("cos2", "p6", mix(cosplayBase, unitVec(), 0.88f), 0.7f),
            // 1 user-confirmed hard photo: MUST NEVER be re-flagged!
            FaceClusteringEngine.ClusterMemberFace("conf1", "p7", confirmedEdge, 0.6f, isUserConfirmed = true),
            // 1 drifted stranger outlier: low sim to core (~0.24) AND no matching peer!
            FaceClusteringEngine.ClusterMemberFace("stray1", "p8", stranger, 0.5f, isUserConfirmed = false)
        )

        val uncertain = FaceClusteringEngine.findUncertainFacesInCluster(
            faces = members,
            entityKind = PersonClusterEntity.KIND_HUMAN
        )
        assertEquals("Only the uncorroborated stray stranger face should be flagged", listOf("stray1"), uncertain.map { it.faceId })
    }

    @Test
    fun v17NeuralFiqaNorm_globalIgnoreBank_andConstrainedGraphClustering_safetySuite() {
        // 1. Free w600k_r50 feature-norm FIQA guard: rejects Bar hair blob (13.13) & weak non-face patches,
        //    NEVER rejects real LFW/WIDER/Beach faces (15.81..27.51)!
        assertTrue(FaceClusteringEngine.isArcFaceR50NormUnrecognizable(rawFeatureNorm = 13.13f, scrfdConfidence = 0.0f))
        assertTrue(FaceClusteringEngine.isArcFaceR50NormUnrecognizable(rawFeatureNorm = 14.9f, scrfdConfidence = 0.55f))
        assertFalse(FaceClusteringEngine.isArcFaceR50NormUnrecognizable(rawFeatureNorm = 15.81f, scrfdConfidence = 0.72f))
        assertFalse(FaceClusteringEngine.isArcFaceR50NormUnrecognizable(rawFeatureNorm = 22.37f, scrfdConfidence = 0.85f))
        assertTrue(
            FaceClusteringEngine.neuralNormQualityBonus(24.5f, isFlagshipR50 = true) >
                FaceClusteringEngine.neuralNormQualityBonus(17.0f, isFlagshipR50 = true)
        )

        // 2. Waterproof Global "Not a Face" Teaching Bank:
        val dim = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM
        val rng = java.util.Random(170L)
        fun unitVec(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(dim) { rng.nextGaussian().toFloat() })
        fun mix(a: FloatArray, b: FloatArray, cosA: Float): FloatArray {
            val sinA = kotlin.math.sqrt((1f - cosA * cosA).coerceAtLeast(0f))
            val dot = FaceClusteringEngine.cosineSimilarity(a, b)
            val bOrth = FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> b[i] - dot * a[i] })
            return FaceClusteringEngine.l2Normalize(FloatArray(dim) { i -> cosA * a[i] + sinA * bOrth[i] })
        }

        val posterVec = unitVec()
        val posterRecrop = mix(posterVec, unitVec(), 0.93f)
        val sig = FaceClusteringEngine.GlobalIgnoredSignature(signatureId = "sig_poster", embedding = posterVec)
        assertEquals(
            "Shifted re-crop of taught poster must match Global Ignore Bank",
            "sig_poster",
            FaceClusteringEngine.matchGlobalIgnoredSignature(posterRecrop, listOf(sig))
        )
        // Anti-poison guard: NEVER block a face strongly matching a Named person!
        assertNull(
            "Anti-poison guard must NEVER block a face matching a Named person (>= 0.54)",
            FaceClusteringEngine.matchGlobalIgnoredSignature(posterRecrop, listOf(sig), bestNamedPersonSim = 0.62f)
        )
        // 0/100 false vetoes on unrelated real human faces
        var falseHits = 0
        repeat(100) {
            if (FaceClusteringEngine.matchGlobalIgnoredSignature(unitVec(), listOf(sig)) != null) falseHits++
        }
        assertEquals("Global Ignore Bank must have 0/100 false vetoes on unrelated real humans", 0, falseHits)

        // 3. Constrained Global Graph Re-Clustering: unifies 3 split fragments of Person A while strictly
        //    enforcing Cannot-Link rules (distinct named people, shared photos, rejected pairs, twin ambiguity)!
        val baseA = unitVec()
        val a1 = mix(baseA, unitVec(), 0.92f)
        val a2 = mix(baseA, unitVec(), 0.88f)
        val a3 = mix(baseA, unitVec(), 0.85f)
        val baseB = unitVec()
        val b1 = mix(baseB, unitVec(), 0.92f)
        val candidates = listOf(
            FaceClusteringEngine.ClusterCandidate("A1", a1, sampleCount = 10, isNamed = true, photoIds = setOf("p1", "p_shared"), exemplarEmbeddings = listOf(a1)),
            FaceClusteringEngine.ClusterCandidate("A2", a2, sampleCount = 4, isNamed = false, photoIds = setOf("p2"), exemplarEmbeddings = listOf(a2)),
            FaceClusteringEngine.ClusterCandidate("A3", a3, sampleCount = 3, isNamed = false, photoIds = setOf("p3"), exemplarEmbeddings = listOf(a3)),
            FaceClusteringEngine.ClusterCandidate("B1", b1, sampleCount = 8, isNamed = false, photoIds = setOf("p5"), exemplarEmbeddings = listOf(b1))
        )
        // With rejected pair (A1, A3), A1 absorbs ONLY A2; A3 and B1 stay separate!
        val groupsWithReject = FaceClusteringEngine.findGlobalGraphConsolidationGroups(
            clusters = candidates,
            rejectedPairs = setOf(FaceClusteringEngine.canonicalPairKey("A1", "A3"))
        )
        assertEquals(1, groupsWithReject.size)
        assertEquals("A1", groupsWithReject[0].targetPersonId)
        assertEquals(listOf("A2"), groupsWithReject[0].sourcePersonIds)

        // Without the rejection on A3, ALL THREE fragments {A1, A2, A3} unify into A1 cleanly!
        val groupsAll = FaceClusteringEngine.findGlobalGraphConsolidationGroups(clusters = candidates)
        assertEquals(1, groupsAll.size)
        assertEquals("A1", groupsAll[0].targetPersonId)
        assertEquals(setOf("A2", "A3"), groupsAll[0].sourcePersonIds.toSet())

        // Cannot-Link guard: two clusters sharing a photo OR two distinct Named clusters NEVER merge,
        // and an ambiguous unnamed cluster between two Named look-alike twins NEVER gets auto-guessed!
        val twinBase = unitVec()
        val twin1 = mix(twinBase, unitVec(), 0.90f)
        val twin2 = mix(twinBase, unitVec(), 0.90f)
        val ambigUnnamed = mix(twinBase, unitVec(), 0.88f)
        val twinGroups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(
            clusters = listOf(
                FaceClusteringEngine.ClusterCandidate("T1", twin1, sampleCount = 8, isNamed = true, photoIds = setOf("pt1"), exemplarEmbeddings = listOf(twin1)),
                FaceClusteringEngine.ClusterCandidate("T2", twin2, sampleCount = 7, isNamed = true, photoIds = setOf("pt2"), exemplarEmbeddings = listOf(twin2)),
                FaceClusteringEngine.ClusterCandidate("U", ambigUnnamed, sampleCount = 2, isNamed = false, photoIds = setOf("pt3"), exemplarEmbeddings = listOf(ambigUnnamed))
            )
        )
        assertTrue("Ambiguous cluster between two Named look-alike twins must NOT be auto-merged, got $twinGroups", twinGroups.isEmpty())

        val samePhotoGroups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(
            clusters = listOf(
                FaceClusteringEngine.ClusterCandidate("S1", a1, sampleCount = 5, isNamed = false, photoIds = setOf("p_shared"), exemplarEmbeddings = listOf(a1)),
                FaceClusteringEngine.ClusterCandidate("S2", a2, sampleCount = 4, isNamed = false, photoIds = setOf("p_shared"), exemplarEmbeddings = listOf(a2))
            )
        )
        assertTrue("Two clusters sharing a photo must NEVER be merged", samePhotoGroups.isEmpty())
    }

    @Test
    fun v18_depthFusionAndSilentBackgroundMemory_areAccurateAndWaterproof() {
        // 1. DepthSubjectScorer percentile normalization & anti-shoulder-bleed face scoring
        val flat = FloatArray(100) { 3.5f }
        assertFalse(DepthSubjectScorer.normalizeDepthMapInPlace(flat))

        val depthGrid = FloatArray(100 * 100) { 10f }
        // Foreground subject body occupies lower-middle right (depth ~ 80), single outlier spike = 9999
        depthGrid[0] = 9999f
        for (y in 30 until 90) {
            for (x in 35 until 65) {
                depthGrid[y * 100 + x] = 80f
            }
        }
        // Distant background head peeking just above shoulder at (48..55, 20..30) stays at depth = 10
        assertTrue(DepthSubjectScorer.normalizeDepthMapInPlace(depthGrid))
        val fgScore = DepthSubjectScorer.scoreFaceDepth(
            depthGrid, 100, 100,
            PersonMemoryEngine.FaceBox(0.38f, 0.32f, 0.50f, 0.44f)
        )
        val peekingBgScore = DepthSubjectScorer.scoreFaceDepth(
            depthGrid, 100, 100,
            PersonMemoryEngine.FaceBox(0.48f, 0.20f, 0.55f, 0.29f)
        )
        assertTrue("Foreground subject must score high 3D depth, got $fgScore", fgScore >= 0.85f)
        assertTrue("Peeking background head above foreground shoulder must stay clamped low (<=0.15), got $peekingBgScore", peekingBgScore <= 0.15f)

        // 2. 3D Depth + U2-Net-P Saliency Fusion in classifyFaceSalience:
        //    - Bar Photo: foreground man (U2=0.88, Depth=0.56) stays PRIMARY; distant bartender
        //      who fooled U2-Net-P (U2=0.27 > 0.24) is caught by 3D depth (0.14) -> BACKGROUND_PASSERBY!
        //    - Foreground co-subject near frame edge where U2-Net-P dipped (U2=0.20, Depth=0.72)
        //      is RESCUED as PRIMARY_SUBJECT by 3D depth!
        //    - Bottom-left walking silhouette (U2=0.00, Depth=0.99, centerY=0.82, yaw=65) STILL dropped!
        val barSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = PersonMemoryEngine.FaceBox(0.39f, 0.31f, 0.50f, 0.42f),
                    sharpnessScore = 15f, edgeAcuityScore = 27f, absEulerY = 65f,
                    aiSubjectSaliency = 0.88f, aiDepthScore = 0.56f, relMaxDim = 0.085f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1,
                    box = PersonMemoryEngine.FaceBox(0.49f, 0.49f, 0.535f, 0.535f),
                    sharpnessScore = 19f, edgeAcuityScore = 38f, absEulerY = 25f,
                    aiSubjectSaliency = 0.27f, aiDepthScore = 0.14f, relMaxDim = 0.044f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, barSalience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, barSalience[1])

        val edgeFriendSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = PersonMemoryEngine.FaceBox(0.42f, 0.35f, 0.52f, 0.48f),
                    sharpnessScore = 22f, edgeAcuityScore = 36f,
                    aiSubjectSaliency = 0.96f, aiDepthScore = 0.78f, relMaxDim = 0.10f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1,
                    box = PersonMemoryEngine.FaceBox(0.10f, 0.36f, 0.188f, 0.48f),
                    sharpnessScore = 20f, edgeAcuityScore = 34f,
                    aiSubjectSaliency = 0.20f, aiDepthScore = 0.72f, relMaxDim = 0.088f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 2,
                    box = PersonMemoryEngine.FaceBox(0.21f, 0.78f, 0.258f, 0.87f),
                    sharpnessScore = 18f, edgeAcuityScore = 30f, absEulerY = 65f,
                    aiSubjectSaliency = 0.00f, aiDepthScore = 0.99f, relMaxDim = 0.048f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, edgeFriendSalience[0])
        assertEquals("Edge co-subject in front 3D depth plane must be rescued by Depth Anything V2", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, edgeFriendSalience[1])
        assertEquals("Bottom-edge turned-away walking silhouette must stay BACKGROUND_PASSERBY", FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, edgeFriendSalience[2])

        // 3. Named-only live background matching + Silent Background Sighting Memory retroactive promotion!
        val rng = java.util.Random(1800L)
        fun unitVec(): FloatArray {
            val v = FloatArray(512) { rng.nextGaussian().toFloat() }
            return FaceClusteringEngine.l2Normalize(v)
        }
        fun mix(a: FloatArray, b: FloatArray, cosTarget: Float): FloatArray {
            // Make b orthogonal to a first so dot(a, out) == cosTarget accurately!
            val dot = FaceClusteringEngine.cosineSimilarity(a, b)
            val orth = FloatArray(512) { b[it] - dot * a[it] }
            val orthNorm = FaceClusteringEngine.l2Normalize(orth)
            val sinTarget = kotlin.math.sqrt((1f - cosTarget * cosTarget).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { a[it] * cosTarget + orthNorm[it] * sinTarget })
        }

        val alexBase = unitVec()
        val rivalBase = unitVec()
        val alexUnnamedSingleton = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alex",
            centroid = alexBase,
            sampleCount = 1,
            isNamed = false,
            photoIds = setOf("p_existing")
        )
        val alexUnnamedBurst = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alex",
            centroid = alexBase,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p1", "p2"),
            minPhotoEpochMs = 1_000_000L,
            maxPhotoEpochMs = 1_008_000L
        )
        val alexUnnamedRecurring = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alex",
            centroid = alexBase,
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("p_existing", "p2"),
            minPhotoEpochMs = 1_000_000L,
            maxPhotoEpochMs = 1_120_000L
        )
        val alexNamed = alexUnnamedSingleton.copy(sampleCount = 8, isNamed = true)
        val rivalNamed = FaceClusteringEngine.ClusterCandidate("p_rival", rivalBase, sampleCount = 5, isNamed = true, photoIds = setOf("p_r1"))

        val strongCameo = mix(alexBase, unitVec(), 0.58f)
        val weakCameo = mix(alexBase, unitVec(), 0.45f)
        // Live scan: 1-photo strangers & rapid 8-second bursts NEVER absorb background passersby,
        // while recurring (>= 2 distinct non-burst photos) & Named people match clear cameos immediately!
        assertNull(
            "Unnamed 1-photo stranger must not absorb background passersby",
            FaceClusteringEngine.findBestMatchingCluster(strongCameo, listOf(alexUnnamedSingleton), isBackgroundPasserby = true)
        )
        assertNull(
            "Unnamed 8s burst cluster must not absorb background passersby",
            FaceClusteringEngine.findBestMatchingCluster(strongCameo, listOf(alexUnnamedBurst), isBackgroundPasserby = true)
        )
        assertEquals(
            "Unnamed recurring person (2+ non-burst photos) MUST match clear background cameo",
            "p_alex",
            FaceClusteringEngine.findBestMatchingCluster(strongCameo, listOf(alexUnnamedRecurring), isBackgroundPasserby = true)?.personId
        )
        assertEquals(
            "Named person MUST match clear background cameo immediately",
            "p_alex",
            FaceClusteringEngine.findBestMatchingCluster(strongCameo, listOf(alexNamed), isBackgroundPasserby = true)?.personId
        )

        // Retroactive promotion from silent background_face_memory when Alex is named OR recurring (2+ non-burst):
        val twinLikeVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { alexBase[it] * 0.56f + rivalBase[it] * 0.55f })
        val sightings = listOf(
            FaceClusteringEngine.BackgroundMemorySighting("bg_hit1", "photo_cameo_1", strongCameo, 0.1f, 0.2f, 0.15f, 0.26f, 0.65f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_hit1_dup", "photo_cameo_1", mix(alexBase, unitVec(), 0.53f), 0.7f, 0.2f, 0.75f, 0.26f, 0.55f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_weak", "photo_weak", weakCameo, 0.2f, 0.2f, 0.25f, 0.26f, 0.60f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_excluded", "photo_excluded", strongCameo, 0.2f, 0.2f, 0.25f, 0.26f, 0.70f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_present", "p_existing", strongCameo, 0.2f, 0.2f, 0.25f, 0.26f, 0.70f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_ambig", "photo_ambig", twinLikeVec, 0.2f, 0.2f, 0.25f, 0.26f, 0.70f)
        )
        // Refuses 1-photo singleton and rapid burst!
        assertTrue(
            FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(alexUnnamedSingleton, listOf(alexUnnamedSingleton, rivalNamed), sightings).isEmpty()
        )
        assertTrue(
            FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(alexUnnamedBurst, listOf(alexUnnamedBurst, rivalNamed), sightings).isEmpty()
        )
        // Promotes ONLY the single strongest unambiguous cameo (`bg_hit1`), skipping dup/weak/excluded/already-present/ambiguous!
        val promotedRecurring = FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(
            anchor = alexUnnamedRecurring,
            allClusters = listOf(alexUnnamedRecurring, rivalNamed),
            sightings = sightings,
            excludedPhotoIdsForAnchor = setOf("photo_excluded"),
            alreadyPresentPhotoIdsForAnchor = setOf("p_existing")
        )
        assertEquals("Expected recurring unnamed cameo promotion", 1, promotedRecurring.size)
        val promoted = FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(
            anchor = alexNamed,
            allClusters = listOf(alexNamed, rivalNamed),
            sightings = sightings,
            excludedPhotoIdsForAnchor = setOf("photo_excluded"),
            alreadyPresentPhotoIdsForAnchor = setOf("p_existing")
        )
        assertEquals("Expected exactly 1 clean promoted cameo, got $promoted", 1, promoted.size)
        assertEquals("bg_hit1", promoted[0].sighting.bgFaceId)
        assertEquals("photo_cameo_1", promoted[0].sighting.itemId)
    }

    @Test
    fun v181_largeLibraryOomGuards_linearOutlierDetectorAndCrashReportFormatting() {
        val rng = java.util.Random(1810L)
        fun unitVec(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        fun mix(a: FloatArray, b: FloatArray, cosTarget: Float): FloatArray {
            val dot = FaceClusteringEngine.cosineSimilarity(a, b)
            val orth = FaceClusteringEngine.l2Normalize(FloatArray(512) { b[it] - dot * a[it] })
            val sinTarget = kotlin.math.sqrt((1f - cosTarget * cosTarget).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { a[it] * cosTarget + orth[it] * sinTarget })
        }

        // 1. Bounded Global Graph Consolidation: 700 clusters (above 550 cap) must NEVER OOM,
        //    must stay fast, and MUST still merge the split Named + Recurring clusters!
        val mainBase = unitVec()
        val splitA = FaceClusteringEngine.ClusterCandidate(
            personId = "p_named_a",
            centroid = mainBase,
            sampleCount = 45,
            isNamed = true,
            photoIds = setOf("img_a1", "img_a2"),
            exemplarEmbeddings = listOf(mainBase, mix(mainBase, unitVec(), 0.84f))
        )
        val splitBVec = mix(mainBase, unitVec(), 0.72f)
        val splitB = FaceClusteringEngine.ClusterCandidate(
            personId = "p_split_b",
            centroid = splitBVec,
            sampleCount = 12,
            isNamed = false,
            photoIds = setOf("img_b1", "img_b2"),
            exemplarEmbeddings = listOf(splitBVec, mix(mainBase, unitVec(), 0.70f))
        )
        val bigPool = ArrayList<FaceClusteringEngine.ClusterCandidate>(702)
        bigPool.add(splitA)
        bigPool.add(splitB)
        for (i in 0 until 700) {
            val v = unitVec()
            bigPool.add(
                FaceClusteringEngine.ClusterCandidate(
                    personId = "p_rand_$i",
                    centroid = v,
                    sampleCount = 1,
                    isNamed = false,
                    photoIds = setOf("img_r_$i"),
                    exemplarEmbeddings = listOf(v)
                )
            )
        }
        val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(bigPool)
        assertTrue(
            "Priority-bounded global consolidation must still unify split named cluster in 700-cluster pool: $groups",
            groups.any { it.targetPersonId == "p_named_a" && "p_split_b" in it.sourcePersonIds }
        )

        // 2. Exact O(N) linear outlier detection on a 300-face cluster: ejects ONLY the lone stranger
        //    while keeping all 300 core faces AND protecting 2 corroborating cosplay/style peers!
        val coreBase = unitVec()
        val cosplayBase = unitVec()
        val strangerVec = unitVec()
        val faces = ArrayList<Pair<String, FloatArray>>(305)
        for (i in 0 until 300) {
            faces.add("core_$i" to mix(coreBase, unitVec(), 0.72f))
        }
        faces.add("cosplay_1" to cosplayBase)
        faces.add("cosplay_2" to mix(cosplayBase, unitVec(), 0.80f))
        faces.add("stranger_only" to strangerVec)

        val outliers = FaceClusteringEngine.findOutlierFaceIds(faces)
        assertEquals(listOf("stranger_only"), outliers)

        // 3. Persistent CrashLogRecorder formats clean bounded diagnostic reports!
        val hugeMsg = "X".repeat(20_000)
        val report = com.luminagallery.drive.data.local.CrashLogRecorder.formatCrashReport(
            versionName = "1.8.1",
            versionCode = 9,
            androidApi = 35,
            deviceLabel = "Xiaomi 14",
            threadName = "DefaultDispatcher-worker-1",
            usedHeapMb = 240L,
            maxHeapMb = 512L,
            timestampEpochMs = 1_700_000_000_000L,
            throwable = IllegalStateException(hugeMsg)
        )
        assertTrue(report.contains("Version: 1.8.1 (code 9)"))
        assertTrue(report.contains("Xiaomi 14 · Android API 35"))
        assertTrue(report.contains("Heap: 240 MB / 512 MB"))
        assertTrue("Report must stay strictly bounded <= 12,000 chars, got ${report.length}", report.length <= 12_000)
        assertTrue(report.endsWith("...[truncated]"))
    }

    @Test
    fun v190_glintR100Fiqa_petDualCropFusion_personSceneSearchAndVisualBursts() {
        // 1. GlintR100-calibrated FIQA & QMagFace quality-weighted prototype pooling
        assertTrue(
            "GlintR100 non-face norm 14.8 with mid SCRFD must be rejected",
            FaceClusteringEngine.isArcFaceR50NormUnrecognizable(14.8f, 0.80f, isFlagshipR100 = true)
        )
        assertTrue(
            "GlintR100 weak norm 15.6 with weak SCRFD 0.68 must be rejected",
            FaceClusteringEngine.isArcFaceR50NormUnrecognizable(15.6f, 0.68f, isFlagshipR100 = true)
        )
        assertFalse(
            "Real dark/blurred GlintR100 face (min=16.41) must NEVER be dropped",
            FaceClusteringEngine.isArcFaceR50NormUnrecognizable(16.45f, 0.65f, isFlagshipR100 = true)
        )
        val crispWeight = FaceClusteringEngine.computeCentroidUpdateWeight(
            faceQuality = 0.78f,
            existingSampleCount = 12,
            rawFeatureNorm = 24.5f,
            isFlagshipR50OrR100 = true
        )
        val weakWeight = FaceClusteringEngine.computeCentroidUpdateWeight(
            faceQuality = 0.50f,
            existingSampleCount = 12,
            rawFeatureNorm = 17.0f,
            isFlagshipR50OrR100 = true
        )
        val driftBlockedWeight = FaceClusteringEngine.computeCentroidUpdateWeight(
            faceQuality = 0.50f,
            existingSampleCount = 12,
            rawFeatureNorm = 16.0f,
            isFlagshipR50OrR100 = true
        )
        assertEquals(1.0f, crispWeight, 1e-4f)
        assertTrue("Weak-norm face must carry substantially reduced prototype weight ($weakWeight)", weakWeight in 0.15f..0.40f)
        assertEquals("Very low-norm face on established cluster must not drift prototypes", 0f, driftBlockedWeight, 1e-4f)

        // 2. Pet Dual-Crop DINOv2 Fusion (0.75 body + 0.25 head -> 384-dim unit vector)
        val rng = java.util.Random(1900L)
        val body = FaceClusteringEngine.l2Normalize(FloatArray(384) { rng.nextGaussian().toFloat() })
        val head = FaceClusteringEngine.l2Normalize(FloatArray(384) { rng.nextGaussian().toFloat() })
        val fused = PetVisualEmbeddingEngine.fuseDualCropPetVectors(body, head, headWeight = 0.25f)
        assertEquals(384, fused.size)
        val simToBody = FaceClusteringEngine.cosineSimilarity(fused, body)
        val simToHead = FaceClusteringEngine.cosineSimilarity(fused, head)
        assertTrue("Fused pet vector must stay strongly aligned with body ($simToBody) while lifting head match ($simToHead)",
            simToBody > 0.90f && simToHead > FaceClusteringEngine.cosineSimilarity(body, head) + 0.20f)

        // 3. Natural-language Person + Scene + Year Smart Search parser
        val people = listOf(
            SemanticEmbeddingCodec.NamedSearchTarget("p_mary", "Mary"),
            SemanticEmbeddingCodec.NamedSearchTarget("p_mj", "Mary Jane"),
            SemanticEmbeddingCodec.NamedSearchTarget("p_alex", "Alex"),
            SemanticEmbeddingCodec.NamedSearchTarget("p_lisa", "Lisa")
        )
        val q1 = SemanticEmbeddingCodec.parsePersonAndSceneQuery("Alex on the beach", people)
        assertEquals(listOf("p_alex"), q1.matchedPersonIds)
        assertNull(q1.yearFilter)
        assertEquals("beach", q1.remainingSceneQuery)

        val q2 = SemanticEmbeddingCodec.parsePersonAndSceneQuery("Mary Jane with cat 2024", people)
        assertEquals(listOf("p_mj"), q2.matchedPersonIds)
        assertEquals(2024, q2.yearFilter)
        assertEquals("cat", q2.remainingSceneQuery)

        val q3 = SemanticEmbeddingCodec.parsePersonAndSceneQuery("Alex & Lisa", people)
        assertEquals(listOf("p_alex", "p_lisa"), q3.matchedPersonIds)
        assertEquals("", q3.remainingSceneQuery)

        val q4 = SemanticEmbeddingCodec.parsePersonAndSceneQuery("red jacket at sunset", people)
        assertTrue(q4.matchedPersonIds.isEmpty())
        assertNull(q4.yearFilter)
        assertEquals("red jacket at sunset", q4.remainingSceneQuery)

        val q5 = SemanticEmbeddingCodec.parsePersonAndSceneQuery("2024", people)
        assertTrue(q5.matchedPersonIds.isEmpty())
        assertNull("Standalone year stays handled by existing date/token search", q5.yearFilter)

        // 4. MobileCLIP int8 visual burst & near-duplicate retake classification
        val baseVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val nearDupVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { baseVec[it] * 0.94f + rng.nextGaussian().toFloat() * 0.015f })
        val diffSceneVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val baseBlob = SemanticEmbeddingCodec.encodeInt8(baseVec)
        val nearDupBlob = SemanticEmbeddingCodec.encodeInt8(nearDupVec)
        val diffBlob = SemanticEmbeddingCodec.encodeInt8(diffSceneVec)

        assertTrue(SemanticEmbeddingCodec.cosineSimilarityInt8(baseBlob, nearDupBlob) >= 0.90f)
        assertTrue(SemanticEmbeddingCodec.cosineSimilarityInt8(baseBlob, diffBlob) < 0.30f)

        assertEquals(
            com.luminagallery.drive.data.local.LocalMediaRepository.Companion.VisualBurstMatchKind.RAPID_BURST,
            com.luminagallery.drive.data.local.LocalMediaRepository.classifyVisualBurstMatch(1_800L, true, baseBlob, nearDupBlob)
        )
        assertEquals(
            "Rapid 2s shots of totally different scenes must NOT be falsely grouped as a burst",
            com.luminagallery.drive.data.local.LocalMediaRepository.Companion.VisualBurstMatchKind.NONE,
            com.luminagallery.drive.data.local.LocalMediaRepository.classifyVisualBurstMatch(1_800L, true, baseBlob, diffBlob)
        )
        assertEquals(
            "Retaken near-identical selfie 18s later must be grouped as VISUAL_RETAKE",
            com.luminagallery.drive.data.local.LocalMediaRepository.Companion.VisualBurstMatchKind.VISUAL_RETAKE,
            com.luminagallery.drive.data.local.LocalMediaRepository.classifyVisualBurstMatch(18_000L, true, baseBlob, nearDupBlob)
        )
        assertEquals(
            com.luminagallery.drive.data.local.LocalMediaRepository.Companion.VisualBurstMatchKind.NONE,
            com.luminagallery.drive.data.local.LocalMediaRepository.classifyVisualBurstMatch(18_000L, true, baseBlob, diffBlob)
        )
    }

    @Test
    fun v191StressAuditFixes_uprightOracleDimForegroundStageSalienceDollVetoAndCatCalibration() {
        // 1. Upright ROI Orientation Oracle: triggers on >=42deg roll or <18.5 norm (mid/large faces),
        //    stays 0-ms idle on normal upright portraits, and only accepts substantial norm jumps.
        assertTrue(
            "Normal upright crisp face must skip upright ROI oracle (0 ms overhead)",
            FaceClusteringEngine.selectUprightRefinementAngles(
                eyeRollClockwiseDegrees = 6f,
                rawFeatureNorm = 23.4f,
                isFlagshipR50OrR100 = true,
                minFacePx = 120f
            ).isEmpty()
        )
        val sidewaysAngles = FaceClusteringEngine.selectUprightRefinementAngles(
            eyeRollClockwiseDegrees = 88f,
            rawFeatureNorm = 19.8f,
            isFlagshipR50OrR100 = true,
            minFacePx = 96f
        )
        assertEquals("90deg sideways selfie must propose -88deg upright undo angle", listOf(-88f), sidewaysAngles)

        val upsideDownAngles = FaceClusteringEngine.selectUprightRefinementAngles(
            eyeRollClockwiseDegrees = 4f,
            rawFeatureNorm = 12.4f,
            isFlagshipR50OrR100 = true,
            minFacePx = 110f
        )
        assertEquals(
            "Upside-down face with upright-biased landmarks & collapsed norm must test 180/90/270deg",
            listOf(180f, 90f, 270f),
            upsideDownAngles
        )
        assertTrue(
            "Tiny <48px crowd speck must never trigger upright ROI oracle",
            FaceClusteringEngine.selectUprightRefinementAngles(
                eyeRollClockwiseDegrees = 90f,
                rawFeatureNorm = 12.0f,
                isFlagshipR50OrR100 = true,
                minFacePx = 32f
            ).isEmpty()
        )
        assertTrue(
            "Distant crowd face (rw=0.05, 52px) with low norm must NOT trigger 3-angle cardinal oracle (0 ms crowd overhead)",
            FaceClusteringEngine.selectUprightRefinementAngles(
                eyeRollClockwiseDegrees = 5f,
                rawFeatureNorm = 15.0f,
                isFlagshipR50OrR100 = true,
                minFacePx = 52f,
                relWidth = 0.05f
            ).isEmpty()
        )
        assertFalse(
            "Confirmed foreground compressed WhatsApp/Instagram mirror selfie (34px on 306px photo, rw=0.11, s=8.2, c=13.0, e=14.9) must survive blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 34f, faceHeightPx = 40f, imageWidthPx = 306f, imageHeightPx = 306f,
                sharpnessScore = 8.2f, contrastScore = 13.0f, isGroupPhoto = false,
                edgeAcuityScore = 14.9f, isConfirmedForegroundSubject = true
            )
        )
        assertTrue(
            "Norm jump 12.4 -> 23.1 must be accepted",
            FaceClusteringEngine.shouldAcceptUprightRefinement(12.4f, 23.1f, isFlagshipR100 = true)
        )
        assertFalse(
            "Tiny noise wiggle 18.0 -> 19.1 (< +1.8) must NOT replace original embedding",
            FaceClusteringEngine.shouldAcceptUprightRefinement(18.0f, 19.1f, isFlagshipR100 = true)
        )
        assertFalse(
            "Non-face crop jumping 9.0 -> 14.5 (< 17.0 floor) must NEVER be accepted",
            FaceClusteringEngine.shouldAcceptUprightRefinement(9.0f, 14.5f, isFlagshipR100 = true)
        )

        // 2. Dim-light / night-mode confirmed foreground subject protection in isFaceTooBlurryOrLowRes
        //    Mirror selfie (sal=1.00, SCRFD=0.81, rw=0.11, s=8.2, c=13.0, e=14.9) & ballroom dancers
        //    (s=5.9, c=18.2, e=16.4) must pass when confirmed foreground, while unconfirmed background
        //    passersby with identical soft blur metrics stay strictly rejected!
        assertFalse(
            "Confirmed foreground dim mirror selfie (s=8.2, c=13.0, e=14.9) must survive blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 88f, faceHeightPx = 104f, imageWidthPx = 800f, imageHeightPx = 800f,
                sharpnessScore = 8.2f, contrastScore = 13.0f, isGroupPhoto = false,
                edgeAcuityScore = 14.9f, isConfirmedForegroundSubject = true
            )
        )
        assertTrue(
            "Unconfirmed background walker with identical dim/soft metrics (s=8.2, c=13.0, e=14.9) must still be dropped",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 88f, faceHeightPx = 104f, imageWidthPx = 800f, imageHeightPx = 800f,
                sharpnessScore = 8.2f, contrastScore = 13.0f, isGroupPhoto = false,
                edgeAcuityScore = 14.9f, isConfirmedForegroundSubject = false
            )
        )
        assertFalse(
            "Confirmed foreground dark ballroom dancer (s=5.9, c=18.2, e=16.4) must survive blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 78f, faceHeightPx = 92f, imageWidthPx = 1024f, imageHeightPx = 768f,
                sharpnessScore = 5.9f, contrastScore = 18.2f, isGroupPhoto = true,
                edgeAcuityScore = 16.4f, isConfirmedForegroundSubject = true
            )
        )

        // 3. Stage performers with high AI saliency (sal=0.72..0.75, rw=0.041) in front of 4 dark audience
        //    heads must remain PRIMARY_SUBJECT instead of being overridden by wideDenseCrowdNoSubject!
        val stageAndAudience = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.32f, 0.14f, 0.361f, 0.195f),
                sharpnessScore = 23.6f, edgeAcuityScore = 56.1f, aiSubjectSaliency = 0.72f, relMaxDim = 0.046f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.61f, 0.16f, 0.650f, 0.215f),
                sharpnessScore = 16.1f, edgeAcuityScore = 55.5f, aiSubjectSaliency = 0.75f, relMaxDim = 0.045f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 2, box = PersonMemoryEngine.FaceBox(0.10f, 0.76f, 0.132f, 0.800f),
                sharpnessScore = 18.0f, edgeAcuityScore = 35.0f, aiSubjectSaliency = 0.04f, relMaxDim = 0.036f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 3, box = PersonMemoryEngine.FaceBox(0.25f, 0.78f, 0.281f, 0.820f),
                sharpnessScore = 16.0f, edgeAcuityScore = 32.0f, aiSubjectSaliency = 0.02f, relMaxDim = 0.035f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 4, box = PersonMemoryEngine.FaceBox(0.45f, 0.79f, 0.480f, 0.830f),
                sharpnessScore = 15.0f, edgeAcuityScore = 30.0f, aiSubjectSaliency = 0.01f, relMaxDim = 0.034f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 5, box = PersonMemoryEngine.FaceBox(0.75f, 0.77f, 0.782f, 0.810f),
                sharpnessScore = 17.0f, edgeAcuityScore = 31.0f, aiSubjectSaliency = 0.03f, relMaxDim = 0.035f
            )
        )
        val stageTiers = FaceClusteringEngine.classifyFaceSalience(stageAndAudience)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, stageTiers[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, stageTiers[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, stageTiers[2])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, stageTiers[5])

        // 4. MobileCLIP Doll / Mannequin / Statue veto kills COCO plastic baby doll with huge safety margin over real humans/babies
        assertTrue(
            "COCO plastic baby doll (real=0.146, doll=0.280) must be vetoed",
            SemanticEmbeddingCodec.isDollStatueOrMannequinScore(realFaceScore = 0.146f, dollScore = 0.280f)
        )
        assertFalse(
            "Worst-case real child / selfie (real=0.135, doll=0.155) must NEVER be vetoed",
            SemanticEmbeddingCodec.isDollStatueOrMannequinScore(realFaceScore = 0.135f, dollScore = 0.155f)
        )

        // 5. Pure 608-d DINOv2 cat thresholds with L*-balanced fur separation stay safely above cross-cat rivals
        assertEquals(
            0.775f,
            PetRecognitionEngine.singletonThresholdFor(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, PetRecognitionEngine.PetSpecies.CAT),
            0.0001f
        )
        assertEquals(
            0.745f,
            PetRecognitionEngine.clusterThresholdFor(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, PetRecognitionEngine.PetSpecies.CAT),
            0.0001f
        )

        // 6. Guard ORT 1.32.0 selective XNNPACK & NNAPI gates:
        //    - Static-shape float models without dynamic Resize/Softmax (e.g. edge_sam_3x_encoder) use XNNPACK;
        //    - Dynamic-shape models (edge_sam_3x_decoder opset-11 Softmax, SCRFD, RMBG, glintr100 dynamic batch)
        //      must stay off XNNPACK to avoid native SIGSEGV/SIGABRT in XNNPACK kernels;
        //    - INT8 models stay on ARM64 MLAS CPU EP; NNAPI requires static float + API 29..34.
        assertTrue(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldAttachXnnpack(
                enableXnnpack = true,
                isQuantizedInt8 = false,
                hasStaticShape = true
            )
        )
        assertFalse(
            "Dynamic-shape models (e.g. edge_sam_3x_decoder opset-11 Softmax) must never attach XNNPACK",
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldAttachXnnpack(
                enableXnnpack = true,
                isQuantizedInt8 = false,
                hasStaticShape = false
            )
        )
        assertFalse(
            "Dynamic-Resize opt-out models (SCRFD-10G / RMBG-1.4) must stay off XNNPACK",
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldAttachXnnpack(
                enableXnnpack = false,
                isQuantizedInt8 = false,
                hasStaticShape = true
            )
        )
        assertFalse(
            "INT8 QDQ models must stay on ARM64 MLAS CPU EP",
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldAttachXnnpack(
                enableXnnpack = true,
                isQuantizedInt8 = true,
                hasStaticShape = true
            )
        )
        assertTrue(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldTryNnapi(
                sdkInt = 34,
                enableNnapi = true,
                isQuantizedInt8 = false,
                hasStaticShape = true
            )
        )
        assertFalse(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldTryNnapi(
                sdkInt = 28,
                enableNnapi = true,
                isQuantizedInt8 = false,
                hasStaticShape = true
            )
        )
        assertFalse(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldTryNnapi(
                sdkInt = 35,
                enableNnapi = true,
                isQuantizedInt8 = false,
                hasStaticShape = true
            )
        )
        assertFalse(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldTryNnapi(
                sdkInt = 33,
                enableNnapi = true,
                isQuantizedInt8 = false,
                hasStaticShape = false
            )
        )
        assertFalse(
            com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.shouldTryNnapi(
                sdkInt = 33,
                enableNnapi = true,
                isQuantizedInt8 = true,
                hasStaticShape = true
            )
        )
    }

    @Test
    fun v200WorldKnowledgeVerifier_andGroupProfileRecovery_eliminatesCowsStatuesMonkeysPostersAndRescuesDscf5232() {
        // 1. DSCF5232.JPG striped-shirt woman pushing wheelchair: SCRFD=0.85, rw=0.049 (50x68 on 1024px), yaw=53deg
        assertTrue(
            "High-confidence SCRFD group face at rw=0.049 must enable neural 3/4 profile geometry (maxYaw=68deg)",
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.85f,
                faceWidthPx = 50f,
                faceHeightPx = 68f,
                imageWidthPx = 1024f
            )
        )
        assertTrue(
            "DSCF5232 striped-shirt woman (yaw=53deg, rw=0.049, 50x68px) must pass isHumanFaceGeometryValid",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 590f, bboxTop = 360f, bboxRight = 640f, bboxBottom = 428f,
                imageWidthPx = 1024f, imageHeightPx = 1530f,
                eulerY = 53f, eulerX = 4f,
                eyeA = FaceClusteringEngine.Point2D(608f, 384f),
                eyeB = FaceClusteringEngine.Point2D(628f, 384f),
                nose = FaceClusteringEngine.Point2D(626f, 400f),
                mouth = FaceClusteringEngine.Point2D(621f, 415f),
                hasClassification = true,
                minFacePx = 28f,
                isGroupPhoto = true,
                allowNeuralProfileGeometry = FaceClusteringEngine.shouldAllowNeuralProfileGeometry(0.85f, 50f, 68f, 1024f)
            )
        )
        assertFalse(
            "Distant tiny <4% crowd face (rw=0.035) must NOT unlock 68deg side-profile geometry",
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.85f,
                faceWidthPx = 36f,
                faceHeightPx = 46f,
                imageWidthPx = 1024f
            )
        )

        // 2. Open-Vocabulary MobileCLIP2-S0 Human World-Knowledge Verifier
        //    Exact measured scores from user screenshots + 160 real humans (0/160 false vetoes!)
        assertTrue(
            "Swarovski storefront poster (real=0.237, poster=0.280) must be vetoed",
            SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.237f, posterScore = 0.280f, statueScore = 0.157f, dollScore = 0.218f, monkeyScore = 0.080f
            )
        )
        assertTrue(
            "Bronze bust statue tight 1.15x head crop next to Sara (real=0.224, statue=0.253) must be vetoed",
            SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.224f, posterScore = -1f, statueScore = 0.253f, dollScore = 0.206f, monkeyScore = 0.160f,
                checkPoster = false, checkStatueOrDoll = true, checkMonkey = true
            )
        )
        assertTrue(
            "COCO plastic baby doll tight 1.15x crop (real=0.200, doll=0.261) must be vetoed",
            SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.200f, posterScore = -1f, statueScore = 0.108f, dollScore = 0.261f, monkeyScore = 0.080f,
                checkPoster = false, checkStatueOrDoll = true, checkMonkey = true
            )
        )
        assertTrue(
            "Zoo monkey face (real=0.160, monkey=0.268) must be vetoed",
            SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.160f, posterScore = 0.090f, statueScore = 0.085f, dollScore = 0.110f, monkeyScore = 0.268f
            )
        )
        assertFalse(
            "Sara holding camera next to bust (real=0.241, statue=0.095, doll=0.129) must NEVER be vetoed",
            SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.241f, posterScore = 0.116f, statueScore = 0.095f, dollScore = 0.129f, monkeyScore = 0.110f
            )
        )
        assertFalse(
            "Worst-case real human across 160 selfies & babies at 1.15x (doll-real=+0.041, stat-real=-0.058) must NEVER be vetoed",
            SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.190f, posterScore = 0.181f, statueScore = 0.132f, dollScore = 0.231f, monkeyScore = 0.154f
            )
        )

        // 3. Open-Vocabulary MobileCLIP2-S0 Domestic Pet World-Knowledge Verifier
        assertTrue(
            "Dutch pasture cow labeled as Dog (bestPet=0.137, cow=0.291) must be vetoed",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.137f, claimedSpeciesScore = 0.137f, bestNonPetScore = 0.291f,
                sceneBestPetScore = 0.110f, sceneWildOrFarmScore = 0.262f
            )
        )
        assertTrue(
            "Bronze bust next to Sara labeled as Dog (bestPet=0.124, statue=0.293) must be vetoed",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.124f, claimedSpeciesScore = 0.114f, bestNonPetScore = 0.293f
            )
        )
        assertTrue(
            "White stone garden statue in grass labeled as Dog (bestPet=0.151, statue=0.259) must be vetoed",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.151f, claimedSpeciesScore = 0.114f, bestNonPetScore = 0.259f
            )
        )
        assertTrue(
            "Zoo monkey back-of-head labeled as Dog (bestPet=0.212, monkey=0.244, zoo scene=0.263) must be vetoed",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.212f, claimedSpeciesScore = 0.212f, bestNonPetScore = 0.244f,
                sceneBestPetScore = 0.195f, sceneWildOrFarmScore = 0.263f
            )
        )
        assertFalse(
            "Real domestic dog brought to a farm pasture (dog=0.310, cow=0.210, farm scene=0.260) must STAY KEPT!",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.310f, claimedSpeciesScore = 0.310f, bestNonPetScore = 0.210f,
                sceneBestPetScore = 0.180f, sceneWildOrFarmScore = 0.260f
            )
        )
        assertFalse(
            "Real fluffy Newfoundland dog (dog=0.176, monkey=0.189 < 0.215 floor) must STAY KEPT!",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.176f, claimedSpeciesScore = 0.176f, bestNonPetScore = 0.189f
            )
        )

        // 4. Android aapt2 strips `.gz` from `assets/mobileclip_bpe.txt.gz` -> plain UTF-8 `assets/mobileclip_bpe.txt`:
        //    verify ClipBpeTokenizer.loadFromAutoDetectedStream loads BOTH plain text and GZIP identically!
        val bpeFile = listOf(
            java.io.File("src/main/assets/mobileclip_bpe.txt.gz"),
            java.io.File("app/src/main/assets/mobileclip_bpe.txt.gz")
        ).firstOrNull { it.isFile }
        assertNotNull("mobileclip_bpe.txt.gz must exist for plain/gzip parity test", bpeFile)
        val plainBytes = bpeFile!!.inputStream().use { java.util.zip.GZIPInputStream(it).readBytes() }
        val tokGzip = bpeFile.inputStream().use { ClipBpeTokenizer.loadFromAutoDetectedStream(it) }
        val tokPlain = java.io.ByteArrayInputStream(plainBytes).use { ClipBpeTokenizer.loadFromAutoDetectedStream(it) }
        assertEquals(
            "Plain aapt2-stripped mobileclip_bpe.txt must tokenize identically to .txt.gz",
            tokGzip.tokenize("a bronze bust statue next to a person").toList(),
            tokPlain.tokenize("a bronze bust statue next to a person").toList()
        )
    }

    @Test
    fun v210Expansion_findSimilarExclusionSearchCreativeMathAndBilingualQueries() {
        // 1. Visual "Find Similar Photos" int8 cosine ranking
        val anchorFloat = FloatArray(SemanticEmbeddingCodec.EMBEDDING_DIM) { idx -> if (idx % 4 == 0) 1f else 0f }
        val nearFloat = FloatArray(SemanticEmbeddingCodec.EMBEDDING_DIM) { idx -> if (idx % 4 == 0) 0.96f else if (idx % 4 == 1) 0.15f else 0f }
        val farFloat = FloatArray(SemanticEmbeddingCodec.EMBEDDING_DIM) { idx -> if (idx % 4 == 2) 1f else 0f }
        val anchorBlob = SemanticEmbeddingCodec.encodeInt8(anchorFloat)
        val nearBlob = SemanticEmbeddingCodec.encodeInt8(nearFloat)
        val farBlob = SemanticEmbeddingCodec.encodeInt8(farFloat)

        val ranked = SemanticEmbeddingCodec.rankSimilarPhotos(
            anchorBlob = anchorBlob,
            photoBlobs = mapOf("anchor" to anchorBlob, "near" to nearBlob, "far" to farBlob),
            excludeItemId = "anchor",
            minScore = 0.65f
        )
        assertEquals("Similar photos must exclude anchor and keep only visually close match", listOf("near"), ranked.keys.toList())
        assertTrue("Near visual match cosine must be > 0.90, got ${ranked["near"]}", (ranked["near"] ?: 0f) > 0.90f)

        // 2. Natural-language exclusions + bilingual Dutch/English queries
        val known = listOf(
            SemanticEmbeddingCodec.NamedSearchTarget("p_sara", "Sara"),
            SemanticEmbeddingCodec.NamedSearchTarget("p_bob", "Bob")
        )
        val noPeople = SemanticEmbeddingCodec.parsePersonAndSceneQuery("sunset without people", known)
        assertTrue("sunset without people must set excludePeople=true", noPeople.excludePeople)
        assertEquals("sunset", noPeople.remainingSceneQuery)

        val dutchNoPeople = SemanticEmbeddingCodec.parsePersonAndSceneQuery("zonsondergang zonder mensen 2025", known)
        assertTrue("zonsondergang zonder mensen must set excludePeople=true", dutchNoPeople.excludePeople)
        assertEquals(2025, dutchNoPeople.yearFilter)
        assertEquals("sunset", SemanticEmbeddingCodec.prepareSemanticQueryText(dutchNoPeople.remainingSceneQuery))

        val withoutBob = SemanticEmbeddingCodec.parsePersonAndSceneQuery("Sara vacation without Bob", known)
        assertEquals(listOf("p_sara"), withoutBob.matchedPersonIds)
        assertEquals(listOf("p_bob"), withoutBob.excludedPersonIds)
        assertEquals("vacation", withoutBob.remainingSceneQuery)
        assertEquals("statue cows garden", SemanticEmbeddingCodec.prepareSemanticQueryText("standbeeld koeien tuin"))

        // 3. AI Creative Studio math (U2-Net-P Subject Cutout & Depth Anything V2 Bokeh / Color Pop)
        assertEquals(0, com.luminagallery.drive.data.repository.ai.AiCreativeMath.computeCutoutAlpha(0.10f))
        assertEquals(255, com.luminagallery.drive.data.repository.ai.AiCreativeMath.computeCutoutAlpha(0.85f))
        assertEquals(
            "In-focus plane must have 0.0 blur weight",
            0f,
            com.luminagallery.drive.data.repository.ai.AiCreativeMath.computeOutOfFocusWeight(pixelDepth = 0.72f, focusDepth = 0.70f),
            1e-4f
        )
        assertTrue(
            "Distant background depth must get strong bokeh weight (> 0.85)",
            com.luminagallery.drive.data.repository.ai.AiCreativeMath.computeOutOfFocusWeight(pixelDepth = 0.12f, focusDepth = 0.75f) > 0.85f
        )
        // Die-cut white sticker dilation expands a 1x1 center pixel by radius=2 into a 5x5 square
        val mask = IntArray(9 * 9)
        mask[4 * 9 + 4] = 255
        val dilated = com.luminagallery.drive.data.repository.ai.AiCreativeMath.dilateAlphaMask(mask, 9, 9, radius = 2)
        assertEquals(255, dilated[2 * 9 + 2])
        assertEquals(255, dilated[6 * 9 + 6])
        assertEquals(0, dilated[1 * 9 + 4])
        val bounds = com.luminagallery.drive.data.repository.ai.AiCreativeMath.computeNonTransparentBounds(
            alpha = dilated, width = 9, height = 9, minAlpha = 24, paddingPx = 1
        )
        assertNotNull(bounds)
        assertEquals(1, bounds!!.left)
        assertEquals(8, bounds.right)
    }

    @Test
    fun v211Fixes_reviewQueueStabilityPreventsJumpingAndResurrection_andRawExcluded() {
        // 1. Pinned head pair MUST NOT jump when background scan discovers a higher-scoring pair!
        val stabilized = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.stabilizeQueue(
            fresh = listOf("pair_new_high", "pair_pinned", "pair_third"),
            previousOrderKeys = listOf("pair_pinned", "pair_third"),
            pinnedKey = "pair_pinned",
            handledKeys = emptySet(),
            keyOf = { it }
        )
        assertEquals(
            "Currently displayed pair must stay pinned at index 0; new pairs append at the back",
            listOf("pair_pinned", "pair_third", "pair_new_high"),
            stabilized
        )

        // 2. Handled pair MUST NEVER reappear even if a stale in-flight Room emission re-sends it!
        val afterTapYes = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.stabilizeQueue(
            fresh = listOf("pair_pinned", "pair_third", "pair_new_high"),
            previousOrderKeys = listOf("pair_pinned", "pair_third"),
            pinnedKey = null,
            handledKeys = setOf("pair_pinned"),
            keyOf = { it }
        )
        assertEquals(
            "Handled pair must stay removed permanently and advance cleanly to next item",
            listOf("pair_third", "pair_new_high"),
            afterTapYes
        )

        // 3. Any pair touching an in-flight merging cluster MUST be suppressed until merge commits!
        data class PairStub(val a: String, val b: String)
        val inFlight = setOf("p_sara", "p_src1")
        val filtered = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.stabilizeQueue(
            fresh = listOf(PairStub("p_sara", "p_src2"), PairStub("p_cinthy", "p_src3")),
            previousOrderKeys = emptyList(),
            pinnedKey = null,
            handledKeys = setOf("p_sara|p_src1"),
            keyOf = { "${it.a}|${it.b}" },
            isBlocked = { it.a in inFlight || it.b in inFlight }
        )
        assertEquals(listOf(PairStub("p_cinthy", "p_src3")), filtered)

        // 4. RAW camera extensions (.RAF, .DNG, .ARW, .CR3, .NEF) must be detected as RAW media
        assertTrue(com.luminagallery.drive.data.repository.DriveMapper.isRawFile("DSCF4786.RAF", "image/x-fuji-raf"))
        assertTrue(com.luminagallery.drive.data.repository.DriveMapper.isRawFile("IMG_001.DNG", "image/x-adobe-dng"))
        assertTrue(com.luminagallery.drive.data.repository.DriveMapper.isRawFile("DSC01234.ARW", "image/x-sony-arw"))
        assertFalse(com.luminagallery.drive.data.repository.DriveMapper.isRawFile("DSCF4786.JPG", "image/jpeg"))
    }

    @Test
    fun v220Upgrade_sigLip2TokenizerAnd768DimCodecAndWorldKnowledgeCalibration() {
        // 1. Pure-Kotlin Gemma SentencePiece BPE tokenizer merges highest-score pairs and appends EOS=1 / PAD=0
        val tok = com.luminagallery.drive.data.repository.ai.GemmaSentencePieceTokenizer(
            pieceToId = mapOf("a" to 10, "\u2581" to 11, "d" to 12, "o" to 13, "g" to 14, "\u2581d" to 20, "\u2581do" to 21, "\u2581dog" to 22),
            pieceToScore = mapOf("\u2581d" to -10f, "\u2581do" to -5f, "\u2581dog" to -1f),
            byteIds = IntArray(256) { 217 + it }
        )
        val ids = tok.tokenize("A dog", maxLength = 8)
        assertEquals(8, ids.size)
        assertEquals(10L, ids[0]) // 'a'
        assertEquals(22L, ids[1]) // '▁dog'
        assertEquals(1L, ids[2])  // EOS
        assertEquals(0L, ids[3])  // PAD

        // 2. 768-dim SigLIP 2 int8 codec round-trip + cosine fidelity + calibrated rankMatches / rankSimilarPhotos
        val vecA = FloatArray(768) { i -> if (i % 3 == 0) 1f else if (i % 3 == 1) -0.5f else 0.2f }
        val normA = FaceClusteringEngine.l2Normalize(vecA)
        val blobA = com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.encodeInt8(normA)
        assertEquals(768, blobA.size)
        assertTrue(com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.scoreQueryAgainstInt8(normA, blobA) > 0.995f)

        val vecUnrelated = FloatArray(768) { i -> if (i % 2 == 0) 0.5f else -0.5f }
        val blobUnrelated = com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.encodeInt8(vecUnrelated)
        val rankedSim = com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.rankSimilarPhotos(
            anchorBlob = blobA,
            photoBlobs = mapOf("same" to blobA, "other" to blobUnrelated),
            excludeItemId = null
        )
        assertEquals(listOf("same"), rankedSim.keys.toList())

        // 3. SigLIP 2 calibrated Human & Pet World-Knowledge thresholds match empirical LFW/Oxford/User scores
        assertTrue(
            "Bronze bust (statue=+0.100, real=+0.082) must be rejected on SigLIP 2",
            com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.082f, posterScore = 0.055f, statueScore = 0.100f, dollScore = 0.073f, monkeyScore = 0.025f,
                isSigLip2 = true
            )
        )
        assertTrue(
            "Swarovski poster on flat depth plane must be rejected on SigLIP 2",
            com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.094f, posterScore = 0.095f, statueScore = 0.080f, dollScore = 0.069f, monkeyScore = 0.024f,
                isSigLip2 = true, isDepthFlatPlane = true
            )
        )
        assertFalse(
            "Real human face (real=+0.094, poster=+0.059, statue=+0.036) must NEVER be vetoed on SigLIP 2",
            com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                realFaceScore = 0.094f, posterScore = 0.059f, statueScore = 0.036f, dollScore = 0.055f, monkeyScore = 0.028f,
                isSigLip2 = true, isDepthFlatPlane = false
            )
        )
        assertTrue(
            "Dutch cows (nonPet=+0.100 vs dog=+0.069) must be rejected as non-pet on SigLIP 2",
            com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.069f, claimedSpeciesScore = 0.069f, bestNonPetScore = 0.100f,
                sceneBestPetScore = 0.040f, sceneWildOrFarmScore = 0.126f, isSigLip2 = true
            )
        )
        assertFalse(
            "Real domestic dog/cat (pet=+0.097 vs nonPet=+0.082) must be kept on SigLIP 2",
            com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.097f, claimedSpeciesScore = 0.097f, bestNonPetScore = 0.082f, isSigLip2 = true
            )
        )
    }

    @Test
    fun v220Upgrade_dinoV2Base992DimAndDepthFlatnessAndPixelMaskMath() {
        // 1. DINOv2-Base 768-dim visual features produce 992-dim pet embeddings with stricter cat thresholds
        val dinoBaseVec = FloatArray(PetRecognitionEngine.PET_DINOV2_BASE_VISUAL_SLOTS) { i -> if (i % 2 == 0) 1f else -0.5f }
        val petEmb = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetRecognitionEngine.PetSpecies.CAT,
            probs = FloatArray(1000),
            coatDescriptor = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { 0.1f },
            spatialDescriptor = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { 0.1f },
            visualEmbedding = dinoBaseVec
        )
        assertEquals(PetRecognitionEngine.PET_DINOV2_BASE_EMBEDDING_DIM, petEmb.size)
        assertTrue(PetRecognitionEngine.isValidPetEmbeddingDim(petEmb.size))
        assertTrue(PetRecognitionEngine.isDinoBasePetEmbedding(petEmb.size))
        assertEquals(
            PetRecognitionEngine.PET_DINOV2_BASE_CAT_SINGLETON_MATCH_THRESHOLD,
            PetRecognitionEngine.singletonThresholdFor(petEmb.size, PetRecognitionEngine.PetSpecies.CAT),
            1e-4f
        )

        // 2. DepthAnythingV2 flat-plane check distinguishes flat shop window posters from 3D real heads
        val w = 40; val h = 40
        val flatMap = FloatArray(w * h) { 0.52f } // uniform flat glass window plane
        val box = PersonMemoryEngine.FaceBox(0.35f, 0.35f, 0.65f, 0.65f)
        val flatMetrics = com.luminagallery.drive.data.repository.ai.DepthSubjectScorer.measureFaceFlatness(flatMap, w, h, box)
        assertNotNull(flatMetrics)
        assertTrue("Flat window poster must flag as flat plane", flatMetrics!!.isLikelyFlatPrintedPlane)
        assertTrue("Flat window poster must also flag as flush/recessed in wall", flatMetrics.isFlushOrRecessedInWall)

        // Angled storefront window (linear depth slant across glass, recessed/flush relative to frame)
        val slantedWall = FloatArray(w * h) { idx ->
            val x = idx % w
            0.35f + (x / w.toFloat()) * 0.14f
        }
        val slantedMetrics = com.luminagallery.drive.data.repository.ai.DepthSubjectScorer.measureFaceFlatness(slantedWall, w, h, box)
        assertNotNull(slantedMetrics)
        assertTrue("Angled storefront window poster must flag as flush/recessed in wall", slantedMetrics!!.isFlushOrRecessedInWall)

        val headMap = FloatArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            if (x in 14 until 26 && y in 14 until 26) 0.72f + (x - 20) * 0.012f else 0.20f
        }
        val headMetrics = com.luminagallery.drive.data.repository.ai.DepthSubjectScorer.measureFaceFlatness(headMap, w, h, box)
        assertNotNull(headMetrics)
        assertFalse("3D foreground human head must NEVER flag as flat poster", headMetrics!!.isLikelyFlatPrintedPlane)

        // 3. SubjectMaskMath: Selfie Multiclass softmax isolates head + keeps center connected component + crisp 1-2px edge
        val mw = 32; val mh = 32
        val logits = FloatArray(mw * mh * 6)
        for (y in 0 until mh) {
            for (x in 0 until mw) {
                val base = (y * mw + x) * 6
                val inCenterHead = (x - 16) * (x - 16) + (y - 16) * (y - 16) <= 36
                val inCornerStray = x < 4 && y < 4
                logits[base + 0] = if (inCenterHead || inCornerStray) -2f else 3f // bg
                logits[base + 3] = if (inCenterHead || inCornerStray) 4f else -2f // face_skin
            }
        }
        val headAlpha = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.extractHeadAlphaFromSelfieLogits(
            logits = logits,
            width = mw,
            height = mh,
            targetFaceInCrop = PersonMemoryEngine.FaceBox(0.32f, 0.32f, 0.68f, 0.68f)
        )
        assertTrue("Center face pixel must stay solid foreground", headAlpha[16 * mw + 16] > 0.85f)
        assertEquals("Disconnected corner stray hair/face island must be zeroed", 0f, headAlpha[0], 1e-4f)

        val edge = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.computeSoftEdgeGradient(headAlpha, mw, mh)
        assertEquals("Deep interior center must have 0 edge rim intensity", 0f, edge[16 * mw + 16], 1e-4f)
        assertTrue("Boundary pixel must have crisp edge intensity", edge[16 * mw + 22] > 0.35f)

        // 4. EdgeSAM mask selector prefers the tight pet mask over a full-frame background mask
        val ms = 16
        val masksFlat = FloatArray(2 * ms * ms)
        // Mask 0: whole frame background
        for (i in 0 until ms * ms) masksFlat[i] = 5f
        // Mask 1: tight pet box (x=4..12, y=4..12)
        for (y in 0 until ms) for (x in 0 until ms) {
            masksFlat[ms * ms + y * ms + x] = if (x in 4 until 12 && y in 4 until 12) 4f else -4f
        }
        val bestMask = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.selectBestEdgeSamMaskIndex(
            scores = floatArrayOf(0.95f, 0.90f),
            masksFlat = masksFlat,
            numMasks = 2,
            maskSize = ms,
            targetBox = PersonMemoryEngine.FaceBox(0.25f, 0.25f, 0.75f, 0.75f)
        )
        assertEquals("EdgeSAM must pick tight matching pet mask over whole-frame background mask", 1, bestMask)
    }

    @Test
    fun samsungLiftSubject_pointMaskSelectionEdgeRefinementCircularBorderAndPlacement() {
        // 1. EdgeSAM point-prompt mask selector picks the held object & rejects whole-background masks
        val ms = 32
        val plane = ms * ms
        val masks4 = FloatArray(4 * plane) { -4f }
        // Mask 0: whole background (covers all 4 corners)
        for (i in 0 until plane) masks4[i] = 4f
        // Mask 1: distinct small mug at left (x=6..12, y=10..20)
        for (y in 10..20) for (x in 6..12) masks4[1 * plane + y * ms + x] = 5f
        // Mask 2: whole foreground object around (x=4..16, y=6..26)
        for (y in 6..26) for (x in 4..16) masks4[2 * plane + y * ms + x] = 5f
        // Mask 3: huge background wall touching 3+ corners
        for (y in 0 until ms) for (x in 0 until ms) {
            masks4[3 * plane + y * ms + x] = if (x < 28) 4f else -4f
        }

        // Case A: Decisive small object IoU (e.g. holding a distinct coffee mug -> m1 wins!)
        val pickedMug = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.selectBestPointSamMaskIndex(
            scores = floatArrayOf(0.82f, 0.98f, 0.72f, 0.85f),
            masksFlat = masks4,
            numMasks = 4,
            maskSize = ms,
            tapNormX = 9f / 31f,
            tapNormY = 15f / 31f
        )
        assertEquals("Decisive small-object IoU must lift exact held object", 1, pickedMug)

        // Case B: Close tie between sub-part (m1) and whole person/pet (m2) -> m2 wins!
        val pickedWhole = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.selectBestPointSamMaskIndex(
            scores = floatArrayOf(0.84f, 0.89f, 0.88f, 0.92f),
            masksFlat = masks4,
            numMasks = 4,
            maskSize = ms,
            tapNormX = 9f / 31f,
            tapNormY = 15f / 31f
        )
        assertEquals("Close sub-part vs whole-object score must lift whole held subject, not wall or sub-part", 2, pickedWhole)

        // Case C: Tapping completely outside all masks returns -1
        val masksEmpty = FloatArray(4 * plane) { -6f }
        assertEquals(
            -1,
            com.luminagallery.drive.data.repository.ai.SubjectMaskMath.selectBestPointSamMaskIndex(
                scores = floatArrayOf(0.9f, 0.9f, 0.9f, 0.9f),
                masksFlat = masksEmpty,
                numMasks = 4,
                maskSize = ms,
                tapNormX = 0.5f,
                tapNormY = 0.5f
            )
        )

        // 2. Color-guided boundary refinement snaps a soft blurred mask onto a crisp high-res RGB edge
        val rw = 24; val rh = 16
        val rgb = IntArray(rw * rh)
        val softAlpha = FloatArray(rw * rh)
        for (y in 0 until rh) {
            for (x in 0 until rw) {
                val idx = y * rw + x
                // Crisp RGB edge at x = 12 (bright red left foreground vs dark blue right background)
                rgb[idx] = if (x < 12) (0xFF shl 24) or (230 shl 16) or (30 shl 8) or 30
                else (0xFF shl 24) or (20 shl 16) or (35 shl 8) or 190
                // Blurry low-res mask spanning x = 9..15
                softAlpha[idx] = when {
                    x <= 9 -> 1f
                    x >= 15 -> 0f
                    else -> (15 - x) / 6f
                }
            }
        }
        val refined = com.luminagallery.drive.data.repository.ai.AiCreativeMath.refineAlphaBoundaryWithRgb(
            alpha = softAlpha,
            rgbPixels = rgb,
            width = rw,
            height = rh,
            radius = 3,
            sigmaColor = 26f
        )
        assertTrue(
            "Foreground RGB pixel right inside boundary must sharpen cleanly (> 0.85, got ${refined[8 * rw + 11]})",
            refined[8 * rw + 11] > 0.85f
        )
        assertTrue(
            "Background RGB pixel right outside boundary must drop cleanly (< 0.15, got ${refined[8 * rw + 12]})",
            refined[8 * rw + 12] < 0.15f
        )

        // 3. Edge color decontamination removes dark background tint from semi-transparent rim pixels
        val decRgb = IntArray(9 * 9) { (0xFF shl 24) or (10 shl 16) or (10 shl 8) or 10 }
        val decAlpha = IntArray(9 * 9) { 0 }
        for (y in 2..6) for (x in 2..6) {
            decRgb[y * 9 + x] = (0xFF shl 24) or (240 shl 16) or (200 shl 8) or 180
            decAlpha[y * 9 + x] = 255
        }
        // Rim pixel at (7, 4) contaminated by dark background
        decAlpha[4 * 9 + 7] = 100
        decRgb[4 * 9 + 7] = (0xFF shl 24) or (40 shl 16) or (40 shl 8) or 40
        com.luminagallery.drive.data.repository.ai.AiCreativeMath.decontaminateEdgeRgbInPlace(decRgb, decAlpha, 9, 9)
        val cleanedRed = (decRgb[4 * 9 + 7] ushr 16) and 0xFF
        assertTrue("Decontaminated rim pixel must shift strongly toward foreground red (> 130, got $cleanedRed)", cleanedRed > 130)

        // 4. Circular Euclidean sticker dilation produces rounded corners (not boxy square corners)
        val cMask = IntArray(15 * 15) { 0 }
        cMask[7 * 15 + 7] = 255
        val circ = com.luminagallery.drive.data.repository.ai.AiCreativeMath.dilateAlphaCircular(cMask, 15, 15, radius = 4)
        assertTrue("Cardinal point at exact radius=4 must be filled", circ[7 * 15 + 11] >= 120)
        assertEquals("Diagonal corner at (11,11) dist=5.66 > 4.9 must remain 0 (rounded vinyl corner)", 0, circ[11 * 15 + 11])

        // 5. Samsung Lift Overlay geometry: scale adapts to object size & floating pill stays inside safe bounds
        val smallScale = com.luminagallery.drive.ui.screens.viewer.SubjectLiftOverlayGeometry.computeLiftScale(
            PersonMemoryEngine.FaceBox(0.4f, 0.4f, 0.55f, 0.55f)
        )
        val largeScale = com.luminagallery.drive.ui.screens.viewer.SubjectLiftOverlayGeometry.computeLiftScale(
            PersonMemoryEngine.FaceBox(0.05f, 0.05f, 0.95f, 0.95f)
        )
        assertTrue("Small objects must pop slightly higher than full-frame portraits", smallScale > largeScale + 0.04f)

        val pillAbove = com.luminagallery.drive.ui.screens.viewer.SubjectLiftOverlayGeometry.computeActionBarOffset(
            cutoutRect = androidx.compose.ui.geometry.Rect(300f, 500f, 700f, 1100f),
            pillWidthPx = 420f,
            pillHeightPx = 110f,
            viewportWidthPx = 1080f,
            viewportHeightPx = 2200f,
            topSafePx = 100f,
            bottomSafePx = 2100f,
            gapPx = 30f,
            sideMarginPx = 24f
        )
        assertTrue("Pill must sit cleanly above subject when space allows", pillAbove.y < 500f && pillAbove.y >= 100f)

        val pillBelow = com.luminagallery.drive.ui.screens.viewer.SubjectLiftOverlayGeometry.computeActionBarOffset(
            cutoutRect = androidx.compose.ui.geometry.Rect(10f, 120f, 300f, 600f),
            pillWidthPx = 420f,
            pillHeightPx = 110f,
            viewportWidthPx = 1080f,
            viewportHeightPx = 2200f,
            topSafePx = 100f,
            bottomSafePx = 2100f,
            gapPx = 30f,
            sideMarginPx = 24f
        )
        assertTrue("Pill must flip below subject when top has no room", pillBelow.y >= 620f && pillBelow.x >= 24f)
    }

    @Test
    fun faceOverlay_mainPersonBlueSelectionAndTagConnectors() {
        val mainFace = com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem(
            faceId = "f1",
            personId = "p1",
            displayName = "Alex",
            isNamed = true,
            isPet = false,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.35f, 0.20f, 0.62f, 0.50f)
        )
        val sideFace = com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem(
            faceId = "f2",
            personId = "p2",
            displayName = "Sam",
            isNamed = true,
            isPet = false,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.08f, 0.28f, 0.24f, 0.48f)
        )
        val unnamedBg = com.luminagallery.drive.ui.screens.viewer.OverlayFaceItem(
            faceId = "f3",
            personId = null,
            displayName = "Unnamed",
            isNamed = false,
            isPet = false,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            cropPath = null,
            normalizedBox = PersonMemoryEngine.FaceBox(0.75f, 0.25f, 0.96f, 0.55f)
        )
        val allFaces = listOf(mainFace, sideFace, unnamedBg)

        // 1. Timeline photo with multiple people: highlights strictly the single main named subject in blue
        assertEquals(
            setOf("f1"),
            com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry.resolveMainFaceIds(allFaces)
        )

        // 2. Person album view: highlights strictly the active person in blue even if smaller
        assertEquals(
            setOf("f2"),
            com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry.resolveMainFaceIds(
                faces = allFaces,
                activePersonIds = setOf("p2")
            )
        )

        // 3. Tag connector below face attaches bottom-of-face to top-of-pill
        val faceR = androidx.compose.ui.geometry.Rect(300f, 200f, 500f, 420f)
        val pillBelowR = androidx.compose.ui.geometry.Rect(330f, 444f, 470f, 480f)
        val connBelow = com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry.computeTagConnector(faceR, pillBelowR)
        assertEquals(420f, connBelow.faceAnchor.y, 0.5f)
        assertEquals(444f, connBelow.pillAnchor.y, 0.5f)
        assertTrue(connBelow.faceAnchor.x in 340f..460f)
        assertTrue(connBelow.pillAnchor.x in pillBelowR.left..pillBelowR.right)

        // 4. Tag connector flipped above face (and nudged sideways) attaches top-of-face to bottom-of-pill cleanly
        val pillAboveShiftedR = androidx.compose.ui.geometry.Rect(520f, 140f, 680f, 176f)
        val connAbove = com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry.computeTagConnector(faceR, pillAboveShiftedR)
        assertEquals(200f, connAbove.faceAnchor.y, 0.5f)
        assertEquals(176f, connAbove.pillAnchor.y, 0.5f)
        assertTrue(connAbove.faceAnchor.x in faceR.left..faceR.right)
        assertTrue(connAbove.pillAnchor.x in pillAboveShiftedR.left..pillAboveShiftedR.right)

        // 5. Dark-room hair-leak guard blocks uncertain dark ceiling pixels above forehead from creating spires
        val hw = 32; val hh = 32
        val dimLogits = FloatArray(hw * hh * 6)
        for (y in 0 until hh) {
            for (x in 0 until hw) {
                val base = (y * hw + x) * 6
                val inFace = x in 10..21 && y in 12..24
                val inCeilingShadow = x in 12..19 && y in 0..8
                when {
                    inFace -> {
                        dimLogits[base + 0] = -2f
                        dimLogits[base + 3] = 4f // face_skin
                    }
                    inCeilingShadow -> {
                        // Uncertain dim ceiling: slightly positive hair vs bg (classic SelfieSeg dark-room spire)
                        dimLogits[base + 0] = 0.8f // bg
                        dimLogits[base + 1] = 0.9f // ambiguous hair (~0.52 prob)
                    }
                    else -> {
                        dimLogits[base + 0] = 3f
                        dimLogits[base + 1] = -2f
                    }
                }
            }
        }
        val cleanHead = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.extractHeadAlphaFromSelfieLogits(
            logits = dimLogits,
            width = hw,
            height = hh,
            targetFaceInCrop = PersonMemoryEngine.FaceBox(10f / 32f, 12f / 32f, 22f / 32f, 25f / 32f)
        )
        assertTrue("Center face must stay bright (> 0.85)", cleanHead[18 * hw + 16] > 0.85f)
        assertTrue("Dim ceiling shadow spire above forehead must be suppressed (< 0.15)", cleanHead[2 * hw + 16] < 0.15f)

        // 6. Interior crop-edge feathering dissolves flat horizontal shelves without clipping true photo edges
        val solidCrop = FloatArray(32 * 32) { 1f }
        com.luminagallery.drive.data.repository.ai.SubjectMaskMath.featherInteriorCropEdgesInPlace(
            alpha = solidCrop,
            width = 32,
            height = 32,
            cropBox = PersonMemoryEngine.FaceBox(0.0f, 0.2f, 0.6f, 0.7f)
        )
        assertEquals("Interior bottom edge must fade cleanly to 0", 0f, solidCrop[31 * 32 + 16], 1e-4f)
        assertTrue("True outer left edge (left == 0f) must NOT be clipped", solidCrop[16 * 32 + 0] > 0.95f)

        // 7. High-res upsample + isotropic Sobel edge produces silky anti-aliased rims (zero chunky 1-bit steps)
        val tinyMask = FloatArray(16 * 16) { 0f }
        for (y in 4..11) for (x in 4..11) tinyMask[y * 16 + x] = 1f
        val up = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.upsampleAndSmoothAlpha(
            srcAlpha = tinyMask,
            srcW = 16,
            srcH = 16,
            dstW = 64,
            dstH = 64,
            smoothRadius = 2
        )
        val smoothEdge = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.computeSoftEdgeGradient(up, 64, 64)
        assertEquals("Interior center of upsampled mask must have 0 edge", 0f, smoothEdge[32 * 64 + 32], 1e-4f)
        assertTrue("Upsampled smooth contour must produce clean non-zero rim peak", smoothEdge.maxOrNull()!! > 0.55f)
    }

    @Test
    fun liftSubject_multiAiGuidedMattingDepthGuardAndSmoothVinylStickerOutline() {
        val w = 64
        val h = 64

        // 1. Two-scale O(W*H) Color-Guided Filter snaps a misaligned coarse neural mask accurately onto the true RGB edge!
        val rgb = IntArray(w * h)
        val coarseAlpha = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val trueFg = x in 18..45 && y in 16..47
                rgb[y * w + x] = if (trueFg) {
                    (0xFF shl 24) or (235 shl 16) or (110 shl 8) or 80
                } else {
                    (0xFF shl 24) or (24 shl 16) or (34 shl 8) or 48
                }
                // Coarse mask intentionally shifted 3px too wide on the right edge (x <= 48)
                coarseAlpha[y * w + x] = if (x in 18..48 && y in 16..47) 1f else 0f
            }
        }
        val guided = com.luminagallery.drive.data.repository.ai.AiCreativeMath.refineCutoutAlphaGuided(
            alpha = coarseAlpha,
            rgbPixels = rgb,
            width = w,
            height = h,
            upscaleFactor = 3f
        )
        assertTrue("True foreground interior must remain opaque (> 0.90, got ${guided[32 * w + 44]})", guided[32 * w + 44] > 0.90f)
        assertTrue("Over-spilled background outside true RGB edge must snap back (< 0.25, got ${guided[32 * w + 47]})", guided[32 * w + 47] < 0.25f)

        // 2. Depth Anything V2 boundary guard suppresses far-background leak pixels while preserving close foreground
        val dAlpha = FloatArray(w * h)
        val depth = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val inCore = x in 16..44 && y in 16..48
                val inLeak = x in 45..49 && y in 20..44
                dAlpha[idx] = when {
                    inCore -> 1f
                    inLeak -> 0.55f // uncertain dark-on-dark leak
                    else -> 0f
                }
                depth[idx] = if (inCore) 0.85f else 0.15f // distant wall behind foreground
            }
        }
        val guarded = com.luminagallery.drive.data.repository.ai.AiCreativeMath.applyDepthBoundaryGuardInPlace(dAlpha, depth, w, h)
        assertTrue("Depth boundary guard should engage on clear 3D foreground-background separation", guarded)
        assertTrue("Far-background leak pixel must be strongly suppressed (< 0.15, got ${dAlpha[32 * w + 47]})", dAlpha[32 * w + 47] < 0.15f)
        assertEquals("Solid foreground core must stay untouched", 1f, dAlpha[32 * w + 30], 1e-4f)

        // 3. Multi-AI ensemble fusion blends high-IoU detail cleanly and strictly rejects mismatched secondary masks
        val primary = FloatArray(32 * 32) { i ->
            val x = i % 32; val y = i / 32
            if (x in 8..23 && y in 8..23) 1f else 0f
        }
        val agreeingSecondary = FloatArray(32 * 32) { i ->
            val x = i % 32; val y = i / 32
            when {
                x in 8..23 && y in 8..23 -> 1f
                x == 24 && y in 10..21 -> 0.8f // wispy hair fringe right outside primary edge
                else -> 0f
            }
        }
        val mismatchedSecondary = FloatArray(32 * 32) { i ->
            val x = i % 32; val y = i / 32
            if (x in 0..5 && y in 0..5) 1f else 0f
        }
        val rejected = com.luminagallery.drive.data.repository.ai.AiCreativeMath.fuseSecondaryAiMaskInBoundary(
            primaryAlpha = primary.copyOf(),
            secondaryAlpha = mismatchedSecondary,
            width = 32,
            height = 32,
            minIoU = 0.55f
        )
        assertFalse("Low-IoU mismatched secondary mask must never corrupt primary cutout", rejected)

        val fusedPrimary = primary.copyOf()
        val accepted = com.luminagallery.drive.data.repository.ai.AiCreativeMath.fuseSecondaryAiMaskInBoundary(
            primaryAlpha = fusedPrimary,
            secondaryAlpha = agreeingSecondary,
            width = 32,
            height = 32,
            blendWeight = 0.5f,
            minIoU = 0.55f
        )
        assertTrue("Agreeing secondary mask should fuse cleanly in boundary corridor", accepted)
        assertTrue("Wispy hair fringe pixel should be enriched (> 0.25, got ${fusedPrimary[16 * 32 + 24]})", fusedPrimary[16 * 32 + 24] > 0.25f)

        // 4. Tiny enclosed pinhole inside subject gets filled while exterior background stays transparent
        val holed = FloatArray(32 * 32) { i ->
            val x = i % 32; val y = i / 32
            if (x in 6..25 && y in 6..25) 1f else 0f
        }
        holed[16 * 32 + 16] = 0f
        holed[16 * 32 + 17] = 0f
        com.luminagallery.drive.data.repository.ai.AiCreativeMath.fillSmallInteriorHolesInPlace(holed, 32, 32, maxHoleFraction = 0.01f)
        assertEquals("Enclosed pinhole inside subject must be filled", 1f, holed[16 * 32 + 16], 1e-4f)
        assertEquals("Exterior background corner must stay 0", 0f, holed[0], 1e-4f)

        // 5. Vector-smooth die-cut vinyl sticker outline smooths jagged 1px teeth & produces anti-aliased rounded border
        val sw = 48
        val sh = 48
        val jaggedSubject = IntArray(sw * sh) { 0 }
        for (y in 14..33) {
            for (x in 14..33) jaggedSubject[y * sw + x] = 255
        }
        // Add a thin 1px noisy spike sticking 3px out from the right edge
        jaggedSubject[24 * sw + 34] = 180
        jaggedSubject[24 * sw + 35] = 165
        jaggedSubject[24 * sw + 36] = 150
        val smoothBorder = com.luminagallery.drive.data.repository.ai.AiCreativeMath.buildSmoothStickerBorderMask(
            alphaInt = jaggedSubject,
            width = sw,
            height = sh,
            outlineRadius = 6
        )
        assertEquals("Solid subject center must remain opaque", 255, smoothBorder[24 * sw + 24])
        assertEquals("Vinyl border outside solid edge at dist=4 must be filled", 255, smoothBorder[24 * sw + 37])
        // Outer rounded corner far diagonally outside radius must remain smoothly transparent
        assertEquals("Far diagonal corner must stay cleanly rounded (0)", 0, smoothBorder[7 * sw + 7])
        // Verify smooth anti-aliased transition pixels exist along the outer sticker perimeter (not hard 0/255 aliasing!)
        val aaPixels = smoothBorder.count { it in 10..245 }
        assertTrue("Die-cut sticker outline must have smooth anti-aliased perimeter pixels (found $aaPixels)", aaPixels >= 20)

        // 6. Hollow-eye regression lock + Fast Guided Filter subsampled high-res path (> 384px):
        // A dark black eye/pupil inside a face against a dark black background (even with a neural dip to 0.30
        // right on the eye!) MUST stay 100% solid opaque (NEVER hollowed out!) while outer background stays 0!
        val fw = 420
        val fh = 420
        val faceRgb = IntArray(fw * fh) { (0xFF shl 24) or (12 shl 16) or (12 shl 8) or 14 } // dark background
        val faceMask = FloatArray(fw * fh) { 0f }
        for (y in 80..340) {
            for (x in 100..320) {
                val idx = y * fw + x
                val inDarkEye = x in 160..195 && y in 165..195 // large dark eye matching background RGB!
                faceRgb[idx] = if (inDarkEye) {
                    (0xFF shl 24) or (12 shl 16) or (12 shl 8) or 14 // exact same black as background!
                } else {
                    (0xFF shl 24) or (225 shl 16) or (185 shl 8) or 160 // skin tone
                }
                // Simulate neural matte dipping to 0.30 inside the dark eye AND spilling 4px outside right edge
                faceMask[idx] = if (inDarkEye) 0.30f else 1f
            }
        }
        // Intentional 4px coarse over-spill outside right face edge
        for (y in 80..340) {
            for (x in 321..324) faceMask[y * fw + x] = 1f
        }
        val eyeSafeMatte = com.luminagallery.drive.data.repository.ai.AiCreativeMath.refineCutoutAlphaGuided(
            alpha = faceMask,
            rgbPixels = faceRgb,
            width = fw,
            height = fh,
            upscaleFactor = 3f
        )
        assertTrue(
            "Dark eye inside face MUST stay 100% solid opaque (never hollow! got ${eyeSafeMatte[180 * fw + 178]})",
            eyeSafeMatte[180 * fw + 178] >= 0.99f
        )
        assertTrue(
            "Over-spilled background outside face edge must still snap cleanly to transparent (< 0.20, got ${eyeSafeMatte[200 * fw + 324]})",
            eyeSafeMatte[200 * fw + 324] < 0.20f
        )
        assertEquals("Exterior dark background must stay 0", 0f, eyeSafeMatte[20 * fw + 20], 1e-4f)
    }

    @Test
    fun cowAndLivestockHardVeto_rejectsHoofedAndPastureHerdCowsWhileKeepingDogs() {
        // 1. Even modest ImageNet HOOFED mass (ox/cow idx 345) must veto YOLO dog misclassification & repeated rescue!
        val cowProbs = FloatArray(1000)
        cowProbs[207] = 0.55f // golden retriever / dog breed confusion
        cowProbs[345] = 0.08f // ImageNet ox / cow (Group.HOOFED)
        val cowAnalysis = AnimalTaxonomy.analyze(cowProbs)
        assertNull(
            "Cow with HOOFED mass must NEVER pass detectDomesticPet even with high YOLO dog score",
            PetRecognitionEngine.detectDomesticPet(
                probs = cowProbs,
                analysis = cowAnalysis,
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
                semanticScore = 0.88f,
                repeatedInstance = true
            )
        )

        // 2. Direct COCO_CLASS_COW / HORSE / SHEEP must be rejected immediately
        val cleanDogProbs = FloatArray(1000).apply { this[207] = 0.85f }
        val cleanDogAnalysis = AnimalTaxonomy.analyze(cleanDogProbs)
        assertNull(
            "COCO_CLASS_COW must always be vetoed",
            PetRecognitionEngine.detectDomesticPet(
                probs = cleanDogProbs,
                analysis = cleanDogAnalysis,
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_COW,
                semanticScore = 0.80f
            )
        )
        assertNull(
            "ML Kit 'Cow' / 'Pasture' label must veto domestic pet",
            PetRecognitionEngine.detectDomesticPet(
                probs = cleanDogProbs,
                analysis = cleanDogAnalysis,
                mlKitLabels = listOf("Cow" to 0.62f, "Pasture" to 0.74f),
                isLocalizedCrop = true
            )
        )
        // Genuine domestic dog with zero livestock cues still passes cleanly
        val validDog = PetRecognitionEngine.detectDomesticPet(
            probs = cleanDogProbs,
            analysis = cleanDogAnalysis,
            mlKitLabels = listOf("Dog" to 0.85f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_DOG,
            semanticScore = 0.82f
        )
        assertEquals(PetRecognitionEngine.PetSpecies.DOG, validDog?.species)

        // 3. World-knowledge herd/pasture co-occurrence guard: tiny distant cow in a pasture with neighboring
        //    YOLO-detected cows (hasLivestockOrZooInScene = true) is vetoed even if crop-level dog slightly leads;
        //    meanwhile a clear close-up household dog in a normal scene is NOT vetoed!
        assertTrue(
            "Small distant cow in a herd of YOLO cows must be vetoed by SigLIP 2 herd guard",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.115f,
                claimedSpeciesScore = 0.115f,
                bestNonPetScore = 0.095f,
                isSigLip2 = true,
                hasLivestockOrZooInScene = true,
                petAreaFraction = 0.032f
            )
        )
        assertFalse(
            "Clear domestic dog with no livestock in scene must NOT be vetoed",
            SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
                bestPetScore = 0.155f,
                claimedSpeciesScore = 0.155f,
                bestNonPetScore = 0.075f,
                isSigLip2 = true,
                hasLivestockOrZooInScene = false,
                petAreaFraction = 0.24f
            )
        )
    }

    @Test
    fun fuseHeadSelfieAndSam_killsDarkRoomGhostSpireAndRecoversTiltedHatWithoutTorsoLeak() {
        val w = 64
        val h = 64
        val total = w * h
        val faceBox = PersonMemoryEngine.FaceBox(0.32f, 0.38f, 0.68f, 0.72f)
        val selfieHead = FloatArray(total)
        val faceProb = FloatArray(total)
        val torsoProb = FloatArray(total)
        val samAlpha = FloatArray(total)

        for (y in 0 until h) {
            val ny = (y + 0.5f) / h
            for (x in 0 until w) {
                val nx = (x + 0.5f) / w
                val idx = y * w + x
                val inFace = nx in 0.34f..0.66f && ny in 0.40f..0.70f
                val inGhostCeilingSpire = nx in 0.38f..0.62f && ny in 0.06f..0.34f
                val inTiltedHat = nx in 0.18f..0.36f && ny in 0.24f..0.42f
                val inLowerTorso = nx in 0.25f..0.75f && ny in 0.82f..0.96f

                if (inFace) {
                    selfieHead[idx] = 0.98f
                    faceProb[idx] = 0.96f
                    samAlpha[idx] = 0.96f
                } else if (inGhostCeilingSpire) {
                    // Dark-room bug: SelfieSeg hallucinates dark ceiling as hair, EdgeSAM knows it's background!
                    selfieHead[idx] = 0.85f
                    samAlpha[idx] = 0.02f
                } else if (inTiltedHat) {
                    // Tilted head / hat clipped by SelfieSeg but confidently segmented by EdgeSAM!
                    selfieHead[idx] = 0.05f
                    samAlpha[idx] = 0.94f
                } else if (inLowerTorso) {
                    // Sweater below chin: EdgeSAM leaks downward, SelfieSeg knows it's clothes/torso!
                    torsoProb[idx] = 0.92f
                    samAlpha[idx] = 0.90f
                }
            }
        }

        val fused = com.luminagallery.drive.data.repository.ai.SubjectMaskMath.fuseHeadSelfieAndSam(
            selfieHead = selfieHead,
            faceProb = faceProb,
            torsoProb = torsoProb,
            samAlpha = samAlpha,
            width = w,
            height = h,
            targetFaceInCrop = faceBox
        )

        val faceIdx = (0.55f * h).toInt() * w + (0.50f * w).toInt()
        val ghostSpireIdx = (0.15f * h).toInt() * w + (0.50f * w).toInt()
        val tiltedHatIdx = (0.34f * h).toInt() * w + (0.28f * w).toInt()
        val torsoIdx = (0.90f * h).toInt() * w + (0.50f * w).toInt()

        assertTrue("Face core must remain rock-solid opaque (got ${fused[faceIdx]})", fused[faceIdx] >= 0.95f)
        assertTrue("Dark-room ceiling ghost spire must be crushed (< 0.10, got ${fused[ghostSpireIdx]})", fused[ghostSpireIdx] < 0.10f)
        assertTrue("Tilted head/hat connected to face must be recovered (>= 0.65, got ${fused[tiltedHatIdx]})", fused[tiltedHatIdx] >= 0.65f)
        assertTrue("Lower torso/sweater below chin must stay excluded (< 0.15, got ${fused[torsoIdx]})", fused[torsoIdx] < 0.15f)
    }

    @Test
    fun subjectLiftOverlayGeometry_computeAlignedImageRect_preventsPortraitSquash() {
        // Stale landscape metadata rect (1.50 aspect) while Drive portrait photo (0.667 aspect) is loading
        val staleLandscapeRect = androidx.compose.ui.geometry.Rect(0f, 840f, 1080f, 1560f)
        val aligned = com.luminagallery.drive.ui.screens.viewer.SubjectLiftOverlayGeometry.computeAlignedImageRect(
            imageRect = staleLandscapeRect,
            sourceAspectRatio = 2f / 3f,
            viewportWidthPx = 1080f,
            viewportHeightPx = 2400f
        )
        assertEquals(0f, aligned.left, 0.5f)
        assertEquals(1080f, aligned.right, 0.5f)
        assertEquals(390f, aligned.top, 0.5f)
        assertEquals(2010f, aligned.bottom, 0.5f)
        assertEquals(1620f, aligned.height, 0.5f)
    }

    @Test
    fun overnightChargingWifiScan_continuesAcrossOsInterruptionsAndThermalCooldowns() {
        // 1. OS/JobScheduler interruption (screen off timeout!) MUST retry, NEVER falsely succeed like user pause!
        assertEquals(
            androidx.work.ListenableWorker.Result.retry(),
            SmartLibraryScanWorker.resultForFullScan(
                outcome = SmartRecognitionManager.ScanRunOutcome.SYSTEM_INTERRUPTED,
                attempt = 10,
                isPausedByUser = false
            )
        )
        val osStopPlan = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.SYSTEM_INTERRUPTED,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = true,
            requireWifi = true
        )
        assertEquals(
            SmartLibraryScanWorker.OvernightContinuationAction.CONTINUE_FRESH_SLICE,
            osStopPlan.action
        )
        assertTrue("OS slice continuation should resume quickly (<= 15s)", osStopPlan.delaySeconds in 1L..15L)

        // 2. Thermal cooldown / OOM partial batch while charging overnight MUST schedule fresh cooldown slice
        //    instead of giving up permanently after 4 attempts!
        val thermalPlan = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = true,
            requireWifi = true
        )
        assertEquals(
            SmartLibraryScanWorker.OvernightContinuationAction.CONTINUE_FRESH_SLICE,
            thermalPlan.action
        )
        assertTrue("Thermal cooldown should wait >= 60s before resuming fresh", thermalPlan.delaySeconds >= 60L)

        // 3. Explicit user Pause OR Completed All MUST clear and stop immediately (never re-queue!)
        val userPausePlan = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.SYSTEM_INTERRUPTED,
            isPausedByUser = true,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = true,
            requireWifi = true
        )
        assertEquals(SmartLibraryScanWorker.OvernightContinuationAction.CLEAR_AND_STOP, userPausePlan.action)

        val donePlan = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.COMPLETED_ALL,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = true,
            requireWifi = true
        )
        assertEquals(SmartLibraryScanWorker.OvernightContinuationAction.CLEAR_AND_STOP, donePlan.action)

        // 4. Wi-Fi drop while charging waits cleanly for Wi-Fi watchdog without failing
        val wifiWaitPlan = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = false,
            requireWifi = true
        )
        assertEquals(
            SmartLibraryScanWorker.OvernightContinuationAction.WAIT_FOR_CHARGING_OR_WIFI,
            wifiWaitPlan.action
        )
    }

    @Test
    fun subjectVerificationJury_faceAndPetVerdictsAndSamePhotoDedupAndCleanupSafety() {
        val jury = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
        val faceN = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.entries.size
        val petN = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.entries.size

        fun faceScores(vararg overrides: Pair<com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept, Float>): FloatArray {
            val arr = FloatArray(faceN) { 0.050f }
            for ((c, v) in overrides) arr[c.ordinal] = v
            return arr
        }

        fun petScores(vararg overrides: Pair<com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept, Float>): FloatArray {
            val arr = FloatArray(petN) { 0.045f }
            for ((c, v) in overrides) arr[c.ordinal] = v
            return arr
        }

        // 1. Real living human portrait passes cleanly
        val realHuman = jury.judgeFace(
            tightScores = faceScores(com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.115f),
            wideScores = faceScores(com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.110f),
            temperature = 110f
        )
        assertFalse("Real human must be accepted: $realHuman", realHuman.reject)
        assertTrue("Real human prob should be high: ${realHuman.realHumanProb}", realHuman.realHumanProb > 0.85f)

        // 2. Painted book cover (Witcher) rejected decisively
        val witcherCover = jury.judgeFace(
            tightScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.082f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.ILLUSTRATION to 0.112f
            ),
            wideScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.075f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.ILLUSTRATION to 0.118f
            ),
            temperature = 110f
        )
        assertTrue("Painted book cover must be rejected: $witcherCover", witcherCover.reject)

        // 3. Photorealistic storefront window poster (Swarovski): tight looks real, wide reveals poster!
        val swarovskiPoster = jury.judgeFace(
            tightScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.110f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.POSTER_PRINT to 0.085f
            ),
            wideScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.084f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.POSTER_PRINT to 0.112f
            ),
            isDepthFlatPlane = false,
            temperature = 110f
        )
        assertTrue("Storefront poster revealed by wide context must be rejected: $swarovskiPoster", swarovskiPoster.reject)

        // 4. Flat-plane depth tie-breaker rejects unsure photorealistic poster while keeping real 3D face
        val unsurePosterFlat = jury.judgeFace(
            tightScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.098f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.POSTER_PRINT to 0.097f
            ),
            wideScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.095f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.POSTER_PRINT to 0.096f
            ),
            isDepthFlatPlane = true,
            hasStrongLivingCorroboration = false,
            temperature = 110f
        )
        assertTrue("Flat depth plane tie-breaker must reject unsure poster: $unsurePosterFlat", unsurePosterFlat.reject)

        // 5. Theme-park pig figure (Efteling) rejected via tight/average inherent non-human concept
        val eftelingPig = jury.judgeFace(
            tightScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.072f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.THEME_PARK_FIGURE to 0.105f
            ),
            wideScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.080f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.THEME_PARK_FIGURE to 0.096f
            ),
            temperature = 110f
        )
        assertTrue("Theme-park figure must be rejected: $eftelingPig", eftelingPig.reject)

        // 5b. Real corroborated 3D human on pure white studio background (tight is overwhelmingly real human!)
        //     must NOT be rejected by a wide-crop cutout guess when depth is 3D (not flat)
        val studioWhitePortrait = jury.judgeFace(
            tightScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.120f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.CARDBOARD_CUTOUT to 0.065f
            ),
            wideScores = faceScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.088f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.CARDBOARD_CUTOUT to 0.108f
            ),
            isDepthFlatPlane = false,
            hasStrongLivingCorroboration = true,
            temperature = 110f
        )
        assertFalse("Real corroborated 3D studio portrait on white must be kept: $studioWhitePortrait", studioWhitePortrait.reject)

        // 6. Zoo langur monkey rejected as pet even if tight crop has some dog similarity
        val langurMonkey = jury.judgePet(
            tightScores = petScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG to 0.090f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.MONKEY to 0.094f
            ),
            wideScores = petScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG to 0.070f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.MONKEY to 0.112f
            ),
            claimed = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG,
            hasLivestockOrZooInScene = true,
            temperature = 110f
        )
        assertTrue("Zoo langur monkey must NEVER become a pet dog: $langurMonkey", langurMonkey.reject)

        // 7. Holstein cow rejected as pet, real domestic dog accepted
        val holsteinCow = jury.judgePet(
            tightScores = petScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG to 0.074f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.108f
            ),
            wideScores = petScores(
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG to 0.058f,
                com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.120f
            ),
            claimed = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG,
            hasLivestockOrZooInScene = true,
            temperature = 110f
        )
        assertTrue("Farm cow must NEVER become a pet dog: $holsteinCow", holsteinCow.reject)

        val realDog = jury.judgePet(
            tightScores = petScores(com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG to 0.115f),
            wideScores = petScores(com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG to 0.105f),
            claimed = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.DOG,
            temperature = 110f
        )
        assertFalse("Real domestic dog must be accepted: $realDog", realDog.reject)

        // 8. Same-photo identity dedup: shifted overlapping box of same boy collapses to named/higher-priority face,
        //    while a second distinct adjacent person is preserved!
        val arjoEmb = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 2 == 0) 1f else 0.25f })
        val arjoShiftEmb = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 2 == 0) 0.95f else 0.30f })
        val siblingEmb = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 3 == 0) -1f else 0.4f })
        data class DummyFace(val id: String, val box: PersonMemoryEngine.FaceBox, val emb: FloatArray, val prio: Float)
        val facesInPhoto = listOf(
            DummyFace("arjo_named", PersonMemoryEngine.FaceBox(0.76f, 0.01f, 0.97f, 0.28f), arjoEmb, prio = 10.8f),
            DummyFace("unnamed_dup", PersonMemoryEngine.FaceBox(0.79f, 0.03f, 0.94f, 0.24f), arjoShiftEmb, prio = 0.7f),
            DummyFace("other_boy", PersonMemoryEngine.FaceBox(0.30f, 0.05f, 0.62f, 0.48f), siblingEmb, prio = 0.9f)
        )
        val collapsed = jury.collapseSamePhotoDuplicates(
            items = facesInPhoto,
            boxOf = { it.box },
            embeddingOf = { it.emb },
            priorityOf = { it.prio }
        )
        assertEquals(listOf("arjo_named", "other_boy"), collapsed.map { it.id })

        // 9. Cleanup safety rule strictly protects named, favorited, hidden, user-merged & custom-cover clusters
        assertTrue(jury.isPersonEligibleForAutoCleanup(name = "", isFavorite = false, isHidden = false))
        assertFalse(jury.isPersonEligibleForAutoCleanup(name = "Arjo", isFavorite = false, isHidden = false))
        assertFalse(jury.isPersonEligibleForAutoCleanup(name = "", isFavorite = true, isHidden = false))
        assertFalse(jury.isPersonEligibleForAutoCleanup(name = "", isFavorite = false, isHidden = true))
        assertFalse(jury.isPersonEligibleForAutoCleanup(name = "", isFavorite = false, isHidden = false, memoryName = "Arjo"))
        assertFalse(jury.isPersonEligibleForAutoCleanup(name = "", isFavorite = false, isHidden = false, memoryIsUserMerged = true))
        assertFalse(jury.isPersonEligibleForAutoCleanup(name = "", isFavorite = false, isHidden = false, memoryCoverItemId = "p1"))
    }

    @Test
    fun combinePeoplePopupQueue_neverDuplicatesAndAppendsNewPairsAtEnd() {
        data class PairItem(val a: String, val b: String, val memKey: String? = null) {
            val key: String get() = FaceClusteringEngine.canonicalPairKey(a, b)
        }
        val p1 = PairItem("arjo", "u1", memKey = "m_arjo::m_1")
        val p2 = PairItem("bob", "u2", memKey = "m_bob::m_2")
        val p3 = PairItem("claire", "u3", memKey = "m_claire::m_3")
        val pNewHigh = PairItem("dave", "u4", memKey = "m_dave::m_4")

        // 1. Initial queue: [p1, p2]
        val s1 = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.advanceMergeQueue(
            previous = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.MergeQueueState(),
            fresh = listOf(p1, p2),
            handledKeys = emptySet(),
            keyOf = { it.key },
            secondaryKeyOf = { it.memKey }
        )
        assertEquals(listOf(p1.key, p2.key), s1.items.map { it.key })
        assertEquals(p1.key, s1.pinnedKey)

        // 2. Background scan discovers brand-new higher-ranked pNewHigh and p3 ahead of p1 in fresh:
        //    p1 MUST stay pinned at index 0, p2 stays at index 1, and new pairs append strictly at the END!
        val s2 = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.advanceMergeQueue(
            previous = s1,
            fresh = listOf(pNewHigh, p3, p2, p1),
            handledKeys = emptySet(),
            keyOf = { it.key },
            secondaryKeyOf = { it.memKey }
        )
        assertEquals(listOf(p1.key, p2.key, pNewHigh.key, p3.key), s2.items.map { it.key })
        assertEquals(p1.key, s2.pinnedKey)

        // 3. Even if p1 transiently drops out of fresh (e.g. score jitter) while both people still exist,
        //    refreshRetainedHead keeps p1 rock-solid under the user's finger until they tap!
        val s2Retained = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.advanceMergeQueue(
            previous = s2,
            fresh = listOf(pNewHigh, p3, p2),
            handledKeys = emptySet(),
            keyOf = { it.key },
            secondaryKeyOf = { it.memKey },
            refreshRetainedHead = { it }
        )
        assertEquals(p1.key, s2Retained.items.first().key)

        // 4. User taps Combine/Dismiss on p1 -> p1 removed cleanly, p2 glides into slot 0, pNewHigh stays behind p2,
        //    and a duplicate carrying p1's memoryPairKey can NEVER resurface!
        val handledAfterP1 = setOf(p1.key, p1.memKey!!)
        val p1GhostDuplicate = PairItem("arjo_v2", "u1_v2", memKey = "m_arjo::m_1")
        val s3 = com.luminagallery.drive.ui.screens.people.PeopleReviewQueueStabilizer.advanceMergeQueue(
            previous = s2,
            fresh = listOf(p1GhostDuplicate, pNewHigh, p3, p2),
            handledKeys = handledAfterP1,
            keyOf = { it.key },
            secondaryKeyOf = { it.memKey }
        )
        assertEquals(listOf(p2.key, pNewHigh.key, p3.key), s3.items.map { it.key })
        assertEquals(p2.key, s3.pinnedKey)

        // 5. findInteractiveMergeSuggestions honors preferredPairKeys so a higher-scoring competing match
        //    for "arjo" NEVER evicts the currently displayed (arjo, u1) card!
        val embBase = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 2 == 0) 1f else 0.1f })
        val embU1 = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 2 == 0) 0.90f else 0.43f })
        val embU2 = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> if (i % 2 == 0) 0.96f else 0.28f })
        val clusters = listOf(
            FaceClusteringEngine.ClusterCandidate("arjo", embBase, sampleCount = 5, isNamed = true, photoIds = setOf("a1")),
            FaceClusteringEngine.ClusterCandidate("u1", embU1, sampleCount = 2, isNamed = false, photoIds = setOf("b1")),
            FaceClusteringEngine.ClusterCandidate("u2", embU2, sampleCount = 2, isNamed = false, photoIds = setOf("c1"))
        )
        val pinnedKey = FaceClusteringEngine.canonicalPairKey("arjo", "u1")
        val found = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = clusters,
            maxSuggestions = 10,
            preferredPairKeys = listOf(pinnedKey)
        )
        assertEquals(1, found.size)
        assertEquals(pinnedKey, FaceClusteringEngine.canonicalPairKey(found[0].targetPersonId, found[0].sourcePersonId))
    }

    @Test
    fun classifyFaceSalience_preservesAllRowsInPosedClassGroupPhoto_andFiltersDistantTourists() {
        // 15-kid multi-row school class group photo (38-IMG_4029.JPG pattern):
        // Front row huge (0.14-0.16), middle row medium (0.085-0.105), back row smaller (0.048-0.060)
        // with occluded bodies (matchedPersonHeight=0) and bright window backlight dropping saliency/depth.
        val classFaces = listOf(
            // Front row (4 large kids)
            FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.06f, 0.50f, 0.18f, 0.65f), sharpnessScore = 22f, edgeAcuityScore = 36f, matchedPersonHeight = 0.42f, absEulerY = 8f, aiSubjectSaliency = 0.88f, aiDepthScore = 0.85f),
            FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.22f, 0.44f, 0.35f, 0.58f), sharpnessScore = 24f, edgeAcuityScore = 38f, matchedPersonHeight = 0.45f, absEulerY = 5f, aiSubjectSaliency = 0.92f, aiDepthScore = 0.88f),
            FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.39f, 0.46f, 0.54f, 0.61f), sharpnessScore = 26f, edgeAcuityScore = 40f, matchedPersonHeight = 0.52f, absEulerY = 4f, aiSubjectSaliency = 0.95f, aiDepthScore = 0.92f),
            FaceClusteringEngine.FaceSalienceInput(3, PersonMemoryEngine.FaceBox(0.71f, 0.41f, 0.87f, 0.57f), sharpnessScore = 25f, edgeAcuityScore = 39f, matchedPersonHeight = 0.55f, absEulerY = 12f, aiSubjectSaliency = 0.94f, aiDepthScore = 0.94f),
            // Middle row (5 medium kids)
            FaceClusteringEngine.FaceSalienceInput(4, PersonMemoryEngine.FaceBox(0.13f, 0.33f, 0.23f, 0.44f), sharpnessScore = 18f, edgeAcuityScore = 31f, matchedPersonHeight = 0.25f, absEulerY = 6f, aiSubjectSaliency = 0.70f, aiDepthScore = 0.68f),
            FaceClusteringEngine.FaceSalienceInput(5, PersonMemoryEngine.FaceBox(0.30f, 0.30f, 0.39f, 0.40f), sharpnessScore = 17f, edgeAcuityScore = 29f, matchedPersonHeight = 0.22f, absEulerY = 7f, aiSubjectSaliency = 0.66f, aiDepthScore = 0.64f),
            FaceClusteringEngine.FaceSalienceInput(6, PersonMemoryEngine.FaceBox(0.49f, 0.31f, 0.58f, 0.41f), sharpnessScore = 17f, edgeAcuityScore = 30f, matchedPersonHeight = 0.20f, absEulerY = 5f, aiSubjectSaliency = 0.64f, aiDepthScore = 0.62f),
            FaceClusteringEngine.FaceSalienceInput(7, PersonMemoryEngine.FaceBox(0.67f, 0.27f, 0.77f, 0.37f), sharpnessScore = 18f, edgeAcuityScore = 31f, matchedPersonHeight = 0.22f, absEulerY = 9f, aiSubjectSaliency = 0.68f, aiDepthScore = 0.65f),
            FaceClusteringEngine.FaceSalienceInput(8, PersonMemoryEngine.FaceBox(0.81f, 0.28f, 0.91f, 0.38f), sharpnessScore = 16f, edgeAcuityScore = 28f, matchedPersonHeight = 0.20f, absEulerY = 10f, aiSubjectSaliency = 0.55f, aiDepthScore = 0.60f),
            // Back row against bright windows (6 smaller kids with occluded bodies & low saliency/depth)
            FaceClusteringEngine.FaceSalienceInput(9, PersonMemoryEngine.FaceBox(0.11f, 0.28f, 0.17f, 0.35f), sharpnessScore = 11f, edgeAcuityScore = 24f, matchedPersonHeight = 0f, absEulerY = 10f, aiSubjectSaliency = 0.14f, aiDepthScore = 0.38f),
            FaceClusteringEngine.FaceSalienceInput(10, PersonMemoryEngine.FaceBox(0.21f, 0.28f, 0.27f, 0.35f), sharpnessScore = 10.5f, edgeAcuityScore = 23f, matchedPersonHeight = 0f, absEulerY = 8f, aiSubjectSaliency = 0.12f, aiDepthScore = 0.36f),
            FaceClusteringEngine.FaceSalienceInput(11, PersonMemoryEngine.FaceBox(0.39f, 0.27f, 0.45f, 0.34f), sharpnessScore = 10.2f, edgeAcuityScore = 22f, matchedPersonHeight = 0f, absEulerY = 12f, aiSubjectSaliency = 0.10f, aiDepthScore = 0.34f),
            FaceClusteringEngine.FaceSalienceInput(12, PersonMemoryEngine.FaceBox(0.48f, 0.26f, 0.535f, 0.33f), sharpnessScore = 10.8f, edgeAcuityScore = 23f, matchedPersonHeight = 0f, absEulerY = 6f, aiSubjectSaliency = 0.11f, aiDepthScore = 0.35f),
            FaceClusteringEngine.FaceSalienceInput(13, PersonMemoryEngine.FaceBox(0.54f, 0.27f, 0.595f, 0.34f), sharpnessScore = 10.0f, edgeAcuityScore = 22f, matchedPersonHeight = 0f, absEulerY = 9f, aiSubjectSaliency = 0.13f, aiDepthScore = 0.36f),
            FaceClusteringEngine.FaceSalienceInput(14, PersonMemoryEngine.FaceBox(0.60f, 0.27f, 0.66f, 0.34f), sharpnessScore = 11.2f, edgeAcuityScore = 24f, matchedPersonHeight = 0f, absEulerY = 11f, aiSubjectSaliency = 0.15f, aiDepthScore = 0.38f)
        )
        val classTiers = FaceClusteringEngine.classifyFaceSalience(classFaces)
        for (idx in 0 until 15) {
            assertEquals(
                "Class group member #$idx must stay PRIMARY_SUBJECT even in back row against bright window",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
                classTiers[idx]
            )
        }

        // Contrast: 2 foreground tourists inside a busy cathedral (Sagrada Familia) + 5 distant passersby
        val touristPhoto = listOf(
            FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.36f, 0.48f, 0.46f, 0.59f), sharpnessScore = 20f, edgeAcuityScore = 34f, matchedPersonHeight = 0.44f, absEulerY = 6f, aiSubjectSaliency = 0.86f, aiDepthScore = 0.80f, scenePersonCount = 8),
            FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.51f, 0.46f, 0.61f, 0.57f), sharpnessScore = 21f, edgeAcuityScore = 35f, matchedPersonHeight = 0.46f, absEulerY = 8f, aiSubjectSaliency = 0.88f, aiDepthScore = 0.82f, scenePersonCount = 8),
            FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.11f, 0.51f, 0.15f, 0.56f), sharpnessScore = 9f, edgeAcuityScore = 19f, matchedPersonHeight = 0.18f, absEulerY = 34f, aiSubjectSaliency = 0.08f, aiDepthScore = 0.28f, scenePersonCount = 8),
            FaceClusteringEngine.FaceSalienceInput(3, PersonMemoryEngine.FaceBox(0.18f, 0.50f, 0.215f, 0.55f), sharpnessScore = 8.5f, edgeAcuityScore = 18f, matchedPersonHeight = 0.16f, absEulerY = 26f, aiSubjectSaliency = 0.06f, aiDepthScore = 0.25f, scenePersonCount = 8),
            FaceClusteringEngine.FaceSalienceInput(4, PersonMemoryEngine.FaceBox(0.70f, 0.52f, 0.74f, 0.57f), sharpnessScore = 9f, edgeAcuityScore = 20f, matchedPersonHeight = 0.19f, absEulerY = 38f, aiSubjectSaliency = 0.10f, aiDepthScore = 0.30f, scenePersonCount = 8),
            FaceClusteringEngine.FaceSalienceInput(5, PersonMemoryEngine.FaceBox(0.82f, 0.49f, 0.865f, 0.54f), sharpnessScore = 8.8f, edgeAcuityScore = 19f, matchedPersonHeight = 0.20f, absEulerY = 40f, aiSubjectSaliency = 0.07f, aiDepthScore = 0.26f, scenePersonCount = 8)
        )
        val touristTiers = FaceClusteringEngine.classifyFaceSalience(touristPhoto)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, touristTiers[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, touristTiers[1])
        for (idx in 2..5) {
            assertEquals(
                "Distant cathedral bystander #$idx must remain BACKGROUND_PASSERBY",
                FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
                touristTiers[idx]
            )
        }
    }

    @Test
    fun classifyFaceSalience_preservesDarkIndoorSamePlanePeer_andPromotesCorroboratedThreeQuarterFace() {
        // 3 seated adults in a dim living room (DSC_0044.JPG pattern):
        // Left woman in dark blazer against dark window gets low U2-Net saliency (0.10) & 34 deg turn,
        // but matches foreground face width (0.072 vs 0.076), person height (0.44 vs 0.48), and 3D depth plane.
        val livingRoom = listOf(
            FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.17f, 0.31f, 0.242f, 0.44f), sharpnessScore = 12f, edgeAcuityScore = 24f, matchedPersonHeight = 0.44f, absEulerY = 34f, aiSubjectSaliency = 0.10f, aiDepthScore = 0.58f),
            FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.43f, 0.32f, 0.506f, 0.45f), sharpnessScore = 15f, edgeAcuityScore = 28f, matchedPersonHeight = 0.48f, absEulerY = 6f, aiSubjectSaliency = 0.84f, aiDepthScore = 0.68f),
            FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.62f, 0.31f, 0.695f, 0.44f), sharpnessScore = 14f, edgeAcuityScore = 27f, matchedPersonHeight = 0.47f, absEulerY = 18f, aiSubjectSaliency = 0.72f, aiDepthScore = 0.64f)
        )
        val roomTiers = FaceClusteringEngine.classifyFaceSalience(livingRoom)
        assertEquals(
            "Dark-clad seated foreground co-subject must stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            roomTiers[0]
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, roomTiers[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, roomTiers[2])

        // Corroborated 3/4 turned foreground face (46 deg yaw, YOLO person + AI Jury + strong ArcFace norm)
        // must be promoted so it is NOT silently deleted when unnamed!
        assertTrue(
            "Clear corroborated 3/4 foreground face must promote from attach-only",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 46f,
                relWidth = 0.072f,
                maxRelWidth = 0.076f,
                minSidePx = 68f,
                yoloPersonScore = 0.78f,
                confirmedFace = true,
                aiSubjectSaliency = 0.18f,
                juryRealHumanProb = 0.86f,
                rawFeatureNorm = 20.5f,
                isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false
            )
        )
        // Reject extreme side profile (> 52 deg), background passerby, or weak AI jury
        assertFalse(
            "Extreme 57 deg side profile must stay attach-only",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 57f,
                relWidth = 0.08f,
                maxRelWidth = 0.08f,
                minSidePx = 72f,
                yoloPersonScore = 0.82f,
                confirmedFace = true,
                aiSubjectSaliency = 0.70f,
                juryRealHumanProb = 0.90f,
                rawFeatureNorm = 21f,
                isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false
            )
        )
        assertFalse(
            "Background passerby must never promote",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 44f,
                relWidth = 0.072f,
                maxRelWidth = 0.08f,
                minSidePx = 64f,
                yoloPersonScore = 0.75f,
                confirmedFace = true,
                aiSubjectSaliency = 0.60f,
                juryRealHumanProb = 0.85f,
                rawFeatureNorm = 20f,
                isFlagshipR50OrR100 = true,
                isBackgroundPasserby = true
            )
        )
        assertFalse(
            "Low AI-jury real-human probability must not promote",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 44f,
                relWidth = 0.08f,
                maxRelWidth = 0.08f,
                minSidePx = 64f,
                yoloPersonScore = 0.75f,
                confirmedFace = true,
                aiSubjectSaliency = 0.60f,
                juryRealHumanProb = 0.35f,
                rawFeatureNorm = 20f,
                isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false
            )
        )
    }

    @Test
    fun optionAOverlay_focusBracketGeometryAndPetMaskQualityGate() {
        val imageBounds = androidx.compose.ui.geometry.Rect(0f, 0f, 1000f, 1500f)

        // 1. Focus bracket expansion hugs forehead/cheeks & clamps cleanly inside image bounds
        val edgeFace = androidx.compose.ui.geometry.Rect(2f, 5f, 102f, 125f)
        val expanded = com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry.expandFocusBracketRect(
            faceRect = edgeFace,
            bounds = imageBounds,
            isPet = false
        )
        assertTrue("Expanded left must clamp to image left", expanded.left >= imageBounds.left)
        assertTrue("Expanded top must clamp to image top", expanded.top >= imageBounds.top)
        assertTrue("Expanded right must extend gently beyond raw box", expanded.right > edgeFace.right)
        assertTrue("Expanded bottom must extend gently beyond raw box", expanded.bottom > edgeFace.bottom)

        // 2. Bracket arm length never overlaps opposing corners on tiny, normal, or giant close-up faces
        val sizes = listOf(4f, 22f, 60f, 160f, 750f)
        for (sz in sizes) {
            val rect = androidx.compose.ui.geometry.Rect(100f, 100f, 100f + sz, 100f + sz * 1.15f)
            val spec = com.luminagallery.drive.ui.screens.viewer.FaceOverlayGeometry.computeFocusBracketSpec(
                rect = rect,
                minArmPx = 18f,
                maxArmPx = 72f,
                minRadiusPx = 7f,
                maxRadiusPx = 30f
            )
            assertTrue(
                "Opposing bracket arms must leave an open center gap for size=$sz (arm=${spec.armLengthPx})",
                spec.armLengthPx * 2f < sz * 0.75f
            )
            assertTrue(
                "Corner radius must stay strictly smaller than arm length for size=$sz",
                spec.cornerRadiusPx > 0f && spec.cornerRadiusPx < spec.armLengthPx
            )
        }

        // 3. Pet EdgeSAM highlight quality gate accepts clean pet silhouette & rejects collapsed/shifted/bleeding masks
        val size = 64
        val target = PersonMemoryEngine.FaceBox(0.25f, 0.25f, 0.75f, 0.75f)

        val cleanPetAlpha = FloatArray(size * size)
        for (y in 0 until size) {
            for (x in 0 until size) {
                val dx = (x - 32f) / 14f
                val dy = (y - 32f) / 14f
                if (dx * dx + dy * dy <= 1f) cleanPetAlpha[y * size + x] = 0.92f
            }
        }
        assertTrue(
            "Clean centered pet silhouette must pass rim-only highlight quality gate",
            com.luminagallery.drive.data.repository.ai.SubjectMaskMath.isCleanPetHighlightMask(
                alpha = cleanPetAlpha,
                width = size,
                height = size,
                targetInWorkingCrop = target
            )
        )

        val collapsedAlpha = FloatArray(size * size)
        for (y in 30..32) for (x in 30..32) collapsedAlpha[y * size + x] = 0.9f
        assertFalse(
            "Collapsed tiny pet sliver must fail quality gate and fall back to focus brackets",
            com.luminagallery.drive.data.repository.ai.SubjectMaskMath.isCleanPetHighlightMask(
                alpha = collapsedAlpha,
                width = size,
                height = size,
                targetInWorkingCrop = target
            )
        )

        val shiftedOwnerAlpha = FloatArray(size * size)
        for (y in 2..20) for (x in 2..20) shiftedOwnerAlpha[y * size + x] = 0.95f
        assertFalse(
            "Shifted off-target mask must fail quality gate and fall back to focus brackets",
            com.luminagallery.drive.data.repository.ai.SubjectMaskMath.isCleanPetHighlightMask(
                alpha = shiftedOwnerAlpha,
                width = size,
                height = size,
                targetInWorkingCrop = target
            )
        )

        val backgroundExplosion = FloatArray(size * size) { 0.92f }
        assertFalse(
            "Full-frame background bleed must fail quality gate and fall back to focus brackets",
            com.luminagallery.drive.data.repository.ai.SubjectMaskMath.isCleanPetHighlightMask(
                alpha = backgroundExplosion,
                width = size,
                height = size,
                targetInWorkingCrop = target
            )
        )
    }

    @Test
    fun studioMattingMath_recoversForgottenParts_isolatesMultiPerson_andPreservesHairAndDepthShadows() {
        // 1. Normalization rejects flat noise & normalizes valid matte
        val flatNoise = FloatArray(64) { 0.08f + (it % 3) * 0.01f }
        assertFalse(com.luminagallery.drive.data.repository.ai.StudioMattingMath.normalizeRmbgOutputInPlace(flatNoise))
        val validMatte = FloatArray(64) { i -> if (i < 32) 0.04f else 0.94f }
        assertTrue(com.luminagallery.drive.data.repository.ai.StudioMattingMath.normalizeRmbgOutputInPlace(validMatte))
        assertEquals(0f, validMatte[0], 0.01f)
        assertEquals(1f, validMatte[63], 0.01f)

        val sz = 64
        // 2. Solo subject where EdgeSAM forgot the person's shadowed arm/hair on the left (x=14..22),
        //    while BRIA RMBG-1.4 sees the full person cleanly (x=14..48, y=12..54) -> RMBG recovers it!
        val rmbgSolo = FloatArray(sz * sz)
        val samForgottenSleeve = FloatArray(sz * sz)
        for (y in 12..54) {
            for (x in 14..48) rmbgSolo[y * sz + x] = 0.96f
            for (x in 24..48) samForgottenSleeve[y * sz + x] = 0.95f
        }
        val fusedSolo = com.luminagallery.drive.data.repository.ai.StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbgSolo,
            rmbgWidth = sz,
            rmbgHeight = sz,
            instanceAlpha = samForgottenSleeve,
            instanceWidth = sz,
            instanceHeight = sz,
            tapCropX = 0.55f,
            tapCropY = 0.50f,
            neighborBoxesInCrop = emptyList()
        )
        assertTrue("Solo subject must activate high-res studio matte mode", fusedSolo.usedHighResStudioMatte)
        assertTrue(
            "RMBG-1.4 must recover the shadowed sleeve/hair that EdgeSAM forgot at (18, 32)",
            fusedSolo.alpha[32 * sz + 18] >= 0.85f
        )

        // 3. Multi-person touching group: RMBG sees BOTH Person A (x=6..30) & Person B (x=31..58)
        //    plus EdgeSAM has a plain-color shadow leak into background (x=2..5),
        //    while user tapped Person A (x=18, y=32) with Person B as neighbor box!
        val rmbgTwoPeople = FloatArray(sz * sz)
        val samPersonAWithShadow = FloatArray(sz * sz)
        for (y in 10..54) {
            for (x in 6..58) rmbgTwoPeople[y * sz + x] = 0.96f
            for (x in 2..30) samPersonAWithShadow[y * sz + x] = 0.82f // includes wall shadow x=2..5!
        }
        val fusedGroup = com.luminagallery.drive.data.repository.ai.StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbgTwoPeople,
            rmbgWidth = sz,
            rmbgHeight = sz,
            instanceAlpha = samPersonAWithShadow,
            instanceWidth = sz,
            instanceHeight = sz,
            tapCropX = 18f / sz,
            tapCropY = 32f / sz,
            neighborBoxesInCrop = listOf(PersonMemoryEngine.FaceBox(32f / sz, 10f / sz, 58f / sz, 54f / sz))
        )
        assertTrue("Selected Person A core must remain solid", fusedGroup.alpha[32 * sz + 18] >= 0.85f)
        assertTrue(
            "Neighboring Person B must be cleanly excluded despite touching in RMBG",
            fusedGroup.alpha[32 * sz + 48] <= 0.10f
        )
        assertTrue(
            "Plain-color wall shadow outside RMBG (x=3) must be sheared cleanly",
            fusedGroup.alpha[32 * sz + 3] <= 0.10f
        )

        // 4. High-res guided matting + 3D Depth shadow guard shears far wall shadow while sealing eyes
        val rgb = IntArray(sz * sz) { 0xFFD8D8D8.toInt() }
        val rawAlpha = FloatArray(sz * sz)
        val depth = FloatArray(sz * sz) { 0.20f } // far plain wall
        for (y in 14..50) {
            for (x in 16..48) {
                rawAlpha[y * sz + x] = 0.96f
                depth[y * sz + x] = 0.82f // close foreground subject
                rgb[y * sz + x] = 0xFF334455.toInt()
            }
        }
        // Punch an interior hollow eye hole at (28..32, 24..27) + add a far-plane cast shadow leak on wall (x=49..53)
        for (y in 24..27) for (x in 28..32) rawAlpha[y * sz + x] = 0.05f
        for (y in 20..44) for (x in 49..53) {
            rawAlpha[y * sz + x] = 0.70f // cast shadow wrongly included in mask
            depth[y * sz + x] = 0.21f    // sits on the far wall plane!
            rgb[y * sz + x] = 0xFF888888.toInt()
        }
        val refined = com.luminagallery.drive.data.repository.ai.AiCreativeMath.refineCutoutAlphaGuided(
            alpha = rawAlpha,
            rgbPixels = rgb,
            width = sz,
            height = sz,
            upscaleFactor = 1.5f,
            depthGuide = depth,
            isHighResMatte = true
        )
        assertTrue("Interior eye hole must stay 100% sealed", refined[25 * sz + 30] >= 0.95f)
        assertTrue(
            "Far-plane cast shadow on plain wall must be strongly suppressed by 3D depth guard (${refined[32 * sz + 51]})",
            refined[32 * sz + 51] < 0.35f
        )
    }

    @Test
    fun conceptBankCacheCodec_roundTripsDetectsCorruptionAndInvalidatesOnFingerprintChange() {
        val dim = 16
        fun unitVec(seed: Int): FloatArray = FaceClusteringEngine.l2Normalize(
            FloatArray(dim) { i -> ((seed * 7 + i * 3) % 19 - 9).toFloat() + 0.25f }
        )
        val fp1 = com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.computeFingerprint(
            textModelAssetName = "siglip2_base_256_text_int8.onnx",
            textModelFileBytes = 270_000_000L,
            tokenizerAssetName = "siglip2_tokenizer.model",
            embeddingDim = dim,
            promptSignatureLines = listOf("a:hello", "b:world")
        )
        val fp2 = com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.computeFingerprint(
            textModelAssetName = "siglip2_base_256_text_int8.onnx",
            textModelFileBytes = 270_000_000L,
            tokenizerAssetName = "siglip2_tokenizer.model",
            embeddingDim = dim,
            promptSignatureLines = listOf("a:hello", "b:world_v2")
        )
        assertTrue("Prompt edits must produce a different fingerprint", fp1 != fp2)

        val snapshot = com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.Snapshot(
            fingerprint = fp1,
            embeddingDim = dim,
            realFace = unitVec(1),
            poster = unitVec(2),
            backOfHead = unitVec(3),
            statue = unitVec(4),
            doll = unitVec(5),
            monkeyFace = unitVec(6),
            faceJury = Array(com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.entries.size) { unitVec(10 + it) },
            petJury = Array(com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept.entries.size) { unitVec(30 + it) },
            petConcepts = listOf("DOG" to unitVec(50), "CAT" to unitVec(51)),
            nonPetConcepts = listOf(true to unitVec(60), false to unitVec(61)),
            smartScenes = listOf("sunsets" to unitVec(70), "beaches" to unitVec(71))
        )
        val encoded = com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.encode(snapshot)
        val decoded = com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.decode(
            bytes = encoded,
            expectedFingerprint = fp1,
            expectedEmbeddingDim = dim
        )
        assertNotNull("Valid binary cache must decode cleanly", decoded)
        assertEquals(dim, decoded!!.embeddingDim)
        assertEquals(snapshot.faceJury.size, decoded.faceJury.size)
        assertEquals(snapshot.petJury.size, decoded.petJury.size)
        assertEquals(snapshot.realFace[3], decoded.realFace[3], 1e-6f)
        assertEquals("sunsets", decoded.smartScenes[0].first)

        // Fingerprint mismatch must invalidate cache cleanly
        assertNull(
            "Changed prompt fingerprint must invalidate cached concept bank",
            com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.decode(encoded, fp2, dim)
        )
        // Single flipped byte must fail CRC32 check
        val corrupted = encoded.copyOf().also { it[it.size / 2] = (it[it.size / 2].toInt() xor 0xFF).toByte() }
        assertNull(
            "Corrupted binary cache must be rejected by CRC32",
            com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec.decode(corrupted, fp1, dim)
        )
    }

    @Test
    fun faceJuryTightFastPath_isMathematicallyEquivalentAndNeverBypassesBorderlineFakes() {
        val n = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.entries.size
        // Unmistakable living human on tight crop: real=0.22 vs all others=0.14 at T=100 -> p(real) > 0.996!
        val unmistakableTight = FloatArray(n) { 0.14f }.also { it[0] = 0.22f }
        assertTrue(
            "Overwhelming living human tight crop must trigger single-view fast-path",
            com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.isTightFaceUnmistakablyReal(unmistakableTight, 100f)
        )
        // Prove mathematically that EVEN an adversarial worst-case wide crop cannot flip corroborated judgeFace!
        val worstCaseWide = FloatArray(n) { 0.05f }.also {
            it[com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.POSTER_PRINT.ordinal] = 0.30f
        }
        val fullVerdict = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.judgeFace(
            tightScores = unmistakableTight,
            wideScores = worstCaseWide,
            isDepthFlatPlane = false,
            hasStrongLivingCorroboration = true,
            temperature = 100f
        )
        val fastVerdict = com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.judgeFace(
            tightScores = unmistakableTight,
            wideScores = null,
            isDepthFlatPlane = false,
            hasStrongLivingCorroboration = true,
            temperature = 100f
        )
        assertFalse("Corroborated unmistakable portrait must accept in full two-view mode", fullVerdict.reject)
        assertFalse("Corroborated unmistakable portrait must accept identically in fast-path mode", fastVerdict.reject)

        // Borderline candidate where statue/poster gets > 5% probability MUST NOT trigger fast-path
        val borderlineTight = FloatArray(n) { 0.14f }.also {
            it[0] = 0.19f
            it[com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.FaceConcept.STATUE.ordinal] = 0.175f
        }
        assertFalse(
            "Borderline candidate with non-human competitor must NOT skip wide context pass",
            com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.isTightFaceUnmistakablyReal(borderlineTight, 100f)
        )
    }

    @Test
    fun smartDepthSkipInteractiveRefineAndStickerBorderStyles_workCleanly() {
        val sz = 64
        // 1. Crisp binary-like RMBG silhouette skips redundant Depth Anything V2 pass
        val crispAlpha = FloatArray(sz * sz) { i ->
            val x = i % sz
            val y = i / sz
            if (x in 16..48 && y in 12..52) 0.98f else 0.01f
        }
        assertTrue(
            "Ultra-crisp silhouette with <3.2% uncertain pixels should skip Depth V2",
            com.luminagallery.drive.data.repository.ai.StudioMattingMath.isMatteCrispEnoughToSkipDepth(crispAlpha, sz, sz)
        )
        // Hazy shadowed scene keeps Depth V2 active
        val hazyAlpha = crispAlpha.copyOf()
        for (y in 10..54) for (x in 6..15) hazyAlpha[y * sz + x] = 0.45f // large soft shadow band!
        assertFalse(
            "Soft shadowed matte with large uncertain region must keep Depth V2 active",
            com.luminagallery.drive.data.repository.ai.StudioMattingMath.isMatteCrispEnoughToSkipDepth(hazyAlpha, sz, sz)
        )

        // 2. Interactive Refine: + Add second subject AND - Remove unwanted region
        val subjectA = FloatArray(sz * sz)
        val subjectB = FloatArray(sz * sz)
        for (y in 16..44) {
            for (x in 8..24) subjectA[y * sz + x] = 0.98f
            for (x in 40..56) subjectB[y * sz + x] = 0.98f
        }
        val added = com.luminagallery.drive.data.repository.ai.StudioMattingMath.applyInteractiveMaskRefinement(
            baseFullAlpha = subjectA,
            deltaFullAlpha = subjectB,
            width = sz,
            height = sz,
            addMode = true
        )
        assertTrue("Added second subject must be solid", added[30 * sz + 48] >= 0.95f)
        assertTrue("Original subject must remain solid", added[30 * sz + 16] >= 0.95f)

        val removed = com.luminagallery.drive.data.repository.ai.StudioMattingMath.applyInteractiveMaskRefinement(
            baseFullAlpha = added,
            deltaFullAlpha = subjectB,
            width = sz,
            height = sz,
            addMode = false
        )
        assertTrue("Erased subject B must be cleanly removed", removed[30 * sz + 48] <= 0.05f)
        assertTrue("Unselected subject A must remain intact", removed[30 * sz + 16] >= 0.95f)

        // 3. All 4 instant sticker border styles: Thin < Classic < Bold thickness & Dark Ink rim color
        val cleanPixels = IntArray(sz * sz) { i ->
            val x = i % sz
            val y = i / sz
            if (x in 22..42 && y in 22..42) (0xFF shl 24) or (200 shl 16) or (80 shl 8) or 60 else 0
        }
        fun opaqueCount(px: IntArray): Int = px.count { ((it ushr 24) and 0xFF) >= 128 }
        val thinPx = com.luminagallery.drive.data.repository.ai.AiCreativeMath.renderStyledStickerPixels(
            cleanPixels, sz, sz, baseOutlineRadius = 8, style = com.luminagallery.drive.data.repository.ai.StickerBorderStyle.THIN_CRISP
        )
        val classicPx = com.luminagallery.drive.data.repository.ai.AiCreativeMath.renderStyledStickerPixels(
            cleanPixels, sz, sz, baseOutlineRadius = 8, style = com.luminagallery.drive.data.repository.ai.StickerBorderStyle.CLASSIC_WHITE
        )
        val boldPx = com.luminagallery.drive.data.repository.ai.AiCreativeMath.renderStyledStickerPixels(
            cleanPixels, sz, sz, baseOutlineRadius = 8, style = com.luminagallery.drive.data.repository.ai.StickerBorderStyle.BOLD_VINYL
        )
        val darkPx = com.luminagallery.drive.data.repository.ai.AiCreativeMath.renderStyledStickerPixels(
            cleanPixels, sz, sz, baseOutlineRadius = 8, style = com.luminagallery.drive.data.repository.ai.StickerBorderStyle.DARK_INK
        )
        assertTrue("Thin border must be narrower than Classic", opaqueCount(thinPx) < opaqueCount(classicPx))
        assertTrue("Bold Vinyl border must be wider than Classic", opaqueCount(boldPx) > opaqueCount(classicPx))
        // Sample border pixel 3px outside the subject square (x=19, y=32): Classic is white, Dark Ink is charcoal
        val borderIdx = 32 * sz + 19
        val classicR = (classicPx[borderIdx] ushr 16) and 0xFF
        val darkR = (darkPx[borderIdx] ushr 16) and 0xFF
        assertTrue("Classic sticker border must be bright white ($classicR)", classicR >= 240)
        assertTrue("Dark Ink sticker border must be dark charcoal ($darkR)", darkR <= 40)
    }

    @Test
    fun videoSharpnessPickerMaskAnchoredPetHeadCropAndPetCoverScoring_behaveAccurately() {
        // 1. Video micro-window & Laplacian sharpness picker
        val window = FaceClusteringEngine.computeVideoMicroWindowTimesUs(targetTimeUs = 4_000_000L, durationMs = 10_000L, offsetMs = 350L)
        assertEquals(listOf(3_650_000L, 4_000_000L, 4_350_000L), window)

        val w = 48
        val h = 48
        val sharpFrame = IntArray(w * h) { i ->
            val v = if (((i % w) / 2 + (i / w) / 2) % 2 == 0) 230 else 30
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        val blurryFrame = IntArray(w * h) { i ->
            val v = 120 + ((i % w) * 16 / w)
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        val sharpScore = FaceClusteringEngine.computeFastFrameSharpness(sharpFrame, w, h)
        val blurryScore = FaceClusteringEngine.computeFastFrameSharpness(blurryFrame, w, h)
        assertTrue("Sharp frame ($sharpScore) must decisively beat motion-blurred frame ($blurryScore)", sharpScore > blurryScore * 5f)

        // 2. Mask-anchored pet head crop shifts dynamically onto an off-center right-curled cat!
        val maskW = 32
        val maskH = 32
        val offCenterMask = FloatArray(maskW * maskH)
        for (y in 8..28) {
            for (x in 18..30) offCenterMask[y * maskW + x] = 0.95f
        }
        val headRect = PetVisualEmbeddingEngine.computeMaskAnchoredHeadCropRect(offCenterMask, maskW, maskH)
        assertTrue("Off-center right pet head crop must shift right (centerX=${headRect.centerX})", headRect.centerX >= 0.62f)
        assertTrue("Head crop must still cover pet's top foreground zone (top=${headRect.top})", headRect.top <= 0.28f)
        val fallbackRect = PetVisualEmbeddingEngine.computeMaskAnchoredHeadCropRect(null, 0, 0)
        assertEquals(0.11f, fallbackRect.left, 1e-4f)
        assertEquals(0.68f, fallbackRect.bottom, 1e-4f)

        // 3. Pet cover scoring prefers crisp centered unclipped portrait over edge-clipped blurry sliver
        val centeredCrisp = PetRecognitionEngine.computePetPortraitQualityScore(
            confidence = 0.78f,
            box = PersonMemoryEngine.FaceBox(0.24f, 0.22f, 0.74f, 0.78f),
            fromObjectDetector = true,
            fromSemanticMask = true,
            sharpnessScore = 24f
        )
        val clippedBlurry = PetRecognitionEngine.computePetPortraitQualityScore(
            confidence = 0.78f,
            box = PersonMemoryEngine.FaceBox(0.0f, 0.62f, 0.22f, 1.0f),
            fromObjectDetector = true,
            fromSemanticMask = false,
            sharpnessScore = 3.5f
        )
        assertTrue("Centered sharp pet portrait ($centeredCrisp) must outscore edge-clipped blurry shot ($clippedBlurry)", centeredCrisp > clippedBlurry + 0.15f)
    }

    @Test
    fun rankCombineAndReassignCandidates_ordersStrictlyHighToLowAndFocusFaceZoomClampsCleanly() {
        fun vec(a: Float, b: Float, c: Float, d: Float): FloatArray =
            FaceClusteringEngine.l2Normalize(floatArrayOf(a, b, c, d))

        val target = FaceClusteringEngine.ClusterCandidate(
            personId = "p_target",
            centroid = vec(1f, 0f, 0f, 0f),
            sampleCount = 12,
            isNamed = true,
            photoIds = setOf("ph1", "ph2"),
            minPhotoEpochMs = 1_700_000_000_000L,
            maxPhotoEpochMs = 1_750_000_000_000L,
            companionAdultCounts = mapOf("p_mom" to 4)
        )
        val strongDup = FaceClusteringEngine.ClusterCandidate(
            personId = "p_strong_dup",
            centroid = vec(0.82f, 0.57f, 0f, 0f),
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("ph3")
        )
        val likelyDup = FaceClusteringEngine.ClusterCandidate(
            personId = "p_likely_dup",
            centroid = vec(0.48f, 0.87f, 0f, 0f),
            sampleCount = 2,
            isNamed = false,
            photoIds = setOf("ph4")
        )
        val unrelatedBaby = FaceClusteringEngine.ClusterCandidate(
            personId = "p_unrelated_baby",
            centroid = vec(0.10f, 0f, 0.99f, 0f),
            sampleCount = 4,
            isNamed = false,
            photoIds = setOf("ph5"),
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            minPhotoEpochMs = 1_100_000_000_000L,
            maxPhotoEpochMs = 1_200_000_000_000L,
            companionAdultCounts = mapOf("p_mom" to 3)
        )
        val coOccurringTwin = FaceClusteringEngine.ClusterCandidate(
            personId = "p_same_photo",
            centroid = vec(0.88f, 0.47f, 0f, 0f),
            sampleCount = 6,
            isNamed = true,
            photoIds = setOf("ph1", "ph6") // appears WITH target in ph1!
        )
        val rejectedLookalike = FaceClusteringEngine.ClusterCandidate(
            personId = "p_rejected",
            centroid = vec(0.75f, 0.66f, 0f, 0f),
            sampleCount = 5,
            isNamed = false,
            photoIds = setOf("ph7")
        )
        val differentSpeciesPet = FaceClusteringEngine.ClusterCandidate(
            personId = "pet_dog",
            centroid = vec(1f, 0f, 0f, 0f),
            sampleCount = 5,
            entityKind = PersonClusterEntity.KIND_PET_DOG,
            photoIds = setOf("ph8")
        )

        val ranked = FaceClusteringEngine.rankCombineCandidates(
            target = target,
            otherClusters = listOf(differentSpeciesPet, rejectedLookalike, coOccurringTwin, unrelatedBaby, likelyDup, strongDup),
            rejectedPairs = setOf(FaceClusteringEngine.canonicalPairKey("p_target", "p_rejected"))
        )
        // Must exclude different entityKind (pet) and order strictly: strong -> likely -> earlier baby -> co-occurring -> rejected!
        assertEquals(
            listOf("p_strong_dup", "p_likely_dup", "p_unrelated_baby", "p_same_photo", "p_rejected"),
            ranked.map { it.personId }
        )
        assertEquals(FaceClusteringEngine.CombineMatchTier.STRONG, ranked[0].tier)
        assertEquals(FaceClusteringEngine.CombineMatchTier.LIKELY, ranked[1].tier)
        assertEquals(FaceClusteringEngine.CombineMatchTier.EARLIER_ERA, ranked[2].tier)
        assertTrue(ranked[3].sharesPhoto)
        assertEquals(FaceClusteringEngine.CombineMatchTier.OTHER, ranked[3].tier)
        assertTrue(ranked[4].isRejected)

        // Reassign ranking puts the closest matching person #1 and demotes someone already in the same photo
        val reassignRanked = FaceClusteringEngine.rankReassignTargetsForFaces(
            faceEmbeddings = listOf(vec(0.80f, 0.60f, 0f, 0f)),
            targetEntityKind = PersonClusterEntity.KIND_HUMAN,
            otherClusters = listOf(unrelatedBaby, likelyDup, strongDup, coOccurringTwin),
            alreadyInPhotoIds = setOf("p_same_photo")
        )
        assertEquals("p_strong_dup", reassignRanked[0].first)
        assertTrue("Strong match similarity should exceed 0.95 (${reassignRanked[0].second})", reassignRanked[0].second > 0.95f)

        // Focus-face zoom transform centers an off-center right/top face and clamps pan within bounds
        val smallOffCenterFace = com.luminagallery.drive.ui.screens.people.FittedFaceRect(
            left = 780f,
            top = 180f,
            width = 110f,
            height = 120f
        )
        val zoom = com.luminagallery.drive.ui.screens.people.computeFocusFaceTransform(
            containerW = 1080f,
            containerH = 1920f,
            faceRect = smallOffCenterFace
        )
        assertTrue("Zoom scale must magnify small face (${zoom.scale})", zoom.scale in 1.85f..3.8f)
        assertTrue("Right-side face must pan image left (panX=${zoom.panX} < 0)", zoom.panX < 0f)
        assertTrue("Top-side face must pan image down (panY=${zoom.panY} > 0)", zoom.panY > 0f)
        val maxPanX = 1080f * (zoom.scale - 1f) * 0.5f
        val maxPanY = 1920f * (zoom.scale - 1f) * 0.5f
        assertTrue("panX must remain clamped within viewport bounds", kotlin.math.abs(zoom.panX) <= maxPanX + 0.01f)
        assertTrue("panY must remain clamped within viewport bounds", kotlin.math.abs(zoom.panY) <= maxPanY + 0.01f)
    }

    @Test
    fun petJury_correctsCatMislabeledAsDogWithoutAffectingRealDogsOrRejects() {
        fun petScores(vararg entries: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray {
            val arr = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.05f }
            for ((concept, score) in entries) arr[concept.ordinal] = score
            return arr
        }

        // Loafed / overhead tabby cat misclassified as DOG by YOLO/ImageNet -> SigLIP 2 strongly sees CAT!
        val catScores = petScores(
            SubjectVerificationJury.PetConcept.CAT to 0.34f,
            SubjectVerificationJury.PetConcept.DOG to 0.24f
        )
        val catVerdict = SubjectVerificationJury.judgePet(
            tightScores = catScores,
            wideScores = catScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 25f
        )
        assertFalse("Real domestic cat must not be rejected", catVerdict.reject)
        assertEquals(SubjectVerificationJury.PetConcept.CAT, catVerdict.resolvedDomesticConcept)
        assertEquals(
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.DOG, catVerdict)
        )

        // Genuine dog stays DOG cleanly
        val dogScores = petScores(
            SubjectVerificationJury.PetConcept.DOG to 0.33f,
            SubjectVerificationJury.PetConcept.CAT to 0.21f
        )
        val dogVerdict = SubjectVerificationJury.judgePet(
            tightScores = dogScores,
            wideScores = dogScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 25f
        )
        assertFalse(dogVerdict.reject)
        assertEquals(
            PetRecognitionEngine.PetSpecies.DOG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.DOG, dogVerdict)
        )

        // Borderline / ambiguous Cat vs Dog does not flip blindly
        val closeScores = petScores(
            SubjectVerificationJury.PetConcept.CAT to 0.28f,
            SubjectVerificationJury.PetConcept.DOG to 0.26f
        )
        val closeVerdict = SubjectVerificationJury.judgePet(
            tightScores = closeScores,
            wideScores = closeScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 25f
        )
        assertEquals(
            PetRecognitionEngine.PetSpecies.DOG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.DOG, closeVerdict)
        )

        // Non-pet wildlife (monkey/cow) remains rejected and never flips
        val wildScores = petScores(
            SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.36f,
            SubjectVerificationJury.PetConcept.CAT to 0.14f
        )
        val wildVerdict = SubjectVerificationJury.judgePet(
            tightScores = wildScores,
            wideScores = wildScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 25f
        )
        assertTrue(wildVerdict.reject)
        assertEquals(
            PetRecognitionEngine.PetSpecies.DOG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.DOG, wildVerdict)
        )
    }

    @Test
    fun petCoatAndMarkingVeto_separatesTuxedoFromTabbyAndSurfacesMergedOutliers() {
        // Build realistic 992-dim DINOv2-Base cat embeddings sharing a high visual similarity (same kitchen table)
        // but distinctly different CIELAB coat palettes & facial markings (black tuxedo vs brown tabby-white).
        fun makeCatEmbedding(
            visualSeedOffset: Float,
            coatDirA: Float,
            coatDirB: Float,
            spatialDirA: Float,
            spatialDirB: Float
        ): FloatArray {
            val probs = FloatArray(1000).apply { this[281] = 0.85f }
            val coat = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { idx ->
                if (idx % 2 == 0) coatDirA else coatDirB
            }
            val spatial = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { idx ->
                if (idx < 32) spatialDirA else spatialDirB
            }
            val visual = FloatArray(PetRecognitionEngine.PET_DINOV2_BASE_VISUAL_SLOTS) { idx ->
                when (idx) {
                    0 -> 1.0f
                    1 -> visualSeedOffset
                    else -> 0f
                }
            }
            return PetRecognitionEngine.buildDeepPetEmbedding(
                species = PetRecognitionEngine.PetSpecies.CAT,
                probs = probs,
                coatDescriptor = coat,
                spatialDescriptor = spatial,
                visualEmbedding = visual
            )
        }

        val tuxedoA = makeCatEmbedding(visualSeedOffset = 0.05f, coatDirA = 0.90f, coatDirB = 0.10f, spatialDirA = 0.88f, spatialDirB = 0.12f)
        val tuxedoB = makeCatEmbedding(visualSeedOffset = 0.12f, coatDirA = 0.84f, coatDirB = 0.16f, spatialDirA = 0.82f, spatialDirB = 0.18f)
        // Tabby cat shares very similar DINOv2 background/pose vector (visualSeedOffset = 0.18f -> visual cosine ~0.99!)
        // yet has opposing coat color & spatial marking pattern!
        val tabbyOnSameTable = makeCatEmbedding(visualSeedOffset = 0.18f, coatDirA = 0.10f, coatDirB = 0.90f, spatialDirA = 0.12f, spatialDirB = 0.88f)

        assertTrue(
            "Same tuxedo cat in slightly shifted lighting must pass coat & marking compatibility",
            PetRecognitionEngine.passesCoatAndMarkingCompatibility(PetRecognitionEngine.PetSpecies.CAT, tuxedoA, tuxedoB)
        )
        assertFalse(
            "Brown-tabby cat on same table must be vetoed against black tuxedo cat",
            PetRecognitionEngine.passesCoatAndMarkingCompatibility(PetRecognitionEngine.PetSpecies.CAT, tuxedoA, tabbyOnSameTable)
        )

        val tuxedoCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_tuxedo",
            centroid = tuxedoA,
            sampleCount = 12,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p1", "p2", "p3"),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(tuxedoA, sampleCount = 12))
        )
        // Matching tuxedoB succeeds; matching tabbyOnSameTable is strictly blocked despite high visual sim!
        assertEquals(
            "cat_tuxedo",
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = tuxedoB,
                candidates = listOf(tuxedoCluster)
            )?.personId
        )
        assertNull(
            "Tabby cat must NEVER auto-assign into Tuxedo Cat cluster",
            PetRecognitionEngine.findBestMatchingPetCluster(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = tabbyOnSameTable,
                candidates = listOf(tuxedoCluster)
            )
        )

        // Outlier auditor surfaces a 3-photo brown-tabby sub-cluster merged inside a 15-photo tuxedo cat cluster!
        val clusterFaces = (1..15).map { idx ->
            FaceClusteringEngine.ClusterMemberFace(
                faceId = "tux_$idx",
                itemId = "item_tux_$idx",
                embedding = if (idx % 2 == 0) tuxedoA else tuxedoB,
                qualityScore = 0.85f
            )
        } + (1..3).map { idx ->
            FaceClusteringEngine.ClusterMemberFace(
                faceId = "tabby_$idx",
                itemId = "item_tabby_$idx",
                embedding = tabbyOnSameTable,
                qualityScore = 0.82f
            )
        }
        val uncertain = FaceClusteringEngine.findUncertainFacesInCluster(
            faces = clusterFaces,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            maxResults = 10
        )
        val uncertainIds = uncertain.map { it.faceId }.toSet()
        assertTrue("Merged tabby outlier 1 must surface in Check uncertain photos ($uncertainIds)", "tabby_1" in uncertainIds)
        assertTrue("Merged tabby outlier 2 must surface in Check uncertain photos ($uncertainIds)", "tabby_2" in uncertainIds)
        assertTrue("Merged tabby outlier 3 must surface in Check uncertain photos ($uncertainIds)", "tabby_3" in uncertainIds)
        assertFalse("Genuine tuxedo core photos must NOT be flagged ($uncertainIds)", "tux_1" in uncertainIds)
    }

    @Test
    fun petSelfHealOutliersAndInteractiveGates_ejectMergedTabbyAndBlockCoatConflictingSuggestions() {
        fun makeCatEmbedding(
            visualSeedOffset: Float,
            coatDirA: Float,
            coatDirB: Float,
            spatialDirA: Float,
            spatialDirB: Float
        ): FloatArray {
            val probs = FloatArray(1000).apply { this[281] = 0.85f }
            val coat = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { idx ->
                if (idx % 2 == 0) coatDirA else coatDirB
            }
            val spatial = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { idx ->
                if (idx < 32) spatialDirA else spatialDirB
            }
            val visual = FloatArray(PetRecognitionEngine.PET_DINOV2_BASE_VISUAL_SLOTS) { idx ->
                when (idx) {
                    0 -> 1.0f
                    1 -> visualSeedOffset
                    else -> 0f
                }
            }
            return PetRecognitionEngine.buildDeepPetEmbedding(
                species = PetRecognitionEngine.PetSpecies.CAT,
                probs = probs,
                coatDescriptor = coat,
                spatialDescriptor = spatial,
                visualEmbedding = visual
            )
        }

        val tuxedoA = makeCatEmbedding(0.04f, 0.90f, 0.10f, 0.88f, 0.12f)
        val tuxedoB = makeCatEmbedding(0.11f, 0.84f, 0.16f, 0.82f, 0.18f)
        val tuxedoC = makeCatEmbedding(0.16f, 0.80f, 0.20f, 0.78f, 0.22f)
        val tabbyOnTable = makeCatEmbedding(0.14f, 0.10f, 0.90f, 0.12f, 0.88f)

        // 1. Self-heal outlier detector ejects all 3 merged tabby photos from a 15-photo tuxedo cluster
        val mixedFaces = (1..15).map { idx ->
            "tux_$idx" to when (idx % 3) {
                0 -> tuxedoA
                1 -> tuxedoB
                else -> tuxedoC
            }
        } + (1..3).map { idx -> "tabby_$idx" to tabbyOnTable }

        val ejected = PetRecognitionEngine.findOutlierPetFaceIds(mixedFaces, PetRecognitionEngine.PetSpecies.CAT).toSet()
        assertEquals(setOf("tabby_1", "tabby_2", "tabby_3"), ejected)

        // 2. Cohesive single-cat cluster with natural lighting variation suffers ZERO false ejections
        val pureTuxedo = (1..15).map { idx ->
            "tux_$idx" to when (idx % 3) {
                0 -> tuxedoA
                1 -> tuxedoB
                else -> tuxedoC
            }
        }
        assertTrue(
            "Pure tuxedo cluster must never be split by self-heal",
            PetRecognitionEngine.findOutlierPetFaceIds(pureTuxedo, PetRecognitionEngine.PetSpecies.CAT).isEmpty()
        )

        // 3. Interactive merge suggestions, Find More, and Combine rankings must NEVER recommend a coat-conflicting cat
        val tuxedoCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_tuxedo",
            centroid = tuxedoA,
            sampleCount = 15,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p1", "p2", "p3"),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(tuxedoA, sampleCount = 15))
        )
        val tabbyCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_tabby",
            centroid = tabbyOnTable,
            sampleCount = 4,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("p9", "p10"),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(tabbyOnTable, sampleCount = 4))
        )
        assertTrue(
            "People screen must NOT ask 'Are these the same Cat?' for tuxedo vs tabby",
            FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(tuxedoCluster, tabbyCluster)).isEmpty()
        )
        val findMoreMatches = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = tuxedoCluster,
            allClusters = listOf(tuxedoCluster, tabbyCluster),
            candidateFaces = listOf(
                FaceClusteringEngine.RetroactiveFaceCandidate(
                    faceId = "tabby_face",
                    itemId = "p9",
                    sourcePersonId = "cat_tabby",
                    embedding = tabbyOnTable,
                    qualityScore = 0.85f
                )
            )
        )
        assertTrue("Find More on Tuxedo Cat must NOT suggest coat-conflicting Tabby photos", findMoreMatches.isEmpty())

        val combineRanked = FaceClusteringEngine.rankCombineCandidates(
            target = tuxedoCluster,
            otherClusters = listOf(tabbyCluster)
        )
        assertEquals(1, combineRanked.size)
        assertEquals(
            "Combine sheet must demote coat-conflicting Tabby to OTHER (never STRONG/LIKELY)",
            FaceClusteringEngine.CombineMatchTier.OTHER,
            combineRanked.first().tier
        )
    }

    @Test
    fun zeroMismatchedBreedSlice_clearsDogNoiseAndImprovesTrueCatAlignment() {
        val dogProbs = FloatArray(1000).apply { this[207] = 0.85f } // Golden Retriever slot
        val catProbs = FloatArray(1000).apply { this[281] = 0.85f } // Tabby Cat slot
        val sharedCoat = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { idx -> if (idx % 3 == 0) 0.9f else 0.1f }
        val sharedSpatial = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { idx -> if (idx < 24) 0.8f else 0.2f }
        val sharedVisual = FloatArray(PetRecognitionEngine.PET_DINOV2_BASE_VISUAL_SLOTS) { idx -> if (idx == 0) 1f else 0.05f }

        val mislabeledAsDog = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetRecognitionEngine.PetSpecies.DOG,
            probs = dogProbs,
            coatDescriptor = sharedCoat,
            spatialDescriptor = sharedSpatial,
            visualEmbedding = sharedVisual
        )
        val trueCat = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetRecognitionEngine.PetSpecies.CAT,
            probs = catProbs,
            coatDescriptor = sharedCoat,
            spatialDescriptor = sharedSpatial,
            visualEmbedding = sharedVisual
        )

        val simBefore = FaceClusteringEngine.cosineSimilarity(mislabeledAsDog, trueCat)
        val repaired = PetRecognitionEngine.zeroMismatchedBreedSlice(mislabeledAsDog)
        val simAfter = FaceClusteringEngine.cosineSimilarity(repaired, trueCat)

        // All 118 breed slots are cleanly zeroed and vector stays unit-normalized
        for (i in 0 until PetRecognitionEngine.PET_BREED_SLOTS) {
            assertEquals(0f, repaired[i], 1e-6f)
        }
        val normSq = repaired.fold(0f) { acc, v -> acc + v * v }
        assertEquals(1f, normSq, 1e-4f)
        assertTrue(
            "Clearing stale cross-species dog breed slice must improve similarity to true CAT cluster ($simBefore -> $simAfter)",
            simAfter > simBefore
        )
        val comps = PetRecognitionEngine.computePetAppearanceComponents(repaired, trueCat)
        assertEquals(1f, comps.coatSim ?: 0f, 1e-4f)
        assertEquals(1f, comps.spatialSim ?: 0f, 1e-4f)
        assertEquals(1f, comps.visualSim ?: 0f, 1e-4f)
    }

    @Test
    fun petFallbackCornerVignette_neutralizesOuterCornersWhilePreservingCenterSubject() {
        val size = 64
        val brightRed = (0xFF shl 24) or (255 shl 16) or (0 shl 8) or 0
        val pixels = IntArray(size * size) { brightRed }
        PetVisualEmbeddingEngine.applyFallbackCornerVignetteInPlace(pixels, size, size)

        // Center pet face/body pixels remain 100% untouched
        assertEquals(brightRed, pixels[(size / 2) * size + (size / 2)])
        assertEquals(brightRed, pixels[(size / 2) * size + (size * 3 / 4)])

        // Far corner background fades strongly toward neutral mid-gray #808080 (128, 128, 128)
        val cornerPx = pixels[0]
        val cornerR = (cornerPx shr 16) and 0xFF
        val cornerG = (cornerPx shr 8) and 0xFF
        val cornerB = cornerPx and 0xFF
        assertTrue("Corner red ($cornerR) should fade sharply toward 128", cornerR in 135..170)
        assertTrue("Corner green ($cornerG) should lift sharply toward 128", cornerG in 90..120)
        assertTrue("Corner blue ($cornerB) should lift sharply toward 128", cornerB in 90..120)
    }

    @Test
    fun edgeSamAndDepthAspectMath_normalizesImageNetPadsAndUnpadsAccurately() {
        // 1. EdgeSAM ResizeLongestSide(1024) preserves 16:9 aspect ratio cleanly
        val (cw, ch) = SubjectHighlightMaskEngine.computeEdgeSamResizeLongestSide(1600, 900, 1024)
        assertEquals(1024, cw)
        assertEquals(576, ch)

        // 2. ImageNet normalization maps pure black (0,0,0) to ~(-2.12, -2.04, -1.80) and padded area to 0.0f
        val smallSz = 16
        val contentW = 16
        val contentH = 9
        val blackPx = IntArray(smallSz * smallSz) { 0xFF000000.toInt() }
        val buf = java.nio.ByteBuffer.allocateDirect(smallSz * smallSz * 3 * Float.SIZE_BYTES)
            .order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer()
        SubjectHighlightMaskEngine.fillEdgeSamNormalizedTensor(blackPx, smallSz, contentW, contentH, buf)
        assertTrue("Active black pixel R must be ~ -2.12σ, got ${buf.get(0)}", buf.get(0) < -2.0f)
        val paddedIdx = 12 * smallSz + 4
        assertEquals("Padded area below contentH must be exact 0.0f", 0f, buf.get(paddedIdx), 1e-6f)
        assertEquals("Padded area G plane must be exact 0.0f", 0f, buf.get(paddedIdx + smallSz * smallSz), 1e-6f)

        // 3. Un-padding maps valid bottom-right logit (y = 8/16 * 16 - 1 = 7) cleanly to output bottom-right (15, 15)
        val maskSz = 16
        val rawMasks = FloatArray(maskSz * maskSz) { -4f }
        rawMasks[7 * maskSz + 15] = 6.0f
        val unpadded = SubjectHighlightMaskEngine.unpadEdgeSamMasks(rawMasks, 1, maskSz, contentW = 1024, contentH = 512, inputSize = 1024)
        assertTrue("Bottom-right content corner must map to output bottom-right: ${unpadded[15 * maskSz + 15]}", unpadded[15 * maskSz + 15] > 4.0f)

        // 4. Depth Anything V2 aspect-preserving grid stays multiple of 14 and matches 3:4 orientation
        val (dw, dh) = DepthSubjectEngine.computeAspectPreservingGridSize(3000, 4000)
        assertEquals(0, dw % 14)
        assertEquals(0, dh % 14)
        assertTrue("Portrait 3:4 photo must produce taller depth grid (got ${dw}x${dh})", dh > dw)
    }

    @Test
    fun sigLip2JuryHeldPetAndOodNoiseGuard_protectsHeldPetsAndRejectsUniformNoise() {
        fun petScores(vararg overrides: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray {
            val arr = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.04f }
            for ((c, s) in overrides) arr[c.ordinal] = s
            return arr
        }

        // 1. Small kitten held on owner's shoulder: tight sees CAT, 7.3x wide sees owner PERSON -> MUST ACCEPT!
        val heldKitten = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.CAT to 0.145f,
                SubjectVerificationJury.PetConcept.PERSON to 0.060f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.155f,
                SubjectVerificationJury.PetConcept.CAT to 0.055f
            ),
            claimed = SubjectVerificationJury.PetConcept.CAT,
            temperature = 110f
        )
        assertFalse("Held kitten on owner's shoulder must NOT be falsely rejected as PERSON: $heldKitten", heldKitten.reject)

        // 2. Uniform 10-way OOD noise (all cosines ~0.02f) must be rejected instead of passing at 40% domestic!
        val uniformNoise = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.02f }
        val noiseVerdict = SubjectVerificationJury.judgePet(
            tightScores = uniformNoise,
            wideScores = uniformNoise,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 110f
        )
        assertTrue("10-way uniform low-cosine OOD noise must be rejected: $noiseVerdict", noiseVerdict.reject)
        assertEquals("ood-noise", noiseVerdict.reason)
    }

    @Test
    fun dinov2MaskedPatchPoolingAndPoseInvariantSpatialCoat_preserveFurIdentityAcrossPoses() {
        // 1. Masked patch pooling focuses on foreground patch tokens (mask=1) and ignores background patches (mask=0)
        val dim = 8
        val numTokens = 1 + 4
        val tokens = FloatArray(numTokens * dim)
        // CLS = neutral mixed [1, 1, 0, ...], foreground patches (0,1) = [1, 0, 0, ...], bg patches (2,3) = [0, 1, 0, ...]
        tokens[0] = 1f; tokens[1] = 1f
        tokens[1 * dim + 0] = 5f
        tokens[2 * dim + 0] = 5f
        tokens[3 * dim + 1] = 5f
        tokens[4 * dim + 1] = 5f
        val pooled = PetVisualEmbeddingEngine.poolDinoClsAndMaskedPatches(
            allTokens = tokens,
            numTokens = numTokens,
            dim = dim,
            patchWeights = floatArrayOf(1f, 1f, 0f, 0f),
            patchBlendWeight = 0.50f
        )
        assertTrue("Foreground patch feature [0] (${pooled[0]}) must strictly beat masked-out bg feature [1] (${pooled[1]})", pooled[0] > pooled[1] + 0.15f)

        // 2. Pose-invariant spatial coat: upright tuxedo (black top, white bottom) matches horizontal lying tuxedo (white left, black right)!
        val darkPx = (0xFF shl 24) or (24 shl 16) or (24 shl 8) or 28
        val lightPx = (0xFF shl 24) or (235 shl 16) or (235 shl 8) or 232
        val uprightW = 40; val uprightH = 80
        val uprightPx = IntArray(uprightW * uprightH) { idx ->
            val y = idx / uprightW
            if (y < uprightH / 2) darkPx else lightPx
        }
        val lyingW = 80; val lyingH = 40
        val lyingPx = IntArray(lyingW * lyingH) { idx ->
            val x = idx % lyingW
            if (x < lyingW / 2) lightPx else darkPx
        }
        val uprightDesc = PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(uprightPx, uprightW, uprightH)
        val lyingDesc = PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(lyingPx, lyingW, lyingH)
        val poseSim = FaceClusteringEngine.cosineSimilarity(uprightDesc, lyingDesc)
        assertTrue("Upright vs reversed-horizontal lying tuxedo cat must stay tightly aligned (poseSim=$poseSim)", poseSim >= 0.85f)

        // 3. Connected-component tight-mask filter zeros disconnected neighbor cat island in corner
        val mw = 12; val mh = 12
        val rawMask = FloatArray(mw * mh)
        for (y in 4..8) for (x in 4..8) rawMask[y * mw + x] = 0.9f // main cat
        rawMask[0 * mw + 0] = 0.9f; rawMask[0 * mw + 1] = 0.9f // disconnected neighbor corner fragment
        val comp = SemanticSegmentationEngine.extractConnectedComponentMask(rawMask, mw, mh, seedX = 6, seedY = 6)
        assertTrue("Main foreground cat must be kept", comp[6 * mw + 6])
        assertFalse("Disconnected neighbor cat fragment in corner must be zeroed", comp[0])
    }

    @Test
    fun humanFaceSotaGuards_preserveWarmSkinBlockZeroWeightPrototypesAndEnforceAdultInfantFirewall() {
        fun packRgb(r: Int, g: Int, b: Int): Int =
            (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

        // 1. Warm indoor tungsten portrait (R=180, G=115, B=75) & melanin-rich skin (R=110, G=68, B=46)
        //    must pass through stabilizeFaceCropPixelsIfNeeded 100% untouched (zero false monochrome!)
        val warmTungsten = IntArray(128) { i ->
            val s = 0.65f + 0.50f * (i / 127f)
            packRgb((180 * s).toInt().coerceAtMost(255), (115 * s).toInt().coerceAtMost(255), (75 * s).toInt().coerceAtMost(255))
        }
        assertTrue(
            "Warm indoor tungsten portrait must remain untouched RGB",
            FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(warmTungsten) === warmTungsten
        )
        val darkerSkin = IntArray(128) { i ->
            val s = 0.70f + 0.65f * (i / 127f)
            packRgb((110 * s).toInt().coerceAtMost(255), (68 * s).toInt().coerceAtMost(255), (46 * s).toInt().coerceAtMost(255))
        }
        assertTrue(
            "Melanin-rich portrait must remain untouched RGB (no false monochrome!)",
            FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(darkerSkin) === darkerSkin
        )

        // 2. Pre-L2 QMagFace norm-weighted TTA favors higher-norm sharp view over low-norm blurry view
        val sharpRaw = FloatArray(512).apply { this[0] = 24f }
        val blurryRaw = FloatArray(512).apply { this[1] = 8f }
        val tta = FaceEmbeddingEngine.fusePreL2NormWeightedEmbeddings(listOf(sharpRaw to 1.0f, blurryRaw to 0.65f))
        assertTrue("High-norm sharp view (${tta[0]}) must dominate blurry view (${tta[1]})", tta[0] > tta[1] * 3.5f)

        // 3. updatePrototypeBank with sampleWeight == 0f must NOT poison an established prototype bank!
        val goodProto = FaceClusteringEngine.FacePrototype(FloatArray(512).apply { this[0] = 1f }, sampleCount = 5)
        val junkBlurry = FloatArray(512).apply { this[1] = 1f }
        val afterJunk = FaceClusteringEngine.updatePrototypeBank(
            existing = listOf(goodProto),
            newEmbedding = junkBlurry,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = 1_700_000_000_000L,
            sampleWeight = 0f
        )
        assertEquals("Zero-weight junk face must never be appended as a prototype", 1, afterJunk.size)
        assertEquals(5, afterJunk.first().sampleCount)

        // 4. Adult<->Infant firewall holds even when an established 20-photo adult has a sampleCount=1 sub-prototype!
        val adultVec = FloatArray(512).apply { this[0] = 1f }
        val adultCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "adult_mom",
            centroid = adultVec,
            sampleCount = 20,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(adultVec, FaceClusteringEngine.FaceAgeBand.STANDARD, sampleCount = 19),
                FaceClusteringEngine.FacePrototype(adultVec, FaceClusteringEngine.FaceAgeBand.STANDARD, sampleCount = 1)
            )
        )
        val infantEval = FaceClusteringEngine.evaluateFaceAgainstCandidate(
            embedding = adultVec,
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            faceQuality = 0.85f,
            context = FaceClusteringEngine.PhotoMatchContext(),
            candidate = adultCluster
        )
        assertFalse("Infant face must NEVER bypass adult firewall via a sampleCount=1 secondary prototype", infantEval.eligible)

        // 5. Tiny 2-photo unnamed scan-order split must NOT trigger twin-rival threshold tightening!
        val splitA = FaceClusteringEngine.ClusterCandidate(
            personId = "u1",
            centroid = FloatArray(512).apply { this[0] = 0.90f; this[1] = 0.436f },
            sampleCount = 3,
            isNamed = false
        )
        val splitB = FaceClusteringEngine.ClusterCandidate(
            personId = "u2",
            centroid = FloatArray(512).apply { this[0] = 0.50f; this[2] = 0.866f },
            sampleCount = 2,
            isNamed = false
        )
        val splitCal = FaceClusteringEngine.computeClusterCalibrations(listOf(splitA, splitB))
        assertEquals(0f, splitCal["u1"]?.thresholdDelta ?: 0f, 1e-6f)
        assertEquals(0f, splitCal["u1"]?.extraAmbiguityMargin ?: 0f, 1e-6f)
    }

    @Test
    fun realWorldSotaWaveA_antiAliasBoxPyramidScrfdPitchWbfHungarianBurstMedoidSpectralAndProvenance() {
        // 1. 2x2 box-filter halving + ROI transform remapping preserves exact pixel-center mapping
        val px4x4 = IntArray(16) { (0xFF shl 24) or (120 shl 16) or (80 shl 8) or 40 }
        val (halved, hw, hh) = FaceEmbeddingEngine.halvePixelsBox2x2(px4x4, 4, 4)
        assertEquals(2, hw); assertEquals(2, hh)
        assertEquals(120, (halved[0] ushr 16) and 0xFF)
        val origTf = FaceClusteringEngine.SimilarityTransform2D(a = 0.25f, b = 0.0f, tx = -10f, ty = -20f)
        val adjTf = FaceEmbeddingEngine.adjustTransformForBoxHalvedRoi(origTf, x0 = 40, y0 = 80, factor = 4)
        val pOrig = origTf.map(FaceClusteringEngine.Point2D(40f + 4f * 12f, 80f + 4f * 7f))
        val pAdj = adjTf.map(FaceClusteringEngine.Point2D(12f, 7f))
        assertEquals(pOrig.x, pAdj.x, 1e-4f)
        assertEquals(pOrig.y, pAdj.y, 1e-4f)

        // 2. SCRFD 5-point pitch detects looking-down (< -12°) vs neutral (~0°) vs chin-up (> +12°)
        val lEye = FaceClusteringEngine.Point2D(38.3f, 51.6f)
        val rEye = FaceClusteringEngine.Point2D(73.5f, 51.6f)
        val mouth = FaceClusteringEngine.Point2D(56.0f, 92.3f)
        val neutralPitch = ScrfdFaceDecoder.estimatePitchFromFivePoints(lEye, rEye, FaceClusteringEngine.Point2D(56.0f, 71.7f), mouth)
        val downPitch = ScrfdFaceDecoder.estimatePitchFromFivePoints(lEye, rEye, FaceClusteringEngine.Point2D(56.0f, 80.0f), mouth)
        val upPitch = ScrfdFaceDecoder.estimatePitchFromFivePoints(lEye, rEye, FaceClusteringEngine.Point2D(56.0f, 62.0f), mouth)
        assertTrue("Neutral pitch should be near 0 (got $neutralPitch)", kotlin.math.abs(neutralPitch) < 3f)
        assertTrue("Looking-down pitch must be strongly negative (got $downPitch)", downPitch < -15f)
        assertTrue("Chin-up pitch must be strongly positive (got $upPitch)", upPitch > 15f)

        // 3. Same-schema SCRFD WBF landmark fusion blends overlapping detections by conf^2 * tileScale
        val candA = FaceEmbeddingEngine.DetectedFaceCandidate(
            left = 100f, top = 100f, right = 200f, bottom = 200f,
            eulerX = 0f, eulerY = 0f, eulerZ = 0f,
            leftEye = FaceClusteringEngine.Point2D(130f, 140f),
            rightEye = FaceClusteringEngine.Point2D(170f, 140f),
            nose = FaceClusteringEngine.Point2D(150f, 160f),
            mouthLeft = FaceClusteringEngine.Point2D(135f, 180f),
            mouthRight = FaceClusteringEngine.Point2D(165f, 180f),
            mouthBottom = null, leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
            sourceTileScale = 1f, scrfdConfidence = 0.65f
        )
        val candB = candA.copy(
            leftEye = FaceClusteringEngine.Point2D(132f, 141f),
            sourceTileScale = 2f, scrfdConfidence = 0.90f
        )
        val fusedCand = ScrfdFaceDecoder.fuseSameSchemaScrfdCandidates(candA, candB)
        assertNotNull("Overlapping high-conf SCRFD detections must fuse via WBF", fusedCand)
        assertTrue("Higher-weight 2x tile detection must pull fused eye closer to 132", (fusedCand?.leftEye?.x ?: 0f) > 131.3f)

        // 4. Exact Hungarian bipartite matching solves group-photo look-alike case where greedy fails!
        //    Face 0: Alice = 0.72, Bob = 0.70 (greedy grabs Alice!)
        //    Face 1: Alice = 0.70, Bob = 0.00 (greedy orphans Face 1; Hungarian assigns F0->Bob, F1->Alice!)
        val vAlice = FloatArray(512).apply { this[0] = 1f }
        val vBob = FloatArray(512).apply { this[1] = 1f }
        val f0Emb = FaceClusteringEngine.l2Normalize(FloatArray(512).apply { this[0] = 0.72f; this[1] = 0.70f })
        val f1Emb = FaceClusteringEngine.l2Normalize(FloatArray(512).apply { this[0] = 0.70f; this[2] = 0.714f })
        val cAlice = FaceClusteringEngine.ClusterCandidate("alice", vAlice, sampleCount = 10, isNamed = true)
        val cBob = FaceClusteringEngine.ClusterCandidate("bob", vBob, sampleCount = 10, isNamed = true)
        val hungarianRes = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(0, f0Emb, qualityScore = 0.85f, ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD),
                FaceClusteringEngine.PhotoFaceForAssignment(1, f1Emb, qualityScore = 0.85f, ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD)
            ),
            candidates = listOf(cAlice, cBob)
        )
        assertEquals("Hungarian must route Face 0 -> Bob so BOTH faces match!", "bob", hungarianRes[0]?.personId)
        assertEquals("Hungarian must route Face 1 -> Alice instead of stranding it!", "alice", hungarianRes[1]?.personId)

        // 5. IJB-C temporal burst de-weighting downweights a 16-shot burst by 1/sqrt(16) = 0.25x
        val baseT = 1_700_000_000_000L
        val epochs = LongArray(17) { i -> if (i == 0) baseT - 86_400_000L * 10 else baseT + i * 2_000L }
        val quals = FloatArray(17) { 0.8f }
        val burstW = FaceClusteringEngine.computeBurstSessionWeights(epochs, quals)
        assertEquals("Standalone photo gets full q^2 = 0.64", 0.64f, burstW[0], 1e-4f)
        assertEquals("Each frame of 16-shot burst gets q^2 / 4 = 0.16", 0.16f, burstW[1], 1e-4f)

        // 6. Medoid+Recency cover selector rejects crisp outlier in favor of representative core face
        val coreEmb = FloatArray(512).apply { this[0] = 1f }
        val outlierEmb = FloatArray(512).apply { this[1] = 1f }
        val coverPick = FaceClusteringEngine.selectBestRepresentativeCover(
            faces = listOf(
                FaceClusteringEngine.CoverCandidateFace("f_outlier", outlierEmb, qualityScore = 0.99f, photoEpochMs = 2000L),
                FaceClusteringEngine.CoverCandidateFace("f_core1", coreEmb, qualityScore = 0.82f, photoEpochMs = 1000L),
                FaceClusteringEngine.CoverCandidateFace("f_core2", coreEmb, qualityScore = 0.85f, photoEpochMs = 2000L),
                FaceClusteringEngine.CoverCandidateFace("f_core3", coreEmb, qualityScore = 0.78f, photoEpochMs = 1500L)
            ),
            centroid = coreEmb
        )
        assertEquals("Medoid+recency cover must pick sharp recent core face, NOT 0.99 outlier!", "f_core2", coverPick?.faceId)

        // 7. Spectral bimodal mixed-cluster detector catches 2-person accidental merge & ignores clean cluster
        val mixedFaces = (0 until 5).map { i ->
            FaceClusteringEngine.ClusterMemberFace("a$i", "pa$i", FloatArray(512).apply { this[0] = 0.99f; this[10 + i] = 0.1f })
        } + (0 until 5).map { i ->
            FaceClusteringEngine.ClusterMemberFace("b$i", "pb$i", FloatArray(512).apply { this[1] = 0.99f; this[20 + i] = 0.1f })
        }
        val split = FaceClusteringEngine.detectMixedClusterBipartition(mixedFaces)
        assertNotNull("Bimodal 2-person mixed cluster must be detected cleanly", split)
        assertEquals(5, split?.groupAFaceIds?.size)
        assertEquals(5, split?.groupBFaceIds?.size)
        val cleanFaces = (0 until 8).map { i ->
            FaceClusteringEngine.ClusterMemberFace("c$i", "pc$i", FloatArray(512).apply { this[0] = 0.97f; this[10 + i] = 0.12f })
        }
        assertNull("Clean single-identity cluster must NOT trigger mixed split", FaceClusteringEngine.detectMixedClusterBipartition(cleanFaces))

        // 8. Media Provenance Firewall + 64-bit Perceptual dHash dedup
        assertEquals(
            FaceClusteringEngine.MediaProvenance.NON_CAMERA_CLUTTER,
            FaceClusteringEngine.classifyMediaProvenance("Screenshot_20261207.png", "Pictures/Screenshots/", "image/png")
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.MESSENGER_SHARED,
            FaceClusteringEngine.classifyMediaProvenance("group.png", "Download/", "image/png", 2000, 1126)
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.NON_CAMERA_CLUTTER,
            FaceClusteringEngine.classifyMediaProvenance("saved.png", "Download/", "image/png", 1080, 2400)
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.MESSENGER_SHARED,
            FaceClusteringEngine.classifyMediaProvenance("IMG-20261207-WA0012.jpg", "Android/media/com.whatsapp/WhatsApp Images/", "image/jpeg")
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
            FaceClusteringEngine.classifyMediaProvenance("PXL_20261207.jpg", "DCIM/Camera/", "image/jpeg", hasCameraExif = true)
        )
        val lumaA = IntArray(72) { i -> (i % 9) * 28 }
        val lumaB = IntArray(72) { i -> ((i % 9) * 28 + 2).coerceAtMost(255) } // minor HEVC compression jitter
        assertTrue(
            "Minor H.264/HEVC brightness jitter must stay identical under dHash",
            FaceClusteringEngine.dHashHammingDistance(
                FaceClusteringEngine.computePerceptualDHash64(lumaA),
                FaceClusteringEngine.computePerceptualDHash64(lumaB)
            ) <= 1
        )
    }

    @Test
    fun realWorldSotaWaveB_dinov2ArtifactGateShadesOfGrayRivalFisherOpenSetJuryAndHybridRrf() {
        // 1. DINOv2 high-norm register-artifact outlier token (10x median norm) MUST be rejected!
        val dim = 64
        val patchCount = 16
        val tokens = FloatArray((1 + patchCount) * dim)
        tokens[0] = 1f // CLS
        for (p in 0 until patchCount) {
            val off = (p + 1) * dim
            if (p == 0) {
                // Register-artifact outlier scratchpad token with 10x norm pointing in junk dim 2!
                tokens[off + 2] = 10.0f
            } else {
                tokens[off + 1] = 1.0f // Genuine fur signal in dim 1
            }
        }
        val weights = FloatArray(patchCount) { 1f }
        val pooled = PetVisualEmbeddingEngine.poolDinoClsAndMaskedPatches(tokens, 1 + patchCount, dim, weights, 0.55f)
        assertTrue("Genuine fur signal dim 1 (${pooled[1]}) must crush 10x artifact outlier dim 2 (${pooled[2]})", pooled[1] > pooled[2] + 0.25f)

        // 2. Background-anchored Shades-of-Gray reads warm white wall WITHOUT being fooled by orange ginger cat!
        val w = 32; val h = 32
        val pixels = IntArray(w * h)
        val alpha = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val isCat = x in 6..25 && y in 6..25
                alpha[y * w + x] = if (isCat) 1f else 0f
                // Warm tungsten neutral white wall around cat (R=220, G=180, B=130) vs vivid orange cat
                pixels[y * w + x] = if (isCat) {
                    (0xFF shl 24) or (235 shl 16) or (110 shl 8) or 30
                } else {
                    (0xFF shl 24) or (220 shl 16) or (180 shl 8) or 130
                }
            }
        }
        val wbGains = PetRecognitionEngine.computeBackgroundAnchoredIlluminantGains(pixels, w, h, alpha)
        assertTrue("Warm tungsten background must boost blue gain (${wbGains[2]}) > red gain (${wbGains[0]})", wbGains[2] > wbGains[0] + 0.15f)

        // 3. Rival Household Diagonal-LDA Fisher Discriminant separates two similar cats cleanly!
        val catAProtos = (0 until 4).map { i ->
            FaceClusteringEngine.FacePrototype(
                FaceClusteringEngine.l2Normalize(FloatArray(768).apply { this[0] = 0.90f; this[5] = 0.25f; this[10 + i] = 0.05f })
            )
        }
        val catBProtos = (0 until 4).map { i ->
            FaceClusteringEngine.FacePrototype(
                FaceClusteringEngine.l2Normalize(FloatArray(768).apply { this[0] = 0.90f; this[5] = -0.25f; this[20 + i] = 0.05f })
            )
        }
        val candCatA = FaceClusteringEngine.ClusterCandidate("catA", catAProtos[0].embedding, 4, isNamed = true, entityKind = PersonClusterEntity.KIND_PET_CAT, prototypes = catAProtos)
        val candCatB = FaceClusteringEngine.ClusterCandidate("catB", catBProtos[0].embedding, 4, isNamed = true, entityKind = PersonClusterEntity.KIND_PET_CAT, prototypes = catBProtos)
        val queryCatA = FaceClusteringEngine.l2Normalize(FloatArray(768).apply { this[0] = 0.90f; this[5] = 0.22f })
        val fisherScore = PetRecognitionEngine.computeRivalFisherPreference(queryCatA, candCatA, candCatB)
        assertTrue("Diagonal-LDA Fisher axis must strongly confirm Cat A over look-alike Cat B ($fisherScore)", fisherScore >= 0.75f)

        // 4. SigLIP 2 Open-Set OOD Face Guard + Log-Linear View Fusion
        val oodFaceNoise = FloatArray(SubjectVerificationJury.FaceConcept.entries.size) { 0.015f }
        val oodFaceVerdict = SubjectVerificationJury.judgeFace(oodFaceNoise, oodFaceNoise, temperature = 112.8f)
        assertTrue("Uniform low-cosine OOD foliage/noise must be rejected by judgeFace", oodFaceVerdict.reject)
        assertEquals("ood-noise", oodFaceVerdict.reason)

        // Razor-thin tight real (+0.015) vs massive wide poster win (+0.11): log-linear fusion must REJECT!
        val tightBarelyReal = FloatArray(SubjectVerificationJury.FaceConcept.entries.size) { 0.04f }.apply {
            this[SubjectVerificationJury.FaceConcept.REAL_HUMAN.ordinal] = 0.135f
            this[SubjectVerificationJury.FaceConcept.POSTER_PRINT.ordinal] = 0.120f
        }
        val wideClearPoster = FloatArray(SubjectVerificationJury.FaceConcept.entries.size) { 0.04f }.apply {
            this[SubjectVerificationJury.FaceConcept.REAL_HUMAN.ordinal] = 0.080f
            this[SubjectVerificationJury.FaceConcept.POSTER_PRINT.ordinal] = 0.190f
        }
        val posterVerdict = SubjectVerificationJury.judgeFace(tightBarelyReal, wideClearPoster, temperature = 112.8f)
        assertTrue("Log-linear view fusion must let strong wide poster defeat narrow tight real", posterVerdict.reject)

        // 5. General Visual Negation + Conjunction Splitting + Weighted RRF
        val negParsed = SemanticEmbeddingCodec.parsePersonAndSceneQuery("beach without dogs", emptyList())
        assertEquals("beach", negParsed.remainingSceneQuery)
        assertEquals(listOf("dogs"), negParsed.negatedSceneTerms)
        val conjParts = SemanticEmbeddingCodec.splitConjunctionQuery("cat and dog")
        assertEquals(listOf("cat", "dog"), conjParts)
        val rrf = SemanticEmbeddingCodec.fuseWeightedRrf(
            lexicalRankedIds = listOf("receipt_ocr_only", "sunset_beach_both"),
            visualRankedIds = listOf("sunset_beach_both", "sunset_beach_vis"),
            exactStructuralIds = emptySet()
        )
        assertEquals("Photo matching BOTH lexical and visual channels must rank #1 under RRF!", "sunset_beach_both", rrf.first())
    }

    @Test
    fun realWorldSotaWaveC_interiorHolePreservationBlurFusionUnpaddedSamStabilityAnd3dPlaneAntiSpoof() {
        // 1. refineCutoutAlphaGuided MUST preserve large enclosed background hole (arm-waist / mug handle)
        //    while still sealing a tiny 2x2 eye pinhole!
        val w = 64; val h = 64
        val alpha = FloatArray(w * h)
        val rgb = IntArray(w * h) { (0xFF shl 24) or (220 shl 16) or (220 shl 8) or 220 } // light gray bg
        for (y in 8..55) {
            for (x in 8..55) {
                val isLargeHole = x in 24..39 && y in 24..39 // 256 px = 6.25% > 1.8% -> genuine enclosed bg hole!
                val isTinyEye = x in 14..15 && y in 14..15    // 4 px = 0.1% <= 1.8% -> eye pinhole to seal!
                if (!isLargeHole && !isTinyEye) {
                    alpha[y * w + x] = 1f
                    rgb[y * w + x] = (0xFF shl 24) or (30 shl 16) or (40 shl 8) or 180 // dark blue subject
                }
            }
        }
        val refined = AiCreativeMath.refineCutoutAlphaGuided(alpha, rgb, w, h, upscaleFactor = 1.2f, isHighResMatte = true)
        assertTrue("Center of enclosed mug-handle / arm-waist gap must STAY transparent (${refined[32 * w + 32]})", refined[32 * w + 32] < 0.25f)
        assertTrue("Tiny 2x2 eye pinhole must still seal solid (${refined[14 * w + 14]})", refined[14 * w + 14] > 0.85f)

        // 2. PhotoRoom Dual-Radius Blur-Fusion unmixes green-screen spill from semi-transparent hair
        //    while keeping opaque interior pixels bit-exactly unchanged!
        val bw = 40; val bh = 40
        val fgColor = (0xFF shl 24) or (220 shl 16) or (40 shl 8) or 40 // crisp red hair
        val bgColor = (0xFF shl 24) or (20 shl 16) or (230 shl 8) or 20 // bright green bg
        val bfPixels = IntArray(bw * bh) { bgColor }
        val bfAlpha = FloatArray(bw * bh) { 0f }
        for (y in 8..31) {
            for (x in 8..31) {
                val isEdge = x <= 11 || x >= 28 || y <= 11 || y >= 28
                if (isEdge) {
                    bfAlpha[y * bw + x] = 0.5f
                    // Composited pixel I = 0.5 * F + 0.5 * B = (120, 135, 30) — strong green halo!
                    bfPixels[y * bw + x] = (0xFF shl 24) or (120 shl 16) or (135 shl 8) or 30
                } else {
                    bfAlpha[y * bw + x] = 1.0f
                    bfPixels[y * bw + x] = fgColor
                }
            }
        }
        AiCreativeMath.estimateForegroundBlurFusionInPlace(bfPixels, bfAlpha, bw, bh)
        val unmixedEdge = bfPixels[9 * bw + 20]
        val unmixedR = (unmixedEdge ushr 16) and 0xFF
        val unmixedG = (unmixedEdge ushr 8) and 0xFF
        assertTrue("Blur-Fusion must recover red foreground ($unmixedR) and erase green spill ($unmixedG)", unmixedR > 180 && unmixedG < 80)
        assertEquals("Opaque interior pixel must remain bit-exact", fgColor, bfPixels[20 * bw + 20])

        // 3. EdgeSAM unpadded stability + EDT Pole-of-Inaccessibility on C-shaped crescent object
        val maskSize = 16
        val flatLogits = FloatArray(2 * maskSize * maskSize)
        for (i in 0 until maskSize * maskSize) {
            flatLogits[i] = if (i < 64) 3.0f else -3.0f // Mask 0: rock-solid stability = 1.0
            flatLogits[maskSize * maskSize + i] = if (i < 64) 0.2f else -3.0f // Mask 1: fragile logits in (-1..+1), stability = 0.0
        }
        val stab = SubjectHighlightMaskEngine.computeUnpaddedSamStabilityScores(flatLogits, floatArrayOf(0.5f, 0.9f), 2, maskSize)
        assertTrue("Rock-solid unpadded mask 0 (${stab[0]}) must outrank fragile mask 1 (${stab[1]})", stab[0] > stab[1] + 0.5f)

        val cMask = FloatArray(32 * 32)
        for (y in 4..27) for (x in 4..27) {
            if (x <= 11 || y <= 9 || y >= 22) cMask[y * 32 + x] = 1f // C-shape (center (16,16) is EMPTY!)
        }
        val peak = SubjectHighlightMaskEngine.findFarthestInteriorMaskPoint(cMask, 32, 32)
        assertNotNull("EDT pole-of-inaccessibility must find interior core on C-shape", peak)
        val pxIdx = ((peak!!.first * 32).toInt().coerceIn(0, 31))
        val pyIdx = ((peak.second * 32).toInt().coerceIn(0, 31))
        assertTrue("EDT peak must land strictly INSIDE the C-shape foreground (not empty center!)", cMask[pyIdx * 32 + pxIdx] >= 0.9f)

        // 4. 3D OLS Plane-Fitting + Convex Nose-Dome Anti-Spoofing
        val dmW = 48; val dmH = 48
        val faceBox = PersonMemoryEngine.FaceBox(0.30f, 0.25f, 0.70f, 0.65f)
        // 4a. Slanted flat storefront billboard (steep linear ramp across face & wall -> high raw stdDev!)
        val slantedPoster = FloatArray(dmW * dmH) { idx ->
            val x = idx % dmW; val y = idx / dmW
            0.35f + 0.008f * x + 0.004f * y
        }
        val slantedMetrics = DepthSubjectScorer.measureFaceFlatness(slantedPoster, dmW, dmH, faceBox)
        assertNotNull(slantedMetrics)
        assertTrue("Slanted flat storefront poster must be caught by 3D OLS plane fit: $slantedMetrics", slantedMetrics!!.isLikelyFlatPrintedPlane)

        // 4b. Flat handheld phone screen held far forward of background wall (large depthJump, zero nose dome!)
        val handheldPhone = FloatArray(dmW * dmH) { idx ->
            val x = idx % dmW; val y = idx / dmW
            if (x in 12..35 && y in 10..33) 0.78f else 0.22f
        }
        val phoneMetrics = DepthSubjectScorer.measureFaceFlatness(handheldPhone, dmW, dmH, faceBox)
        assertNotNull(phoneMetrics)
        assertTrue("Flat handheld phone screen with zero nose-dome relief must be caught: $phoneMetrics", phoneMetrics!!.isLikelyFlatPrintedPlane)

        // 4c. Real 3D convex human head protruding from wall with nose-dome relief!
        val real3dHead = FloatArray(dmW * dmH) { idx ->
            val x = idx % dmW; val y = idx / dmW
            val dx = (x - 24f) / 10f; val dy = (y - 21f) / 10f
            val r2 = dx * dx + dy * dy
            if (r2 <= 1.2f) 0.65f + 0.14f * (1f - r2 / 1.2f) else 0.25f
        }
        val realMetrics = DepthSubjectScorer.measureFaceFlatness(real3dHead, dmW, dmH, faceBox)
        assertNotNull(realMetrics)
        assertFalse("Real 3D convex human head must NEVER be flagged as flat plane: $realMetrics", realMetrics!!.isLikelyFlatPrintedPlane)
        assertFalse("Real 3D convex human head must NEVER be flagged as wall-flush: $realMetrics", realMetrics.isFlushOrRecessedInWall)
    }

    @Test
    fun v238AdversarialHardeningRegressionSuite() {
        // 1. Non-greedy 1-word negation regex: "cat -dog sunset" keeps "cat sunset" & negates ONLY "dog"!
        val parsedNeg = SemanticEmbeddingCodec.parsePersonAndSceneQuery("cat -dog sunset", emptyList())
        assertEquals("cat sunset", parsedNeg.remainingSceneQuery)
        assertEquals(listOf("dog"), parsedNeg.negatedSceneTerms)

        // 2. Dutch query detector must NOT trigger on English homographs ("river bank", "auto race")
        assertFalse(
            "English 'river bank' must NOT trigger Dutch translation",
            SemanticEmbeddingCodec.hasDutchQueryTerms("river bank")
        )
        assertFalse(
            "English 'auto show' must NOT trigger Dutch translation",
            SemanticEmbeddingCodec.hasDutchQueryTerms("auto show")
        )
        assertTrue(
            "Real Dutch 'hond op het strand' must trigger Dutch translation",
            SemanticEmbeddingCodec.hasDutchQueryTerms("hond op het strand")
        )

        // 3. DepthFlatnessMetrics Clause 3 gated on minBoxDimPx >= 18: tiny distant real face (10x10px)
        //    protruding from background wall must NOT be misflagged as a handheld flat phone screen!
        val tinyDmW = 100; val tinyDmH = 100
        val tinyFaceBox = PersonMemoryEngine.FaceBox(0.45f, 0.45f, 0.55f, 0.55f) // 10x10 px (< 18)
        val tinyDistantReal = FloatArray(tinyDmW * tinyDmH) { idx ->
            val x = idx % tinyDmW; val y = idx / tinyDmW
            if (x in 45 until 55 && y in 45 until 55) 0.72f else 0.25f
        }
        val tinyMetrics = DepthSubjectScorer.measureFaceFlatness(tinyDistantReal, tinyDmW, tinyDmH, tinyFaceBox)
        assertNotNull(tinyMetrics)
        assertEquals(10, tinyMetrics!!.minBoxDimPx)
        assertFalse("Tiny 10x10px protruding real distant head must NOT be misflagged as flat phone: $tinyMetrics", tinyMetrics.isLikelyFlatPrintedPlane)

        // 4. Pet bunny with YOLO cat mis-label + generic ML Kit "Pet" must NEVER be hijacked as CAT!
        val rabbitProbs = FloatArray(1000)
        rabbitProbs[330] = 0.55f // wood rabbit (ImageNet 330)
        rabbitProbs[281] = 0.08f // tabby cat spillover (would previously trigger both YOLO rescue & cat disambiguator!)
        val rabbitAnalysis = AnimalTaxonomy.analyze(rabbitProbs)
        val rabbitResult = PetRecognitionEngine.detectDomesticPet(
            probs = rabbitProbs,
            analysis = rabbitAnalysis,
            mlKitLabels = listOf("Pet" to 0.88f, "Rabbit" to 0.72f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.90f
        )
        assertNotNull("Pet rabbit must still be detected", rabbitResult)
        assertEquals(
            "Pet bunny must NEVER be hijacked as CAT by YOLO + generic ML Kit 'Pet' label!",
            PetRecognitionEngine.PetSpecies.RABBIT,
            rabbitResult!!.species
        )

        // 5. Lying pet horizontal coat partitioning: wide cropAspectRatio=2.2f on square 32x32 pixels
        //    must partition left-vs-right along horizontal axis (separating bicolor head/body cleanly!)
        val sw = 32; val sh = 32
        val leftWhiteRightBlack = IntArray(sw * sh) { idx ->
            val x = idx % sw
            if (x < sw / 2) (0xFF shl 24) or (245 shl 16) or (245 shl 8) or 245
            else (0xFF shl 24) or (15 shl 16) or (15 shl 8) or 15
        }
        val allBlack = IntArray(sw * sh) { (0xFF shl 24) or (15 shl 16) or (15 shl 8) or 15 }
        val fullMask = FloatArray(sw * sh) { 1f }
        val descWideBicolor = PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(
            argbPixels = leftWhiteRightBlack,
            width = sw,
            height = sh,
            foregroundMask = fullMask,
            maskWidth = sw,
            maskHeight = sh,
            cropAspectRatio = 2.2f
        )
        val descWideBlack = PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(
            argbPixels = allBlack,
            width = sw,
            height = sh,
            foregroundMask = fullMask,
            maskWidth = sw,
            maskHeight = sh,
            cropAspectRatio = 2.2f
        )
        val wideCos = FaceClusteringEngine.cosineSimilarity(descWideBicolor, descWideBlack)
        assertTrue("Horizontal-axis spatial descriptor must clearly separate bicolor lying pet from solid black ($wideCos)", wideCos < 0.75f)

        // 6. RMBG output normalization must still normalize uncalibrated logits [-5..+5] into [0..1]
        val rawLogits = floatArrayOf(-5f, -1f, 0f, 1f, 5f)
        assertTrue(com.luminagallery.drive.data.repository.ai.StudioMattingMath.normalizeRmbgOutputInPlace(rawLogits))
        assertEquals(0.0f, rawLogits[0], 1e-4f)
        assertEquals(0.5f, rawLogits[2], 1e-4f)
        assertEquals(1.0f, rawLogits[4], 1e-4f)

        // 7. Compact GuidedRgbCoefficients accurately snaps coarse depth onto sharp high-res RGB edge
        //    without allocating any full-res float depth array!
        val gw = 64; val gh = 64
        val rgbEdge = IntArray(gw * gh) { idx ->
            val x = idx % gw
            if (x < 32) (0xFF shl 24) or (230 shl 16) or (40 shl 8) or 40
            else (0xFF shl 24) or (30 shl 16) or (40 shl 8) or 220
        }
        val coarseDepth = FloatArray(16 * 16) { idx -> if (idx % 16 < 8) 0.90f else 0.10f }
        val coeffs = AiCreativeMath.computeGuidedFilterCoefficientsForLowResMap(
            rgbPixels = rgbEdge,
            width = gw,
            height = gh,
            lowResMap = coarseDepth,
            lowResWidth = 16,
            lowResHeight = 16,
            radius = 6,
            eps = 0.002f,
            maxGuideDim = 32
        )
        assertNotNull(coeffs)
        val leftDepth = coeffs!!.sampleAtPixel(rgbEdge[32 * gw + 10], 10f / 63f, 32f / 63f)
        val rightDepth = coeffs.sampleAtPixel(rgbEdge[32 * gw + 54], 54f / 63f, 32f / 63f)
        assertTrue("Guided depth coefficients must preserve crisp near foreground ($leftDepth) vs far background ($rightDepth)",
            leftDepth > 0.80f && rightDepth < 0.20f)

        // 8. Held-pet guard in SubjectVerificationJury must veto a plush toy held in a person's arms!
        val tightToy = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.03f }.apply {
            this[SubjectVerificationJury.PetConcept.TOY_OR_STATUE.ordinal] = 0.165f
            this[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.095f
        }
        val wideHumanHoldingToy = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.03f }.apply {
            this[SubjectVerificationJury.PetConcept.PERSON.ordinal] = 0.175f
            this[SubjectVerificationJury.PetConcept.TOY_OR_STATUE.ordinal] = 0.130f
            this[SubjectVerificationJury.PetConcept.DOG.ordinal] = 0.075f
        }
        val heldToyVerdict = SubjectVerificationJury.judgePet(
            tightScores = tightToy,
            wideScores = wideHumanHoldingToy,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertTrue("Held plush toy in human's arms must be rejected (never excused by held-pet guard!): $heldToyVerdict", heldToyVerdict.reject)

        // 9. CSLS hubness in findGlobalGraphConsolidationGroups includes (Named, Named) pairs symmetrically
        //    so a Named cluster is NOT falsely penalized as a hub when absorbing its own unnamed split!
        val rng = java.util.Random(2380L)
        fun uVec(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        fun mixCos(a: FloatArray, b: FloatArray, c: Float): FloatArray {
            val d = FaceClusteringEngine.cosineSimilarity(a, b)
            val orth = FaceClusteringEngine.l2Normalize(FloatArray(512) { b[it] - d * a[it] })
            val s = kotlin.math.sqrt((1f - c * c).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { a[it] * c + orth[it] * s })
        }
        val n1Base = uVec()
        val n1Split = mixCos(n1Base, uVec(), 0.72f)
        val pool = mutableListOf(
            FaceClusteringEngine.ClusterCandidate("N1", n1Base, sampleCount = 15, isNamed = true, photoIds = setOf("p_n1"), exemplarEmbeddings = listOf(n1Base)),
            FaceClusteringEngine.ClusterCandidate("U1", n1Split, sampleCount = 3, isNamed = false, photoIds = setOf("p_u1"), exemplarEmbeddings = listOf(n1Split))
        )
        // Add 10 unrelated Named clusters (previously masked out of CSLS for Named nodes!)
        for (i in 0 until 10) {
            val v = uVec()
            pool.add(FaceClusteringEngine.ClusterCandidate("OTHER_$i", v, sampleCount = 8, isNamed = true, photoIds = setOf("p_o_$i"), exemplarEmbeddings = listOf(v)))
        }
        val merged = FaceClusteringEngine.findGlobalGraphConsolidationGroups(pool)
        assertTrue("Named cluster N1 must cleanly absorb its unnamed split U1 even among 10 Named peers: $merged",
            merged.any { it.targetPersonId == "N1" && "U1" in it.sourcePersonIds })
    }

    @Test
    fun guineaPigTaxonomy_rabbitCoexistence_and_petJurySpeciesCorrection() {
        fun probsOf(vararg pairs: Pair<Int, Float>): FloatArray = FloatArray(1000).apply {
            for ((idx, v) in pairs) this[idx] = v
        }

        // 1. Guinea pig (338) gets dedicated "Guinea Pig" label & Dutch "cavia" search tokens
        assertEquals("Guinea Pig", PetRecognitionEngine.PetSpecies.GUINEA_PIG.displayLabel)
        val gpProbs = probsOf(338 to 0.78f)
        val gpDet = PetRecognitionEngine.detectDomesticPet(
            probs = gpProbs,
            analysis = AnimalTaxonomy.analyze(gpProbs),
            mlKitLabels = listOf("Pet" to 0.65f),
            isLocalizedCrop = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.GUINEA_PIG, gpDet?.species)

        val gpDisplayLabels = SmartObjectVocabulary.normalizeImageNetLabel("guinea pig")
        val gpTokens = SmartObjectVocabulary.buildSearchTokens(gpDisplayLabels)
        assertTrue("Guinea Pig display tag expected: $gpDisplayLabels", "Guinea Pig" in gpDisplayLabels)
        assertTrue("Dutch cavia synonym must match Guinea Pig", SmartObjectVocabulary.tokensMatch(gpTokens, "cavia"))

        // 2. Rabbit standing beside guinea pigs (moderate 0.14 rodent tail mass) STILL detected as RABBIT
        val rabbitBesideCaviaProbs = probsOf(330 to 0.54f, 332 to 0.14f, 338 to 0.14f)
        val rabbitDet = PetRecognitionEngine.detectDomesticPet(
            probs = rabbitBesideCaviaProbs,
            analysis = AnimalTaxonomy.analyze(rabbitBesideCaviaProbs),
            mlKitLabels = listOf("Mammal" to 0.75f, "Fur" to 0.70f),
            isLocalizedCrop = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.RABBIT, rabbitDet?.species)

        // Portrait candidate regions include a center-frame box even when YOLO already found 2 other pets
        val portraitRegions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 1000,
            imageHeight = 1500,
            mlKitObjectBoxes = emptyList(),
            wholeAnimal = AnimalTaxonomy.analyze(probsOf(330 to 0.25f, 338 to 0.45f)),
            semanticAnimalBoxes = listOf(
                PersonMemoryEngine.FaceBox(0.02f, 0.55f, 0.38f, 0.72f),
                PersonMemoryEngine.FaceBox(0.55f, 0.56f, 0.76f, 0.68f)
            )
        )
        assertTrue(
            "Portrait non-COCO scene must propose a center region covering a center-frame rabbit: $portraitRegions",
            portraitRegions.any { r -> r.box.left <= 0.20f && r.box.right >= 0.80f && r.box.top <= 0.20f && r.box.bottom >= 0.70f }
        )

        // 3. Overlapping Guinea Pig + Rabbit boxes on the exact same animals collapse to 1 detection
        val gpBox = PersonMemoryEngine.FaceBox(0.05f, 0.35f, 0.72f, 0.58f)
        val overlappingRabbitBox = PersonMemoryEngine.FaceBox(0.04f, 0.34f, 0.74f, 0.60f)
        val deduped = PetRecognitionEngine.deduplicatePetDetections(
            items = listOf(
                Triple(PetRecognitionEngine.PetSpecies.GUINEA_PIG, gpBox, 0.92f),
                Triple(PetRecognitionEngine.PetSpecies.RABBIT, overlappingRabbitBox, 0.76f)
            ),
            boxOf = { it.second },
            speciesOf = { it.first },
            scoreOf = { it.third }
        )
        assertEquals("Overlapping Guinea Pig + Rabbit on same animal must collapse to 1", 1, deduped.size)
        assertEquals(PetRecognitionEngine.PetSpecies.GUINEA_PIG, deduped.first().first)

        // 4. PetJury corrects Guinea Pig mislabeled as Rabbit/Dog AND dark/cluttered Cat mislabeled as Dog
        fun petVec(vararg overrides: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray =
            FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.02f }.apply {
                for ((c, v) in overrides) this[c.ordinal] = v
            }

        val gpAsRabbitVerdict = SubjectVerificationJury.judgePet(
            tightScores = petVec(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.145f,
                SubjectVerificationJury.PetConcept.RABBIT to 0.105f
            ),
            wideScores = petVec(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.140f,
                SubjectVerificationJury.PetConcept.RABBIT to 0.100f
            ),
            claimed = SubjectVerificationJury.PetConcept.RABBIT,
            temperature = 112.8f
        )
        assertFalse(gpAsRabbitVerdict.reject)
        assertEquals(
            PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.RABBIT, gpAsRabbitVerdict)
        )

        val clutteredCatAsDogVerdict = SubjectVerificationJury.judgePet(
            tightScores = petVec(
                SubjectVerificationJury.PetConcept.CAT to 0.118f,
                SubjectVerificationJury.PetConcept.DOG to 0.088f,
                SubjectVerificationJury.PetConcept.PERSON to 0.115f
            ),
            wideScores = petVec(
                SubjectVerificationJury.PetConcept.CAT to 0.095f,
                SubjectVerificationJury.PetConcept.DOG to 0.072f,
                SubjectVerificationJury.PetConcept.PERSON to 0.125f
            ),
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertFalse("Cat beside human must stay accepted: $clutteredCatAsDogVerdict", clutteredCatAsDogVerdict.reject)
        assertEquals(
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.DOG, clutteredCatAsDogVerdict)
        )
    }

    @Test
    fun crossSpeciesPetRelinkAndCombine_allowsLinkingDogDetectedCatToRightCatWhileBlockingHumans() {
        val rng = java.util.Random(4242L)
        val sharedVisual = FaceClusteringEngine.l2Normalize(FloatArray(384) { rng.nextGaussian().toFloat() })
        val sharedCoat = FaceClusteringEngine.l2Normalize(FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { rng.nextGaussian().toFloat() })
        val sharedSpatial = FaceClusteringEngine.l2Normalize(FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { rng.nextGaussian().toFloat() })

        val dogProbs = FloatArray(1000).apply { this[160] = 0.85f }
        val catProbs = FloatArray(1000).apply { this[281] = 0.85f }
        val mislabeledCatAsDogEmb = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetRecognitionEngine.PetSpecies.DOG,
            probs = dogProbs,
            coatDescriptor = sharedCoat,
            spatialDescriptor = sharedSpatial,
            visualEmbedding = sharedVisual
        )
        val trueCatEmb = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetRecognitionEngine.PetSpecies.CAT,
            probs = catProbs,
            coatDescriptor = sharedCoat,
            spatialDescriptor = sharedSpatial,
            visualEmbedding = sharedVisual
        )
        val humanEmb = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })

        val trueCatCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_milo",
            centroid = trueCatEmb,
            sampleCount = 12,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT
        )
        val humanCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "human_alex",
            centroid = humanEmb,
            sampleCount = 20,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_HUMAN
        )

        // Reassign target ranking MUST include trueCatCluster with high visual similarity and exclude humans!
        val reassignTargets = FaceClusteringEngine.rankReassignTargetsForFaces(
            faceEmbeddings = listOf(mislabeledCatAsDogEmb),
            targetEntityKind = PersonClusterEntity.KIND_PET_DOG,
            otherClusters = listOf(trueCatCluster, humanCluster)
        )
        assertEquals(1, reassignTargets.size)
        assertEquals("cat_milo", reassignTargets.first().first)
        assertTrue("Cross-species pet visual similarity should be high (>0.85): ${reassignTargets.first().second}", reassignTargets.first().second > 0.85f)

        // Combine ranking MUST also include trueCatCluster and exclude humans!
        val mislabeledCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "dog_wrong",
            centroid = mislabeledCatAsDogEmb,
            sampleCount = 1,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_PET_DOG
        )
        val combineTargets = FaceClusteringEngine.rankCombineCandidates(
            target = mislabeledCluster,
            otherClusters = listOf(trueCatCluster, humanCluster)
        )
        assertEquals(1, combineTargets.size)
        assertEquals("cat_milo", combineTargets.first().personId)
        assertTrue(combineTargets.first().visualSimilarity > 0.85f)
    }

    @Test
    fun unclearBlurryMirrorFaces_enterAttachOnlyModeAndOnlyAttachToConfidentExistingPeople() {
        // 1. Heavily blurred dark mirror reflection (WhatsApp photo) -> attach-only = true!
        assertTrue(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 42f,
                faceHeightPx = 48f,
                imageWidthPx = 900f,
                sharpnessScore = 8.4f,
                contrastScore = 18f,
                edgeAcuityScore = 19f,
                minAxisEdgeAcuity = 9f,
                maxAxisEdgeAcuity = 19f,
                meanLuma = 48f,
                rawFeatureNorm = 16.8f,
                isFlagshipR50OrR100 = true,
                isFlagshipR100 = true,
                scrfdConfidence = 0.62f,
                hasClassification = false,
                isMessengerMedia = true
            )
        )
        // 2. Crisp normal indoor portrait -> attach-only = false!
        assertFalse(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 140f,
                faceHeightPx = 160f,
                imageWidthPx = 1280f,
                sharpnessScore = 18.5f,
                contrastScore = 44f,
                edgeAcuityScore = 42f,
                minAxisEdgeAcuity = 26f,
                maxAxisEdgeAcuity = 38f,
                meanLuma = 122f,
                rawFeatureNorm = 23.4f,
                isFlagshipR50OrR100 = true,
                isFlagshipR100 = true,
                scrfdConfidence = 0.88f,
                hasClassification = true,
                isMessengerMedia = false
            )
        )

        // 3. Blurry attach-only face matches an established existing person at high similarity (>= 0.52),
        //    but does NOT attach at borderline similarity (0.47) or to a 1-photo unnamed cluster!
        val rng = java.util.Random(777L)
        val base = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val orth = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() }.let { v ->
            val d = FaceClusteringEngine.cosineSimilarity(v, base)
            FloatArray(512) { i -> v[i] - d * base[i] }
        })
        fun atCos(c: Float): FloatArray {
            val s = kotlin.math.sqrt((1f - c * c).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { base[it] * c + orth[it] * s })
        }

        val namedPerson = FaceClusteringEngine.ClusterCandidate("p_existing", base, sampleCount = 5, isNamed = true)
        val singletonUnnamed = FaceClusteringEngine.ClusterCandidate("p_single", base, sampleCount = 1, isNamed = false)

        val strongMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = atCos(0.58f),
            candidates = listOf(namedPerson),
            isUnclearBlurryOnly = true
        )
        assertEquals("p_existing", strongMatch?.personId)

        val weakMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = atCos(0.47f),
            candidates = listOf(namedPerson),
            isUnclearBlurryOnly = true
        )
        assertNull("Borderline blurry face must NOT attach when unsure", weakMatch)

        val singleUnnamedMatch = FaceClusteringEngine.findBestMatchingCluster(
            embedding = atCos(0.65f),
            candidates = listOf(singletonUnnamed),
            isUnclearBlurryOnly = true
        )
        assertNull("Blurry face must NOT attach to a 1-photo unnamed cluster", singleUnnamedMatch)
    }

    @Test
    fun manualMergeConfirmation_suppressesRedundantUncertainAuditWhileCatchingSystemAutoOutliers() {
        val rng = java.util.Random(9001L)
        fun uVec(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        fun mix(a: FloatArray, b: FloatArray, c: Float): FloatArray {
            val d = FaceClusteringEngine.cosineSimilarity(a, b)
            val o = FaceClusteringEngine.l2Normalize(FloatArray(512) { b[it] - d * a[it] })
            val s = kotlin.math.sqrt((1f - c * c).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { a[it] * c + o[it] * s })
        }

        val adultCore = uVec()
        val glassesSubCluster = mix(adultCore, uVec(), 0.36f) // Distinct enough that unconfirmed merge would look like outlier!
        val straySystemOutlier = uVec() // Unrelated face auto-added by the system later

        val targetBefore = (0 until 8).map { i ->
            FaceClusteringEngine.ClusterMemberFace(
                faceId = "t_$i",
                itemId = "it_t_$i",
                embedding = mix(adultCore, uVec(), 0.85f),
                qualityScore = 0.8f
            )
        }
        val sourceBefore = (0 until 2).map { i ->
            FaceClusteringEngine.ClusterMemberFace(
                faceId = "s_$i",
                itemId = "it_s_$i",
                embedding = mix(glassesSubCluster, uVec(), 0.88f),
                qualityScore = 0.75f
            )
        }

        val confirmedIds = FaceClusteringEngine.selectUserConfirmedFaceIdsForManualMerge(targetBefore) +
            FaceClusteringEngine.selectUserConfirmedFaceIdsForManualMerge(sourceBefore)
        assertTrue(sourceBefore.all { it.faceId in confirmedIds })
        assertTrue(targetBefore.all { it.faceId in confirmedIds })

        // Right after manual merge: ZERO uncertain prompts about the faces the user just combined!
        val mergedConfirmed = (targetBefore + sourceBefore).map { it.copy(isUserConfirmed = it.faceId in confirmedIds) }
        val auditRightAfterMerge = FaceClusteringEngine.findUncertainFacesInCluster(mergedConfirmed)
        assertTrue("Manually combined faces must NOT immediately trigger uncertain audit: $auditRightAfterMerge", auditRightAfterMerge.isEmpty())

        // Later: a new auto-scanned photo matching the confirmed glasses sub-cluster stays protected,
        // while an unrelated system-auto-merged stray face IS caught by the uncertain audit!
        val newMatchingGlassesFace = FaceClusteringEngine.ClusterMemberFace(
            faceId = "auto_glasses_match",
            itemId = "it_auto_glasses",
            embedding = mix(glassesSubCluster, uVec(), 0.86f),
            qualityScore = 0.72f,
            isUserConfirmed = false
        )
        val systemStrayFace = FaceClusteringEngine.ClusterMemberFace(
            faceId = "auto_stray",
            itemId = "it_auto_stray",
            embedding = straySystemOutlier,
            qualityScore = 0.65f,
            isUserConfirmed = false
        )
        val auditLater = FaceClusteringEngine.findUncertainFacesInCluster(mergedConfirmed + newMatchingGlassesFace + systemStrayFace)
        assertEquals(listOf("auto_stray"), auditLater.map { it.faceId })
    }

    @Test
    fun petHighlightMask_rejectsHollowDarkFurPatchSlicingThroughWhiteCatFace() {
        val w = 64
        val h = 64
        val target = PersonMemoryEngine.FaceBox(0.15f, 0.15f, 0.85f, 0.85f)

        // Hollow U-shaped dark fur shell around an empty center core -> rejected cleanly!
        val hollow = FloatArray(w * h)
        for (y in 10 until 54) {
            for (x in 10 until 54) {
                val inCenter = x in 20 until 44 && y in 20 until 54
                if (!inCenter && (x < 18 || x >= 46 || y < 18)) {
                    hollow[y * w + x] = 0.95f
                }
            }
        }
        assertFalse(
            "Hollow fur-patch mask missing the cat's center face must be rejected",
            SubjectMaskMath.isCleanPetHighlightMask(hollow, w, h, target)
        )

        // Solid well-centered pet silhouette -> accepted cleanly!
        val solid = FloatArray(w * h)
        for (y in 12 until 52) {
            for (x in 12 until 52) {
                solid[y * w + x] = 0.95f
            }
        }
        assertTrue(
            "Solid centered pet silhouette must pass",
            SubjectMaskMath.isCleanPetHighlightMask(solid, w, h, target)
        )
    }

    private fun arcFaceUnitVec(c0: Float, c1: Float = 0f, c2: Float = 0f, c3: Float = 0f): FloatArray {
        val v = FloatArray(FaceClusteringEngine.ARCFACE_EMBEDDING_DIM)
        v[0] = c0
        v[1] = c1
        v[2] = c2
        v[3] = c3
        return FaceClusteringEngine.l2Normalize(v)
    }

    @Test
    fun siglip2ZeroShotAgeBand_detectsBabiesToddlersPreschoolersAndProtectsAdults() {
        // 1. Baby / young toddler with NO ML Kit "Baby" label (only generic "Person"/"Smile") -> INFANT_OR_TODDLER
        val babyScores = floatArrayOf(0.140f, 0.115f, 0.085f, 0.060f)
        val babyAssessment = SubjectVerificationJury.judgeFaceAge(babyScores, temperature = 112.8f)!!
        assertTrue("Baby prob should dominate: $babyAssessment", babyAssessment.infantProb >= 0.80f)
        assertEquals(
            FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            FaceClusteringEngine.classifyFaceAgeBand(
                cropMlLabels = listOf("Person" to 0.92f, "Smile" to 0.85f),
                siglipAge = babyAssessment
            )
        )

        // 2. Toddler / preschooler (peuter/kleuter) where ML Kit outputs ZERO child labels -> YOUNG_CHILD!
        val peuterScores = floatArrayOf(0.100f, 0.132f, 0.118f, 0.070f)
        val peuterAssessment = SubjectVerificationJury.judgeFaceAge(peuterScores, temperature = 112.8f)!!
        assertTrue("Early childhood + child mass must dominate: $peuterAssessment", peuterAssessment.totalYouthProb >= 0.90f)
        assertEquals(
            FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            FaceClusteringEngine.classifyFaceAgeBand(
                cropMlLabels = listOf("Person" to 0.91f, "Hair" to 0.82f, "Smile" to 0.78f),
                siglipAge = peuterAssessment
            )
        )

        // 3. Clean-shaven parent in photo with off-frame crib/baby -> SigLIP 2 adult verdict protects as STANDARD!
        val adultScores = floatArrayOf(0.060f, 0.072f, 0.085f, 0.135f)
        val adultAssessment = SubjectVerificationJury.judgeFaceAge(adultScores, temperature = 112.8f)!!
        assertTrue("Adult prob should dominate: $adultAssessment", adultAssessment.adultProb >= 0.90f)
        assertEquals(
            FaceClusteringEngine.FaceAgeBand.STANDARD,
            FaceClusteringEngine.classifyFaceAgeBand(
                cropMlLabels = listOf("Person" to 0.93f, "Smile" to 0.80f),
                wholePhotoMlLabels = listOf("Baby" to 0.84f),
                detectedFacesInPhoto = 1,
                siglipAge = adultAssessment
            )
        )

        // 4. Conservative avatar upgrade pass upgrades clear toddler/preschooler clusters, never adults or mixed!
        assertEquals(
            FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            SubjectVerificationJury.classifyAvatarAgeBandForUpgrade(listOf(peuterAssessment, peuterAssessment))
        )
        assertEquals(
            FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            SubjectVerificationJury.classifyAvatarAgeBandForUpgrade(listOf(babyAssessment, babyAssessment))
        )
        assertNull(
            "Any adult crop must veto conservative youth upgrade",
            SubjectVerificationJury.classifyAvatarAgeBandForUpgrade(listOf(peuterAssessment, adultAssessment))
        )
    }

    @Test
    fun youthInnerFaceTta_zoomsInInsteadOfOutToStripHairAndBangs() {
        val (youthScale, youthWeight) = FaceClusteringEngine.secondaryTtaScaleFor(innerFaceFocus = true)
        val (adultScale, adultWeight) = FaceClusteringEngine.secondaryTtaScaleFor(innerFaceFocus = false)
        assertTrue("Youth TTA must zoom IN (> 1.0) instead of zooming out: $youthScale", youthScale > 1.05f)
        assertTrue("Youth inner-face weight should be substantial: $youthWeight", youthWeight >= 0.80f)
        assertTrue("Adult fallback TTA keeps wider 0.94 scale", adultScale < 1.0f && adultWeight == 0.65f)

        // Verify canonical 112x112 destination coordinates at youth inner-face scale keep eyes/nose/mouth
        // safely inside frame while expanding inter-ocular distance to push hair/bangs/pigtails outside!
        val pairs = FaceClusteringEngine.buildCanonicalAlignmentPointPairs(
            eyeA = FaceClusteringEngine.Point2D(100f, 100f),
            eyeB = FaceClusteringEngine.Point2D(160f, 100f),
            nose = FaceClusteringEngine.Point2D(130f, 130f),
            mouthLeft = FaceClusteringEngine.Point2D(108f, 160f),
            mouthRight = FaceClusteringEngine.Point2D(152f, 160f),
            mouthBottom = null,
            templateScaleFactor = youthScale
        )!!
        val leftEyeDst = pairs.dstPoints[0]
        val rightEyeDst = pairs.dstPoints[1]
        val mouthLeftDst = pairs.dstPoints[3]
        val youthIod = rightEyeDst.x - leftEyeDst.x
        val baseIod = FaceClusteringEngine.CANONICAL_112_RIGHT_EYE.x - FaceClusteringEngine.CANONICAL_112_LEFT_EYE.x
        assertTrue("Inner-face zoom must widen IOD ($youthIod > $baseIod)", youthIod > baseIod * 1.07f)
        assertTrue("Mouth must stay comfortably inside 112px crop (${mouthLeftDst.y})", mouthLeftDst.y < 100f)
        assertTrue("Eyes stay cleanly inside horizontal margins (${leftEyeDst.x}..${rightEyeDst.x})", leftEyeDst.x > 30f && rightEyeDst.x < 82f)
    }

    @Test
    fun youthHairTwinProtection_blocksDaycareBurstContextAndPrototypeSneakMerges() {
        val minMs = 60L * 1000L
        val t0 = 1_750_000_000_000L
        val kidAVec = arcFaceUnitVec(1f, 0f, 0f, 0f)
        // Hair-twin Kid B at 0.48 raw cosine (previously boosted +0.070 -> 0.55 >= 0.54 and falsely merged!)
        val hairTwinKidBVec = arcFaceUnitVec(0.48f, 0.8772685f, 0f, 0f)

        val kidACluster = FaceClusteringEngine.ClusterCandidate(
            personId = "kid_a",
            centroid = kidAVec,
            sampleCount = 4,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0 + 5 * minMs,
            companionAdultCounts = mapOf("mom" to 4, "dad" to 3),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = t0 + 2 * minMs,
                    albumId = "DCIM/Camera",
                    city = "Utrecht"
                )
            )
        )
        val daycareBurstCtx = FaceClusteringEngine.PhotoMatchContext(
            photoEpochMs = t0 + 4 * minMs,
            albumId = "DCIM/Camera",
            city = "Utrecht",
            coOccurringAdultIds = setOf("mom", "dad")
        )

        // 1. Hair-twin at 0.48 raw gets ZERO context bonus (< 0.50 floor) and does NOT merge into Kid A!
        val bonusAt048 = FaceClusteringEngine.computeContextSimilarityBonus(
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            context = daycareBurstCtx,
            candidate = kidACluster,
            rawVisualSimilarity = 0.48f,
            embeddingDim = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM
        )
        assertEquals(0f, bonusAt048, 1e-4f)
        assertNull(
            "Hair-twin Kid B (0.48 raw) at same outing/parents must NEVER merge into Kid A",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = hairTwinKidBVec,
                candidates = listOf(kidACluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                photoEpochMs = t0 + 4 * minMs,
                context = daycareBurstCtx
            )
        )

        // 2. Raw-visual ambiguity guard for YOUNG_CHILD: Kid A (raw 0.57 + context -> eff 0.612) vs
        //    Kid B (raw 0.56, no context) has only 0.01 raw gap (< 0.068) -> BLOCKED!
        val kidBCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "kid_b",
            centroid = arcFaceUnitVec(0f, 1f, 0f, 0f),
            sampleCount = 4,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0 - 10 * 24 * 60 * minMs,
            maxPhotoEpochMs = t0 - 9 * 24 * 60 * minMs
        )
        val ambiguousChildFace = arcFaceUnitVec(0.57f, 0.56f, 0.6012487f, 0f)
        assertNull(
            "Context bonus must NOT manufacture an ambiguity margin to steal Kid B into Kid A",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = ambiguousChildFace,
                candidates = listOf(kidACluster, kidBCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                photoEpochMs = t0 + 4 * minMs,
                context = daycareBurstCtx
            )
        )

        // 3. A single misclassified STANDARD sub-prototype inside an established YOUNG_CHILD cluster
        //    must NOT let another misclassified-STANDARD hair-twin sneak in at the 0.46 adult bar!
        val poisonedChildCluster = kidACluster.copy(
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(kidAVec, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t0, t0, 3),
                FaceClusteringEngine.FacePrototype(kidAVec, FaceClusteringEngine.FaceAgeBand.STANDARD, t0, t0, 1)
            )
        )
        val sneakingHairTwin = arcFaceUnitVec(0.50f, 0.8660254f, 0f, 0f)
        assertNull(
            "Misclassified STANDARD prototype inside YOUNG_CHILD cluster must enforce youth threshold",
            FaceClusteringEngine.findBestMatchingCluster(
                embedding = sneakingHairTwin,
                candidates = listOf(poisonedChildCluster),
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                photoEpochMs = t0 + 10 * 24 * 60 * minMs
            )
        )
    }

    @Test
    fun youthConsolidationRetroactiveAndBackgroundGuards_preventCrossKidMerging() {
        val dayMs = 24L * 60L * 60L * 1000L
        val t0 = 1_750_000_000_000L
        val vecA = arcFaceUnitVec(1f, 0f, 0f, 0f)
        // Bridge B has ~0.72 cosine to A and ~0.72 cosine to C, while A<->C is 0.44 (hair-twin kids!)
        val vecC = arcFaceUnitVec(0.44f, 0.8979978f, 0f, 0f)
        val vecB = FaceClusteringEngine.l2Normalize(FloatArray(512) { i -> vecA[i] + vecC[i] })

        // 1. Global graph consolidation must NOT transitively merge A-B-C for YOUNG_CHILD when A<->C = 0.44 (< 0.56 crossFloor)!
        val cA = FaceClusteringEngine.ClusterCandidate("ca", vecA, 3, false, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = t0, maxPhotoEpochMs = t0)
        val cB = FaceClusteringEngine.ClusterCandidate("cb", vecB, 2, false, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = t0 + dayMs, maxPhotoEpochMs = t0 + dayMs)
        val cC = FaceClusteringEngine.ClusterCandidate("cc", vecC, 3, false, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, minPhotoEpochMs = t0 + 2 * dayMs, maxPhotoEpochMs = t0 + 2 * dayMs)
        val groups = FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(cA, cB, cC))
        for (g in groups) {
            val allInGroup = setOf(g.targetPersonId) + g.sourcePersonIds
            assertFalse(
                "YOUNG_CHILD complete-linkage crossFloor (0.56) must block transitive A-B-C merge at 0.44",
                "ca" in allInGroup && "cc" in allInGroup
            )
        }

        // 2. Singleton STANDARD cluster must NOT auto-consolidate into an established YOUNG_CHILD cluster!
        val stdSingleton = FaceClusteringEngine.ClusterCandidate("std_1", vecA, 1, false, ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD, minPhotoEpochMs = t0, maxPhotoEpochMs = t0)
        assertTrue(
            "YOUNG_CHILD (multi) <-> STANDARD (singleton) must not auto-consolidate",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(cA, stdSingleton)).isEmpty()
        )

        // 3. Retroactive pulling must NEVER pull INFANT_OR_TODDLER faces and must require raw visual sim for YOUNG_CHILD!
        val namedKidA = cA.copy(isNamed = true, companionAdultCounts = mapOf("mom" to 4, "dad" to 4))
        val tinyInfantSource = FaceClusteringEngine.ClusterCandidate("src_inf", vecA, 1, false, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER)
        val tinyChildSource = FaceClusteringEngine.ClusterCandidate("src_ch", arcFaceUnitVec(0.55f, 0.8351646f, 0f, 0f), 1, false, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD)
        val retroPulls = FaceClusteringEngine.findRetroactiveFacesForAnchor(
            anchor = namedKidA,
            allClusters = listOf(namedKidA, tinyInfantSource, tinyChildSource),
            candidateFaces = listOf(
                FaceClusteringEngine.RetroactiveFaceCandidate(
                    faceId = "f_inf", itemId = "item_inf", sourcePersonId = "src_inf", embedding = vecA,
                    qualityScore = 0.9f, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                    photoEpochMs = t0, cropPath = null, bboxLeft = 0f, bboxTop = 0f, bboxRight = 1f, bboxBottom = 1f,
                    coOccurringAdultIds = setOf("mom", "dad")
                ),
                FaceClusteringEngine.RetroactiveFaceCandidate(
                    faceId = "f_ch", itemId = "item_ch", sourcePersonId = "src_ch",
                    embedding = arcFaceUnitVec(0.55f, 0.8351646f, 0f, 0f),
                    qualityScore = 0.9f, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    photoEpochMs = t0, cropPath = null, bboxLeft = 0f, bboxTop = 0f, bboxRight = 1f, bboxBottom = 1f,
                    coOccurringAdultIds = setOf("mom", "dad")
                )
            )
        )
        assertTrue("Retroactive pulling must block infant faces and 0.55 raw youth faces", retroPulls.isEmpty())

        // 4. Background crowd promotion must enforce 0.60 raw floor for named YOUNG_CHILD (blocking 0.55 playground lookalike)!
        val bgPromos = FaceClusteringEngine.findBackgroundMemoryMatchesForNamedPerson(
            anchor = namedKidA,
            allClusters = listOf(namedKidA),
            sightings = listOf(
                FaceClusteringEngine.BackgroundMemorySighting(
                    bgFaceId = "bg_1",
                    itemId = "playground_1",
                    embedding = arcFaceUnitVec(0.55f, 0.8351646f, 0f, 0f),
                    bboxLeft = 0.1f, bboxTop = 0.1f, bboxRight = 0.3f, bboxBottom = 0.3f,
                    qualityScore = 0.8f,
                    ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    photoEpochMs = t0
                )
            )
        )
        assertTrue("Background playground child at 0.55 raw must NOT be promoted into named YOUNG_CHILD", bgPromos.isEmpty())

        // 5. Same-era YOUNG_CHILD siblings sharing parents at 0.40 must NOT be suggested for merging!
        val sibA = namedKidA.copy(personId = "sib_a", photoIds = setOf("p1", "p2", "p3"))
        val sibB = FaceClusteringEngine.ClusterCandidate(
            personId = "sib_b",
            centroid = arcFaceUnitVec(0.40f, 0.9165151f, 0f, 0f),
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("p4", "p5", "p6"),
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0 + 10 * dayMs,
            maxPhotoEpochMs = t0 + 20 * dayMs,
            companionAdultCounts = mapOf("mom" to 3, "dad" to 3)
        )
        assertTrue(
            "Same-era YOUNG_CHILD siblings at 0.40 cosine must NOT trigger merge suggestion",
            FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(sibA, sibB)).isEmpty()
        )

        // 6. Youth prototype bank filters out a misassigned outlier face before slicing!
        val outlierVec = arcFaceUnitVec(0.10f, 0.9949874f, 0f, 0f)
        val builtProtos = FaceClusteringEngine.buildPrototypeBankFromFaces(
            faces = listOf(
                FaceClusteringEngine.FacePrototypeSeed(vecA, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t0, 0.9f),
                FaceClusteringEngine.FacePrototypeSeed(vecA, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t0 + dayMs, 0.9f),
                FaceClusteringEngine.FacePrototypeSeed(vecA, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t0 + 2 * dayMs, 0.9f),
                FaceClusteringEngine.FacePrototypeSeed(vecA, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t0 + 3 * dayMs, 0.9f),
                FaceClusteringEngine.FacePrototypeSeed(outlierVec, FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD, t0 + 4 * dayMs, 0.9f)
            )
        )
        assertTrue(
            "Outlier hair-twin face must be excluded from youth prototype bank",
            builtProtos.all { FaceClusteringEngine.cosineSimilarity(it.embedding, outlierVec) < 0.35f }
        )
    }

    @Test
    fun hungarianDummyBaselineAndMurtyFixedPoint_preventWeakStrangerHijackForHumansAndPets() {
        // 1. Human Hungarian counterexample:
        //    Face 0 matches Cluster A at 0.85 AND Cluster B at 0.48.
        //    Face 1 (stranger) matches Cluster A at 0.48 only.
        //    Old 0.0 dummy baseline chose (Face0->B, Face1->A) because 0.48+0.48=0.96 > 0.85+0.0!
        //    With minReq-0.01 dummy baseline (~0.45), (Face0->A, Face1->dummy) = 0.85+0.45=1.30 > 0.96!
        val cA = FaceClusteringEngine.ClusterCandidate("p_a", arcFaceUnitVec(1f, 0f, 0f, 0f), sampleCount = 5, isNamed = true)
        val cB = FaceClusteringEngine.ClusterCandidate("p_b", arcFaceUnitVec(0f, 1f, 0f, 0f), sampleCount = 5, isNamed = true)
        val face0 = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = arcFaceUnitVec(0.85f, 0.48f, 0.2170253f, 0f),
            qualityScore = 0.85f
        )
        val face1Stranger = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 1,
            embedding = arcFaceUnitVec(0.48f, 0f, 0f, 0.8772685f),
            qualityScore = 0.85f
        )
        val assigned = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(face0, face1Stranger),
            candidates = listOf(cA, cB)
        )
        assertEquals("Face 0 (0.85 match) MUST keep Cluster A without hijack", "p_a", assigned[0]?.personId)
        assertNull("Weak 0.48 stranger must NOT hijack Cluster A or B", assigned[1])

        // 2. Pet Hungarian dummy baseline + per-pet forbiddenPersonIds enforcement:
        fun petVec(vararg pairs: Pair<Int, Float>): FloatArray {
            val v = FloatArray(PetRecognitionEngine.PET_DINOV2_BASE_EMBEDDING_DIM)
            for ((i, x) in pairs) v[i] = x
            return FaceClusteringEngine.l2Normalize(v)
        }
        val dogA = FaceClusteringEngine.ClusterCandidate("dog_a", petVec(0 to 1f), sampleCount = 5, isNamed = true, entityKind = PersonClusterEntity.KIND_PET_DOG)
        val dogB = FaceClusteringEngine.ClusterCandidate("dog_b", petVec(1 to 1f), sampleCount = 5, isNamed = true, entityKind = PersonClusterEntity.KIND_PET_DOG)
        val pet0 = PetRecognitionEngine.PhotoPetForAssignment(
            petIndex = 0,
            species = PetRecognitionEngine.PetSpecies.DOG,
            embedding = petVec(0 to 0.92f, 2 to 0.3919f),
            forbiddenPersonIds = setOf("dog_a")
        )
        val pet1 = PetRecognitionEngine.PhotoPetForAssignment(
            petIndex = 1,
            species = PetRecognitionEngine.PetSpecies.DOG,
            embedding = petVec(1 to 0.93f, 3 to 0.3675f)
        )
        val petAssigned = PetRecognitionEngine.assignPhotoPetsToClusters(
            pets = listOf(pet0, pet1),
            candidates = listOf(dogA, dogB)
        )
        assertNull("Per-pet forbiddenPersonIds must block dog_a for pet 0", petAssigned[0])
        assertEquals("dog_b", petAssigned[1]?.personId)
    }

    @Test
    fun colorCastBlackAndWhiteAndVocabularyWordBoundaries_protectRealHumans() {
        // 1. Warm / melanin-rich skin must NOT trigger isExtremeColorCast; magenta LED club light MUST!
        assertFalse("Warm melanin-rich skin (120, 75, 50) is NOT an extreme color cast", FaceClusteringEngine.isExtremeColorCast(120f, 75f, 50f))
        assertTrue("Magenta nightclub LED (140, 22, 130) MUST trigger extreme color cast", FaceClusteringEngine.isExtremeColorCast(140f, 22f, 130f))

        // 2. Continuous-tone B&W photo (high topQuantizedColorShare=0.88 on gray diagonal, but rich
        //    midtones=0.52 & activeToneBins=12) MUST NOT be vetoed as a flat vector cartoon!
        val bwPhotoMetrics = FaceClusteringEngine.GraphicFaceCropMetrics(
            dynamicRange = 175f,
            midToneFraction = 0.52f,
            extremeToneFraction = 0.22f,
            activeToneBins = 12,
            flatRegionFraction = 0.74f,
            hardEdgeFraction = 0.08f,
            meanChroma = 0.5f,
            topQuantizedColorShare = 0.88f
        )
        assertFalse(
            "Continuous-tone B&W portrait must NOT be vetoed as drawn/graphic face",
            FaceClusteringEngine.isLikelyDrawnOrGraphicFace(bwPhotoMetrics, hasArtOrMonochromeLabel = true)
        )

        // 3. Whole-word keyword boundaries: "ponytail", "goatee", "mother", "bearded", "bronzer", "aircraft"
        //    must NEVER falsely match "pony", "goat", "moth", "bear", "bronze", "craft"!
        assertFalse(
            "Human portrait labels with ponytail/goatee/mother/bearded/bronzer must not be vetoed",
            SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = listOf(
                    "Ponytail" to 0.82f,
                    "Goatee" to 0.78f,
                    "Mother" to 0.75f,
                    "Bearded" to 0.74f,
                    "Bronzer" to 0.70f,
                    "Face" to 0.85f
                ),
                cropImageNetLabels = listOf("aircraft" to 0.45f),
                wholePhotoMlKitLabels = listOf("Person" to 0.88f)
            )
        )

        // 4. Child eating birthday cake (YOLO-confirmed person + facial cues) must NOT be vetoed as confection!
        assertFalse(
            "Real child eating birthday cake must NOT be vetoed by food/confection labels",
            SmartObjectVocabulary.isPrintedObjectOrConfectionCrop(
                cropMlKitLabels = listOf("Cake" to 0.84f, "Food" to 0.80f, "Smile" to 0.72f, "Face" to 0.68f),
                cropImageNetLabels = listOf("chocolate sauce" to 0.35f),
                neuralFaceConfidence = 0.84f,
                yoloPersonScore = 0.78f
            )
        )
    }

    @Test
    fun prototypeBankPetMultiPoseAndYouthTemporalCapAndAdultAntiChaining_workCleanly() {
        val dayMs = 24L * 60L * 60L * 1000L
        val t0 = 1_760_000_000_000L

        // 1. DINOv2 pet prototype bank (`isPet = true`) must open a 2nd slot for distinct poses at cos=0.76
        //    (previously collapsed into 1 slot because human 0.72 merge bar was applied to pets!)
        val dimPet = PetRecognitionEngine.PET_DINOV2_BASE_EMBEDDING_DIM
        val poseA = FloatArray(dimPet).apply { this[0] = 1f }
        val poseB = FloatArray(dimPet).apply { this[0] = 0.76f; this[1] = kotlin.math.sqrt(1f - 0.76f * 0.76f) }
        var petBank = listOf(FaceClusteringEngine.FacePrototype(poseA, FaceClusteringEngine.FaceAgeBand.STANDARD, t0, t0, 2))
        petBank = FaceClusteringEngine.updatePrototypeBank(petBank, poseB, FaceClusteringEngine.FaceAgeBand.STANDARD, t0 + dayMs, isPet = true)
        assertEquals("Distinct DINOv2 pet pose at 0.76 cosine must open a 2nd sub-prototype", 2, petBank.size)

        // 2. Bounded infant prototype temporal bucket width: 3 photos at day 0, day 70, day 140
        //    must NOT chain into one single >120d wide infant prototype!
        val babyVec = arcFaceUnitVec(1f, 0f, 0f, 0f)
        var babyBank = listOf(FaceClusteringEngine.FacePrototype(babyVec, FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, t0, t0, 1))
        babyBank = FaceClusteringEngine.updatePrototypeBank(babyBank, babyVec, FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, t0 + 70L * dayMs)
        babyBank = FaceClusteringEngine.updatePrototypeBank(babyBank, babyVec, FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, t0 + 140L * dayMs)
        assertTrue(
            "No single infant prototype may stretch beyond INFANT_MAX_AUTO_MATCH_SPAN_MS (120d)",
            babyBank.all { (it.maxEpochMs - it.minEpochMs) <= FaceClusteringEngine.INFANT_MAX_AUTO_MATCH_SPAN_MS }
        )

        // 3. Adult 1-sample sub-prototype anti-chaining guard: a single noisy/drifted sample inside
        //    an established multi-prototype adult cluster cannot snowball-vacuum an orthogonal stranger at 0.50!
        val coreAdult = arcFaceUnitVec(1f, 0f, 0f, 0f)
        val noisySubProto = arcFaceUnitVec(0.55f, 0.8351646f, 0f, 0f)
        val establishedAdult = FaceClusteringEngine.ClusterCandidate(
            personId = "p_adult",
            centroid = coreAdult,
            sampleCount = 8,
            isNamed = true,
            prototypes = listOf(
                FaceClusteringEngine.FacePrototype(coreAdult, FaceClusteringEngine.FaceAgeBand.STANDARD, t0, t0, 7),
                FaceClusteringEngine.FacePrototype(noisySubProto, FaceClusteringEngine.FaceAgeBand.STANDARD, t0, t0, 1)
            )
        )
        // Orthogonal stranger: 0.12 to coreAdult (< 0.26 floor), 0.50 to noisySubProto (< 0.62 direct override) -> BLOCKED!
        val orthStranger = arcFaceUnitVec(0.12f, 0.52f, 0.845695f, 0f)
        assertNull(
            "Uncorroborated 1-sample sub-prototype must NOT pull in an orthogonal stranger at borderline sim",
            FaceClusteringEngine.findBestMatchingCluster(orthStranger, listOf(establishedAdult))
        )
        // Same exact look (0.72 to noisySubProto >= 0.62 override) STILL matches cleanly!
        val sameLook = arcFaceUnitVec(0.20f, 0.74f, 0.6421838f, 0f)
        assertEquals(
            "p_adult",
            FaceClusteringEngine.findBestMatchingCluster(sameLook, listOf(establishedAdult))?.personId
        )
    }

    @Test
    fun mixedSplitThreeStraysDriveResizeProvenanceMemoryRoundRobinTwinCannotLinkAndChildBurst() {
        // 1. detectMixedClusterBipartition must return null for 8 cohesive faces + 3 mutually orthogonal strays
        val core = arcFaceUnitVec(1f, 0f, 0f, 0f)
        val strayFaces = buildList {
            repeat(8) { i ->
                val v = FloatArray(512).apply { this[0] = 0.96f; this[i + 10] = 0.28f }
                add(FaceClusteringEngine.ClusterMemberFace("core_$i", "p_core_$i", FaceClusteringEngine.l2Normalize(v), 0.85f))
            }
            add(FaceClusteringEngine.ClusterMemberFace("s1", "ps1", FloatArray(512).apply { this[1] = 1f }, 0.8f))
            add(FaceClusteringEngine.ClusterMemberFace("s2", "ps2", FloatArray(512).apply { this[2] = 1f }, 0.8f))
            add(FaceClusteringEngine.ClusterMemberFace("s3", "ps3", FloatArray(512).apply { this[3] = 1f }, 0.8f))
        }
        assertNull(
            "3 mutually orthogonal stray faces must NOT fake a cohesive second identity in detectMixedClusterBipartition",
            FaceClusteringEngine.detectMixedClusterBipartition(strayFaces)
        )

        // 2. DriveConstants.resizeThumbnailLink normalizes missing '=' prefix safely
        assertEquals(
            "https://lh3.googleusercontent.com/abc=s1600",
            DriveConstants.resizeThumbnailLink("https://lh3.googleusercontent.com/abc=s400", "s1600")
        )
        assertEquals(
            "https://lh3.googleusercontent.com/abc=s1600",
            DriveConstants.resizeThumbnailLink("https://lh3.googleusercontent.com/abc=w400-h300", "=s1600")
        )

        // 3. classifyMediaProvenance uses exact path segments & recognizes screen recordings / WhatsApp
        assertEquals(
            FaceClusteringEngine.MediaProvenance.NON_CAMERA_CLUTTER,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "Screenrecording_20260401.mp4",
                relativePath = "Movies/Screenrecordings",
                mimeType = "video/mp4"
            )
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.MESSENGER_SHARED,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "IMG-20260501-WA0047.jpg",
                relativePath = "Pictures/WhatsApp Images",
                mimeType = "image/jpeg"
            )
        )
        assertEquals(
            FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "PXL_20260501_104200.jpg",
                relativePath = "DCIM/Camera",
                mimeType = "image/jpeg",
                hasCameraExif = true
            )
        )

        // 4. PersonMemoryEngine: Step 2 userAssigned round-robin across originGroupId, 0.05..0.95 placeholder,
        //    and hasMeaningfulUserState recognizing negativePrototypesBlob & userAssigned anchors!
        assertTrue(PersonMemoryEngine.FaceBox(0.05f, 0.05f, 0.95f, 0.95f).isLegacyWholePhotoPlaceholder)
        val userAnchors = buildList {
            repeat(4) { i ->
                add(
                    SavedPersonAnchorEntity(
                        anchorId = "g1_$i", memoryId = "m1", itemId = "item_g1_$i",
                        bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.4f, bboxBottom = 0.4f,
                        isUserAssigned = true, originGroupId = "group_1", updatedAtEpochMs = 1000L + i
                    )
                )
            }
            repeat(2) { i ->
                add(
                    SavedPersonAnchorEntity(
                        anchorId = "g2_$i", memoryId = "m1", itemId = "item_g2_$i",
                        bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.4f, bboxBottom = 0.4f,
                        isUserAssigned = true, originGroupId = "group_2", updatedAtEpochMs = 500L + i
                    )
                )
            }
        }
        val balanced = PersonMemoryEngine.selectBalancedPositiveAnchors(userAnchors, limit = 3)
        assertTrue("Round-robin Step 2 must keep at least 1 user-assigned anchor from group_2", balanced.any { it.originGroupId == "group_2" })
        val bareMemory = SavedPersonMemoryEntity(memoryId = "m_neg", name = "", updatedAtEpochMs = 1_000L, negativePrototypesBlob = byteArrayOf(1, 2, 3, 4))
        assertTrue(
            "Memory with negativePrototypesBlob must count as meaningful user state",
            PersonMemoryEngine.hasMeaningfulUserState(bareMemory, hasExcludedAnchors = false, hasRejectedMerges = false)
        )
        assertTrue(
            "Memory with user-assigned anchors must count as meaningful user state",
            PersonMemoryEngine.hasMeaningfulUserState(
                SavedPersonMemoryEntity(memoryId = "m_ua", name = "", updatedAtEpochMs = 1_000L),
                hasExcludedAnchors = false,
                hasRejectedMerges = false,
                hasUserAssignedAnchors = true
            )
        )

        // 5. findRetroactiveFacesForAnchor respects same-photo twin Cannot-Link!
        val twinVec = arcFaceUnitVec(1f, 0f, 0f, 0f)
        val twinA = FaceClusteringEngine.ClusterCandidate(
            personId = "twin_a", centroid = twinVec, sampleCount = 5, isNamed = true,
            photoIds = setOf("p_joint", "p_a1"), cannotLinkPersonIds = setOf("twin_b")
        )
        val twinB = FaceClusteringEngine.ClusterCandidate(
            personId = "twin_b", centroid = twinVec, sampleCount = 1, isNamed = false,
            photoIds = setOf("p_b_solo"), cannotLinkPersonIds = setOf("twin_a")
        )
        val twinPulls = FaceClusteringEngine.findRetroactiveFacesForAnchor(
            anchor = twinA,
            allClusters = listOf(twinA, twinB),
            candidateFaces = listOf(
                FaceClusteringEngine.RetroactiveFaceCandidate(
                    faceId = "f_b_solo", itemId = "p_b_solo", sourcePersonId = "twin_b",
                    embedding = twinVec, qualityScore = 0.9f,
                    ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                    photoEpochMs = 1_760_000_000_000L, cropPath = null,
                    bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.4f, bboxBottom = 0.4f
                )
            )
        )
        assertTrue("Cannot-link Twin B's solo photo must NEVER be retroactively pulled into Twin A", twinPulls.isEmpty())

        // 6. ChildPhotoBurst retains multiple distinct child boxes at the same timestamp
        val burst = ChildPhotoBurst()
        val burstItem = burstPhoto("burst_1", 1_760_000_000_000L)
        val nextItem = burstPhoto("burst_2", 1_760_000_005_000L)
        burst.record(burstItem, PersonMemoryEngine.FaceBox(0.10f, 0.20f, 0.22f, 0.36f))
        burst.record(burstItem, PersonMemoryEngine.FaceBox(0.60f, 0.20f, 0.72f, 0.36f))
        assertEquals("ChildPhotoBurst must retain both siblings from the same burst frame", 2, burst.nearbyBoxes(nextItem).size)
    }

    @Test
    fun wide16x9MultiRowFamilyGroupAndThreeQuarterSelfieMember_keepAllPosedMembersWhileBlockingCrowds() {
        // 1. Exact measured geometry of 15-person 16:9 hotel steps family group photo (1024x576):
        //    Previously ONLY face #0 (front-left hoodie, relW=0.055) survived while all 14 other
        //    posed family members (relW=0.025..0.041, relH=0.058..0.090) were wiped out!
        val hotelImgW = 1024f
        val hotelImgH = 576f
        val hotelBoxes = listOf(
            PersonMemoryEngine.FaceBox(0.230f, 0.398f, 0.285f, 0.502f), // 0: front-left hoodie (salient)
            PersonMemoryEngine.FaceBox(0.335f, 0.440f, 0.376f, 0.530f), // 1: front black
            PersonMemoryEngine.FaceBox(0.396f, 0.438f, 0.432f, 0.515f), // 2: front glasses
            PersonMemoryEngine.FaceBox(0.488f, 0.422f, 0.526f, 0.504f), // 3: front cap man
            PersonMemoryEngine.FaceBox(0.554f, 0.468f, 0.585f, 0.542f), // 4: front cap boy
            PersonMemoryEngine.FaceBox(0.610f, 0.452f, 0.642f, 0.522f), // 5: front white cap
            PersonMemoryEngine.FaceBox(0.320f, 0.368f, 0.352f, 0.435f), // 6: mid left girl
            PersonMemoryEngine.FaceBox(0.421f, 0.362f, 0.453f, 0.428f), // 7: mid peace guy
            PersonMemoryEngine.FaceBox(0.548f, 0.408f, 0.575f, 0.470f), // 8: mid white man
            PersonMemoryEngine.FaceBox(0.585f, 0.395f, 0.613f, 0.460f), // 9: mid curly
            PersonMemoryEngine.FaceBox(0.360f, 0.264f, 0.386f, 0.322f), // 10: top left
            PersonMemoryEngine.FaceBox(0.400f, 0.252f, 0.425f, 0.312f), // 11: top green
            PersonMemoryEngine.FaceBox(0.445f, 0.262f, 0.472f, 0.322f), // 12: top blue
            PersonMemoryEngine.FaceBox(0.510f, 0.264f, 0.536f, 0.324f), // 13: top red man
            PersonMemoryEngine.FaceBox(0.567f, 0.288f, 0.594f, 0.350f)  // 14: top striped
        )
        // Plus an un-huddled far-right hotel door passerby who MUST remain BACKGROUND_PASSERBY!
        val doorPasserby = FaceClusteringEngine.FaceSalienceInput(
            index = 99,
            box = PersonMemoryEngine.FaceBox(0.870f, 0.400f, 0.896f, 0.452f),
            sharpnessScore = 14f,
            edgeAcuityScore = 30f,
            absEulerY = 40f,
            aiSubjectSaliency = 0.08f,
            relMaxDim = 0.028f,
            scenePersonCount = 16,
            aiDepthScore = 0.25f
        )
        val hotelInputs = hotelBoxes.mapIndexed { idx, box ->
            val sal = when {
                idx == 0 -> 0.82f
                idx < 6 -> 0.52f
                else -> 0.18f // Back rows behind seated front row get low U2-Net-P saliency!
            }
            val depth = when {
                idx == 0 -> 0.82f
                idx < 6 -> 0.64f
                else -> 0.36f // Back rows sit behind front-row depth plane!
            }
            FaceClusteringEngine.FaceSalienceInput(
                index = idx,
                box = box,
                sharpnessScore = 34f,
                edgeAcuityScore = 52f,
                absEulerY = if (idx == 4) 18f else 8f,
                aiSubjectSaliency = sal,
                relMaxDim = ((box.width * hotelImgW + box.height * hotelImgH) * 0.5f) / hotelImgW,
                scenePersonCount = 16,
                aiDepthScore = depth
            )
        } + doorPasserby

        val hotelSalience = FaceClusteringEngine.classifyFaceSalienceDetailed(hotelInputs)
        for (i in hotelBoxes.indices) {
            assertEquals(
                "Posed hotel family member #$i (${hotelBoxes[i]}) must stay PRIMARY_SUBJECT",
                FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
                hotelSalience[i]?.tier
            )
            assertTrue("Posed hotel family member #$i must be flagged isPosedGroupMember", hotelSalience[i]?.isPosedGroupMember == true)
            // Verify every single top/mid/front row face passes Gate 1 with SCRFD 4-landmark confirmation
            val b = hotelBoxes[i]
            val l = b.left * hotelImgW; val t = b.top * hotelImgH
            val r = b.right * hotelImgW; val bot = b.bottom * hotelImgH
            val w = r - l; val h = bot - t
            assertTrue(
                "Hotel family member #$i (${w.toInt()}x${h.toInt()}px) must pass Gate 1 in group mode",
                FaceClusteringEngine.isHumanFaceGeometryValid(
                    bboxLeft = l, bboxTop = t, bboxRight = r, bboxBottom = bot,
                    imageWidthPx = hotelImgW, eulerY = 8f, eulerX = 4f,
                    eyeA = FaceClusteringEngine.Point2D(l + w * 0.32f, t + h * 0.38f),
                    eyeB = FaceClusteringEngine.Point2D(l + w * 0.68f, t + h * 0.38f),
                    nose = FaceClusteringEngine.Point2D(l + w * 0.50f, t + h * 0.58f),
                    mouth = FaceClusteringEngine.Point2D(l + w * 0.50f, t + h * 0.78f),
                    hasClassification = true,
                    minFacePx = 24f,
                    minRelSizeOverride = 0.022f,
                    isGroupPhoto = true,
                    imageHeightPx = hotelImgH
                )
            )
        }
        assertEquals(
            "Far-right un-huddled hotel door passerby must remain BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            hotelSalience[99]?.tier
        )
        // Neighbor-band tile around front-left hoodie woman must reach upward to include the standing top row!
        val hotelBand = FaceClusteringEngine.computeNeighborBandTileRegion(1024, 576, listOf(hotelBoxes[0]))
        assertNotNull(hotelBand)
        assertTrue("Neighbor-band tile must extend upward over standing top row (top=${hotelBand!!.top})", hotelBand.top <= 140)

        // 2. Exact measured geometry of 8-person family beach walk selfie (aspect 4:3, 1280x960):
        //    Face #5 (silver-haired woman in red jacket at ~48 deg 3/4 profile with glasses, relW=0.065)
        //    MUST be PRIMARY_SUBJECT and MUST promote out of side-profile attach-only mode!
        val walkFaces = listOf(
            FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.085f, 0.220f, 0.315f, 0.575f), sharpnessScore = 34f, edgeAcuityScore = 68f, absEulerY = 4f, aiSubjectSaliency = 0.94f, aiDepthScore = 0.92f, relMaxDim = 0.25f),
            FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.440f, 0.490f, 0.700f, 0.905f), sharpnessScore = 29f, edgeAcuityScore = 58f, absEulerY = 2f, aiSubjectSaliency = 0.96f, aiDepthScore = 0.95f, relMaxDim = 0.29f),
            FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.475f, 0.365f, 0.535f, 0.455f), sharpnessScore = 44f, edgeAcuityScore = 59f, absEulerY = 5f, aiSubjectSaliency = 0.20f, aiDepthScore = 0.38f, relMaxDim = 0.064f),
            FaceClusteringEngine.FaceSalienceInput(3, PersonMemoryEngine.FaceBox(0.558f, 0.370f, 0.612f, 0.445f), sharpnessScore = 44f, edgeAcuityScore = 84f, absEulerY = 6f, aiSubjectSaliency = 0.18f, aiDepthScore = 0.36f, relMaxDim = 0.056f),
            FaceClusteringEngine.FaceSalienceInput(4, PersonMemoryEngine.FaceBox(0.628f, 0.320f, 0.684f, 0.415f), sharpnessScore = 48f, edgeAcuityScore = 83f, absEulerY = 5f, aiSubjectSaliency = 0.22f, aiDepthScore = 0.37f, relMaxDim = 0.063f),
            FaceClusteringEngine.FaceSalienceInput(5, PersonMemoryEngine.FaceBox(0.655f, 0.405f, 0.720f, 0.505f), sharpnessScore = 25.5f, edgeAcuityScore = 50f, absEulerY = 48f, aiSubjectSaliency = 0.20f, aiDepthScore = 0.40f, relMaxDim = 0.070f),
            FaceClusteringEngine.FaceSalienceInput(6, PersonMemoryEngine.FaceBox(0.825f, 0.370f, 0.910f, 0.495f), sharpnessScore = 27f, edgeAcuityScore = 59f, absEulerY = 4f, aiSubjectSaliency = 0.68f, aiDepthScore = 0.64f, relMaxDim = 0.090f),
            FaceClusteringEngine.FaceSalienceInput(7, PersonMemoryEngine.FaceBox(0.855f, 0.745f, 0.955f, 0.895f), sharpnessScore = 28f, edgeAcuityScore = 73f, absEulerY = 6f, aiSubjectSaliency = 0.72f, aiDepthScore = 0.70f, relMaxDim = 0.106f)
        )
        val walkSalience = FaceClusteringEngine.classifyFaceSalienceDetailed(walkFaces)
        assertEquals(
            "3/4 turned silver-haired family member in red jacket MUST stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            walkSalience[5]?.tier
        )
        assertTrue(walkSalience[5]?.isPosedGroupMember == true)
        assertTrue(
            "Confirmed 3/4 family member in posed group (even with torso occluded behind front selfie) must promote out of attach-only",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 48f,
                relWidth = 0.065f,
                maxRelWidth = 0.260f,
                minSidePx = 68f,
                yoloPersonScore = 0.42f,
                confirmedFace = true,
                aiSubjectSaliency = 0.20f,
                juryRealHumanProb = 0.82f,
                rawFeatureNorm = 16.4f,
                isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false,
                isPosedGroupMember = true
            )
        )
        assertFalse(
            "Crisp 3/4 glasses family member (sharp=25.5, edge=50, norm=16.4) must NOT be treated as blurry attach-only",
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 83f,
                faceHeightPx = 96f,
                imageWidthPx = 1280f,
                sharpnessScore = 25.5f,
                contrastScore = 27.8f,
                edgeAcuityScore = 50.1f,
                meanLuma = 111.6f,
                rawFeatureNorm = 16.4f,
                isFlagshipR50OrR100 = true,
                isFlagshipR100 = true,
                scrfdConfidence = 0.82f,
                hasClassification = false,
                isMessengerMedia = true
            )
        )

        // 3. Negative anti-crowd control: genuine wide zero-subject street/stadium crowd MUST still be 100% PASSERBY!
        val crowdInputs = (0 until 10).map { i ->
            val x = 0.04f + i * 0.092f
            val y = 0.30f + (i % 3) * 0.08f
            FaceClusteringEngine.FaceSalienceInput(
                index = i,
                box = PersonMemoryEngine.FaceBox(x, y, x + 0.032f, y + 0.040f),
                sharpnessScore = 14f,
                edgeAcuityScore = 26f,
                absEulerY = if (i % 2 == 0) 35f else 18f,
                aiSubjectSaliency = 0.14f,
                relMaxDim = 0.034f,
                hasNoForegroundSubject = true,
                scenePersonCount = 14,
                aiDepthScore = 0.28f
            )
        }
        val crowdSalience = FaceClusteringEngine.classifyFaceSalience(crowdInputs)
        assertTrue(
            "Wide zero-subject tourist/street crowd must remain 100% BACKGROUND_PASSERBY",
            crowdSalience.values.all { it == FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY }
        )
    }

    @Test
    fun v2311_petSpeciesHardeningAndCrossSpeciesEstablishedRescue_areWaterproof() {
        // 1. PetRecognitionEngine.detectDomesticPet: calico/fluffy cat with minor guinea-pig class-338
        //    spillover MUST stay CAT (never GUINEA_PIG!), while genuine guinea pigs/rabbits/hamsters keep full recall!
        val catWithRodentNoiseProbs = FloatArray(1000).apply {
            this[281] = 0.28f // tabby cat
            this[283] = 0.14f // Persian cat (total cat = 0.42)
            this[338] = 0.14f // stray guinea pig spillover!
        }
        val catWithNoiseDet = PetRecognitionEngine.detectDomesticPet(
            probs = catWithRodentNoiseProbs,
            analysis = AnimalTaxonomy.analyze(catWithRodentNoiseProbs),
            mlKitLabels = listOf("Cat" to 0.94f, "Pet" to 0.91f, "Mammal" to 0.88f, "Fur" to 0.82f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.82f
        )
        assertEquals(
            "YOLO COCO_CLASS_CAT + catMass=0.42 must stay CAT even with 0.14 stray guinea pig mass",
            PetRecognitionEngine.PetSpecies.CAT,
            catWithNoiseDet?.species
        )

        // Calico/curled cat where class 338 spikes to 0.52 while catMass is 0.18: must NOT output GUINEA_PIG!
        val catSpilledTo338 = FloatArray(1000).apply {
            this[338] = 0.52f // guinea pig misfire
            this[281] = 0.18f // tabby cat
        }
        val spilledDet = PetRecognitionEngine.detectDomesticPet(
            probs = catSpilledTo338,
            analysis = AnimalTaxonomy.analyze(catSpilledTo338),
            mlKitLabels = listOf("Cat" to 0.88f, "Pet" to 0.92f, "Mammal" to 0.86f, "Fur" to 0.80f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.74f
        )
        assertTrue(
            "Cat with 0.18 catMass + ML Kit Cat must NEVER be labeled GUINEA_PIG, got ${spilledDet?.species}",
            spilledDet?.species != PetRecognitionEngine.PetSpecies.GUINEA_PIG
        )

        // Cat where YOLO COCO_CLASS_CAT (0.76) + ML Kit Cat (0.85) strongly contradict a 0.62 class-338 spike
        val strongConflict338 = FloatArray(1000).apply {
            this[338] = 0.62f
            this[281] = 0.05f
        }
        assertNull(
            "Strong YOLO Cat + ML Kit Cat conflict must block borderline 0.62 RODENT classification",
            PetRecognitionEngine.detectDomesticPet(
                probs = strongConflict338,
                analysis = AnimalTaxonomy.analyze(strongConflict338),
                mlKitLabels = listOf("Cat" to 0.85f, "Pet" to 0.90f, "Mammal" to 0.85f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.76f
            )
        )

        // Zero regression on genuine guinea pigs, rabbits, and hamsters (even with only generic ML Kit labels!)
        val realGpProbs = FloatArray(1000).apply {
            this[338] = 0.56f
            this[281] = 0.02f
        }
        assertEquals(
            "Genuine guinea pig with generic Pet/Mammal/Fur labels must still be GUINEA_PIG",
            PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            PetRecognitionEngine.detectDomesticPet(
                probs = realGpProbs,
                analysis = AnimalTaxonomy.analyze(realGpProbs),
                mlKitLabels = listOf("Pet" to 0.85f, "Mammal" to 0.82f, "Fur" to 0.78f),
                isLocalizedCrop = true
            )?.species
        )
        val realRabbitProbs = FloatArray(1000).apply { this[330] = 0.52f }
        assertEquals(
            "Genuine rabbit must still be RABBIT",
            PetRecognitionEngine.PetSpecies.RABBIT,
            PetRecognitionEngine.detectDomesticPet(
                probs = realRabbitProbs,
                analysis = AnimalTaxonomy.analyze(realRabbitProbs),
                mlKitLabels = listOf("Pet" to 0.85f, "Mammal" to 0.82f),
                isLocalizedCrop = true
            )?.species
        )
        val realHamsterProbs = FloatArray(1000).apply { this[333] = 0.54f }
        assertEquals(
            "Genuine hamster must still be SMALL_PET",
            PetRecognitionEngine.PetSpecies.SMALL_PET,
            PetRecognitionEngine.detectDomesticPet(
                probs = realHamsterProbs,
                analysis = AnimalTaxonomy.analyze(realHamsterProbs),
                mlKitLabels = listOf("Pet" to 0.82f),
                isLocalizedCrop = true
            )?.species
        )

        // 2. SubjectVerificationJury: prevent T=112.8 tiny cosine jitter, view disagreement, or missing
        //    runner-up margin from turning a Cat into a Guinea Pig, while preserving valid fixes!
        fun petScores(vararg pairs: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray {
            val arr = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.045f }
            for ((c, s) in pairs) arr[c.ordinal] = s
            return arr
        }

        // Trace A: +0.006 cosine jitter at T=112.8 must NEVER flip CAT -> GUINEA_PIG!
        val jitterScores = petScores(
            SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.095f,
            SubjectVerificationJury.PetConcept.CAT to 0.089f,
            SubjectVerificationJury.PetConcept.PERSON to 0.082f
        )
        val jitterVerdict = SubjectVerificationJury.judgePet(
            tightScores = jitterScores,
            wideScores = jitterScores,
            claimed = SubjectVerificationJury.PetConcept.CAT,
            temperature = 112.8f
        )
        assertEquals(
            "Small +0.006 SigLIP 2 jitter must NOT flip CAT -> GUINEA_PIG (uncorroborated)",
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                PetRecognitionEngine.PetSpecies.CAT, jitterVerdict, detectorCorroboratesClaimed = false
            )
        )
        assertEquals(
            "Small +0.006 SigLIP 2 jitter must NOT flip CAT -> GUINEA_PIG (corroborated)",
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                PetRecognitionEngine.PetSpecies.CAT, jitterVerdict, detectorCorroboratesClaimed = true
            )
        )

        // View disagreement: tight crop looks fuzzy/round (GP), wide crop reveals a cat -> MUST stay CAT!
        val viewConflictVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.125f,
                SubjectVerificationJury.PetConcept.CAT to 0.088f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.CAT to 0.105f,
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.098f
            ),
            claimed = SubjectVerificationJury.PetConcept.CAT,
            temperature = 112.8f
        )
        assertEquals(
            "Tight/wide disagreement (wide sees CAT) must NEVER flip CAT -> GUINEA_PIG",
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                PetRecognitionEngine.PetSpecies.CAT, viewConflictVerdict, detectorCorroboratesClaimed = false
            )
        )

        // Trace B: Curled cat initially claimed as DOG with GP=0.095 vs runner-up CAT=0.090 must NOT flip to GUINEA_PIG!
        val runnerUpScores = petScores(
            SubjectVerificationJury.PetConcept.DOG to 0.068f,
            SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.095f,
            SubjectVerificationJury.PetConcept.CAT to 0.090f
        )
        val runnerUpVerdict = SubjectVerificationJury.judgePet(
            tightScores = runnerUpScores,
            wideScores = runnerUpScores,
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f
        )
        assertEquals(
            "Close GP vs runner-up CAT race must NOT flip DOG-claimed pet into GUINEA_PIG",
            PetRecognitionEngine.PetSpecies.DOG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                PetRecognitionEngine.PetSpecies.DOG, runnerUpVerdict, detectorCorroboratesClaimed = false
            )
        )

        // Legitimate overrides STILL work cleanly:
        val clearGpFromSmall = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.115f,
                SubjectVerificationJury.PetConcept.SMALL_PET to 0.092f,
                SubjectVerificationJury.PetConcept.RABBIT to 0.086f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.112f,
                SubjectVerificationJury.PetConcept.SMALL_PET to 0.090f
            ),
            claimed = SubjectVerificationJury.PetConcept.SMALL_PET,
            temperature = 112.8f
        )
        assertEquals(
            "Genuine guinea pig mislabeled as SMALL_PET must still correct to GUINEA_PIG",
            PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.SMALL_PET, clearGpFromSmall)
        )
        val clearCatFromGp = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.CAT to 0.116f,
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.088f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.CAT to 0.114f,
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.086f
            ),
            claimed = SubjectVerificationJury.PetConcept.GUINEA_PIG,
            temperature = 112.8f
        )
        assertEquals(
            "Cat mislabeled as GUINEA_PIG must rescue cleanly back to CAT",
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.GUINEA_PIG, clearCatFromGp)
        )

        // 3. Deduplication collapses an overlapping unmasked split-tile GUINEA_PIG sitting inside a CAT box!
        data class DummyPet(val species: PetRecognitionEngine.PetSpecies, val box: PersonMemoryEngine.FaceBox, val score: Float)
        val dedupedPets = PetRecognitionEngine.deduplicatePetDetections(
            items = listOf(
                DummyPet(PetRecognitionEngine.PetSpecies.CAT, PersonMemoryEngine.FaceBox(0.20f, 0.25f, 0.70f, 0.80f), 0.92f),
                DummyPet(PetRecognitionEngine.PetSpecies.GUINEA_PIG, PersonMemoryEngine.FaceBox(0.26f, 0.34f, 0.64f, 0.72f), 0.62f)
            ),
            boxOf = { it.box },
            speciesOf = { it.species },
            scoreOf = { it.score }
        )
        assertEquals("Overlapping unmasked GUINEA_PIG inside a CAT must collapse into 1 detection", 1, dedupedPets.size)
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, dedupedPets[0].species)

        // 4. Established-Pet Cross-Species Visual Rescue (the exact 93%-match Cat misclassified as Guinea Pig!)
        val rng = java.util.Random(2311L)
        fun build992PetVec(
            breedSlot: Int,
            coatBase: FloatArray,
            spatialBase: FloatArray,
            dinoBase: FloatArray,
            noiseScale: Float
        ): FloatArray {
            val raw = FloatArray(PetRecognitionEngine.PET_DINOV2_BASE_EMBEDDING_DIM)
            raw[breedSlot] = 0.080f
            for (i in 0 until 42) raw[118 + i] = (coatBase[i] + rng.nextGaussian().toFloat() * noiseScale) * 0.32f
            for (i in 0 until 64) raw[160 + i] = (spatialBase[i] + rng.nextGaussian().toFloat() * noiseScale) * 0.34f
            for (i in 0 until 768) raw[224 + i] = (dinoBase[i] + rng.nextGaussian().toFloat() * noiseScale) * 0.88f
            return FaceClusteringEngine.l2Normalize(raw)
        }
        val catCoat = FaceClusteringEngine.l2Normalize(FloatArray(42) { rng.nextGaussian().toFloat() })
        val catSpatial = FaceClusteringEngine.l2Normalize(FloatArray(64) { rng.nextGaussian().toFloat() })
        val catDino = FaceClusteringEngine.l2Normalize(FloatArray(768) { rng.nextGaussian().toFloat() })

        val existingCatEmb = build992PetVec(breedSlot = 0, coatBase = catCoat, spatialBase = catSpatial, dinoBase = catDino, noiseScale = 0.002f)
        val mislabeledGpEmb = build992PetVec(breedSlot = 1, coatBase = catCoat, spatialBase = catSpatial, dinoBase = catDino, noiseScale = 0.014f)
        val simAfterZero = FaceClusteringEngine.cosineSimilarity(
            PetRecognitionEngine.zeroMismatchedBreedSlice(existingCatEmb),
            PetRecognitionEngine.zeroMismatchedBreedSlice(mislabeledGpEmb)
        )
        assertTrue("Synthetic test probe should mirror user's ~93% match, got $simAfterZero", simAfterZero >= 0.91f)

        val establishedCatCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "cat_milo",
            centroid = existingCatEmb,
            sampleCount = 12,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(existingCatEmb, FaceClusteringEngine.FaceAgeBand.STANDARD, 1000L, 1000L))
        )
        val rescued = PetRecognitionEngine.findCrossSpeciesEstablishedPetRescue(
            detectedSpecies = PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            embedding = mislabeledGpEmb,
            candidates = listOf(establishedCatCluster),
            juryVerdict = jitterVerdict
        )
        assertNotNull("93%-matching Cat misclassified as GUINEA_PIG MUST be rescued into cat_milo", rescued)
        assertEquals("cat_milo", rescued?.personId)
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, rescued?.targetSpecies)
        assertTrue("Aligned embedding must zero breed slot [0..117]", rescued!!.alignedEmbedding[1] == 0f)

        // Safety guard 1: opposite coat color MUST NOT rescue even with similar pose!
        val oppositeCoat = FloatArray(42) { -catCoat[it] }
        val diffCoatProbe = build992PetVec(breedSlot = 1, coatBase = oppositeCoat, spatialBase = catSpatial, dinoBase = catDino, noiseScale = 0.004f)
        assertNull(
            "Different-coat animal must NEVER be rescued across species",
            PetRecognitionEngine.findCrossSpeciesEstablishedPetRescue(
                detectedSpecies = PetRecognitionEngine.PetSpecies.GUINEA_PIG,
                embedding = diffCoatProbe,
                candidates = listOf(establishedCatCluster)
            )
        )

        // Safety guard 2: BIRD never rescues into mammal pet cluster!
        assertNull(
            "BIRD must NEVER rescue into a mammal pet cluster",
            PetRecognitionEngine.findCrossSpeciesEstablishedPetRescue(
                detectedSpecies = PetRecognitionEngine.PetSpecies.BIRD,
                embedding = mislabeledGpEmb,
                candidates = listOf(establishedCatCluster)
            )
        )

        // Safety guard 3: Hard negative prototype vetoes rescue!
        val repelledCatCluster = establishedCatCluster.copy(negativePrototypes = listOf(mislabeledGpEmb))
        assertNull(
            "Hard negative prototype must veto cross-species rescue",
            PetRecognitionEngine.findCrossSpeciesEstablishedPetRescue(
                detectedSpecies = PetRecognitionEngine.PetSpecies.GUINEA_PIG,
                embedding = mislabeledGpEmb,
                candidates = listOf(repelledCatCluster)
            )
        )

        // 5. Cross-species interactive merge suggestions & Viewer candidate ranking
        val rankedViewer = FaceClusteringEngine.rankCandidateClustersForFace(
            embedding = mislabeledGpEmb,
            candidates = listOf(establishedCatCluster),
            sourceEntityKind = PersonClusterEntity.KIND_PET_GUINEA_PIG
        )
        assertEquals(1, rankedViewer.size)
        assertEquals("cat_milo", rankedViewer[0].personId)
        assertTrue("Viewer cross-species ranking must reflect ~93% breed-zeroed similarity", rankedViewer[0].similarity >= 0.91f)

        val orphanGpCluster = FaceClusteringEngine.ClusterCandidate(
            personId = "gp_orphan",
            centroid = mislabeledGpEmb,
            sampleCount = 1,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_PET_GUINEA_PIG,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(mislabeledGpEmb, FaceClusteringEngine.FaceAgeBand.STANDARD, 2000L, 2000L))
        )
        val crossSuggestions = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = listOf(establishedCatCluster, orphanGpCluster)
        )
        assertEquals(
            "Small unnamed misclassified GUINEA_PIG matching established CAT at 93% must appear as merge suggestion",
            1,
            crossSuggestions.size
        )
    }

    @Test
    fun v2312_megaBenchmarkFixes_groupsAngledDistantSelfiesPetsAndDinoCalibration() {
        // 1. Bounded projective atan yaw & damped smiling pitch in ScrfdFaceDetector
        //    Previously linear yaw * 96f blew up 40-deg 3/4 turns past 65 deg!
        val threeQuarterYaw = com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder.estimateYawFromFivePoints(
            eyeA = FaceClusteringEngine.Point2D(100f, 100f),
            eyeB = FaceClusteringEngine.Point2D(126f, 100f),
            nose = FaceClusteringEngine.Point2D(127f, 118f),
            mouthMid = FaceClusteringEngine.Point2D(120f, 134f)
        )
        assertTrue(
            "3/4 turn yaw must stay realistic (~35..52 deg, not saturated 65+ deg), got $threeQuarterYaw",
            threeQuarterYaw in 32f..54f
        )
        val wideSmilePitch = com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder.estimatePitchFromFivePoints(
            eyeA = FaceClusteringEngine.Point2D(100f, 100f),
            eyeB = FaceClusteringEngine.Point2D(140f, 100f),
            nose = FaceClusteringEngine.Point2D(120f, 126f),
            mouthMid = FaceClusteringEngine.Point2D(120f, 134f)
        )
        assertTrue(
            "Wide smiling selfie pitch must stay damped inside [-40..0], got $wideSmilePitch",
            wideSmilePitch > -40f
        )

        // 2. DepthAnythingV2 sub-patch guard: tiny < 3.6% distant faces must NEVER trigger flat-poster veto,
        //    while genuine 30% storefront posters still flag!
        val fullDepthW = 518; val fullDepthH = 518
        val uniformDepth = FloatArray(fullDepthW * fullDepthH) { 0.55f }
        val tinyDistantBox = PersonMemoryEngine.FaceBox(0.40f, 0.30f, 0.43f, 0.33f) // 3.0% (~15px < 1.3 patches)
        val tinyMetrics = com.luminagallery.drive.data.repository.ai.DepthSubjectScorer.measureFaceFlatness(
            uniformDepth, fullDepthW, fullDepthH, tinyDistantBox
        )
        assertNotNull(tinyMetrics)
        assertFalse("Tiny < 3.6% distant face must NOT flag as flat printed plane", tinyMetrics!!.isLikelyFlatPrintedPlane)
        assertFalse("Tiny < 3.6% distant face must NOT flag as flush-in-wall poster", tinyMetrics.isFlushOrRecessedInWall)

        // 3. Edge-clipped border selfie landmark tolerance: giant close-up touching left border with
        //    off-frame predicted left eye + in-frame right eye, nose, mouth survives Gate 1!
        assertTrue(
            "Edge-clipped close-up selfie with in-frame right eye + nose + mouth must pass Gate 1",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 0f, bboxTop = 80f, bboxRight = 140f, bboxBottom = 280f,
                imageWidthPx = 400f, imageHeightPx = 400f,
                eulerY = 18f, eulerX = 4f,
                eyeA = FaceClusteringEngine.Point2D(-18f, 155f),
                eyeB = FaceClusteringEngine.Point2D(68f, 156f),
                nose = FaceClusteringEngine.Point2D(36f, 200f),
                mouth = FaceClusteringEngine.Point2D(34f, 240f),
                hasClassification = true,
                minFacePx = 40f,
                allowPartialForegroundLandmarks = true,
                allowNeuralProfileGeometry = true
            )
        )

        // 4. High-confidence 55..68 deg driver/group profile promotion requires SCRFD >= 0.65 + YOLO >= 0.70 + GlintR100 norm >= 17.2
        assertTrue(
            "Corroborated 60 deg driver with SCRFD=0.82, YOLO=0.88, R100 norm=20.4 must promote",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 60f, relWidth = 0.085f, maxRelWidth = 0.085f, minSidePx = 56f,
                yoloPersonScore = 0.88f, confirmedFace = true, aiSubjectSaliency = 0.75f,
                juryRealHumanProb = 0.92f, rawFeatureNorm = 20.4f, isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false, isPosedGroupMember = false, scrfdConfidence = 0.82f
            )
        )
        assertFalse(
            "60 deg ear-only low-norm blob (norm=12.5) must NEVER promote",
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 60f, relWidth = 0.085f, maxRelWidth = 0.085f, minSidePx = 56f,
                yoloPersonScore = 0.88f, confirmedFace = true, aiSubjectSaliency = 0.75f,
                juryRealHumanProb = 0.92f, rawFeatureNorm = 12.5f, isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false, isPosedGroupMember = false, scrfdConfidence = 0.82f
            )
        )

        // 5. Racial-bias primate guard & football helmet deferral when SigLIP 2 Jury is active
        val biasedPrimateProbs = FloatArray(1000).apply { this[370] = 0.28f /* guenon */; this[834] = 0.12f /* suit */ }
        val biasedAnalysis = AnimalTaxonomy.analyze(biasedPrimateProbs)
        assertFalse(
            "Strong YOLO+SCRFD human with 0.28 biased primate mass must defer to SigLIP 2 Jury",
            AnimalTaxonomy.isNonHumanFace(
                crop = biasedAnalysis, wholePhoto = null, mlKitHumanConfidence = 0.30f,
                hasMlKitCropLabels = true, neuralFaceConfidence = 0.85f, yoloPersonScore = 0.82f,
                deferAmbiguousToJury = true
            )
        )
        assertTrue(
            "Actual monkey with 0.78 primate mass must STILL be hard-vetoed even with deferAmbiguousToJury",
            AnimalTaxonomy.isNonHumanFace(
                crop = AnimalTaxonomy.analyze(FloatArray(1000).apply { this[370] = 0.78f }),
                wholePhoto = null, mlKitHumanConfidence = 0.20f, hasMlKitCropLabels = true,
                neuralFaceConfidence = 0.82f, yoloPersonScore = 0.75f, deferAmbiguousToJury = true
            )
        )

        // 6. Salience: 14-person hotel-steps posed group & wide-angle beach selfie companions stay PRIMARY_SUBJECT!
        val beachWalkSelfie = listOf(
            // 2 giant foreground selfie subjects
            FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.08f, 0.30f, 0.34f, 0.54f), sharpnessScore = 26f, edgeAcuityScore = 48f, matchedPersonHeight = 0.65f, aiSubjectSaliency = 0.95f),
            FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.42f, 0.40f, 0.68f, 0.66f), sharpnessScore = 25f, edgeAcuityScore = 46f, matchedPersonHeight = 0.58f, aiSubjectSaliency = 0.96f),
            // 4 crisp smiling family companions huddled right behind them
            FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.46f, 0.34f, 0.52f, 0.42f), sharpnessScore = 24f, edgeAcuityScore = 45f, absEulerY = 8f, aiSubjectSaliency = 0.08f),
            FaceClusteringEngine.FaceSalienceInput(3, PersonMemoryEngine.FaceBox(0.54f, 0.34f, 0.595f, 0.415f), sharpnessScore = 23f, edgeAcuityScore = 44f, absEulerY = 10f, aiSubjectSaliency = 0.06f),
            FaceClusteringEngine.FaceSalienceInput(4, PersonMemoryEngine.FaceBox(0.61f, 0.32f, 0.665f, 0.40f), sharpnessScore = 24f, edgeAcuityScore = 46f, absEulerY = 6f, aiSubjectSaliency = 0.09f),
            FaceClusteringEngine.FaceSalienceInput(5, PersonMemoryEngine.FaceBox(0.67f, 0.37f, 0.73f, 0.45f), sharpnessScore = 21f, edgeAcuityScore = 41f, absEulerY = 18f, aiSubjectSaliency = 0.12f)
        )
        val beachTiers = FaceClusteringEngine.classifyFaceSalience(beachWalkSelfie)
        for (idx in 0..5) {
            assertEquals("Beach walk family member #$idx must stay PRIMARY_SUBJECT", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, beachTiers[idx])
        }

        // 7. Prominent full-body outdoor subject (runner/fisherman in 1-person shot) stays PRIMARY even if boat/dog takes U2-Net saliency!
        val soleRunner = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.46f, 0.05f, 0.505f, 0.115f),
                sharpnessScore = 15f, edgeAcuityScore = 30f, matchedPersonHeight = 0.48f,
                absEulerY = 12f, aiSubjectSaliency = 0.08f, maskForegroundFraction = 0.18f,
                relMaxDim = 0.055f, scenePersonCount = 1
            )
        )
        assertEquals(
            "Sole full-body outdoor subject with head near top border must stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            FaceClusteringEngine.classifyFaceSalience(soleRunner)[0]
        )

        // 8. Pet fixes: Teddy bear class-850 veto, Sphynx triceratops & Ragdoll lynx deferral, DOG -> GUINEA_PIG clear override
        val teddyProbs = FloatArray(1000).apply { this[850] = 0.34f /* teddy */; this[250] = 0.35f /* dog */ }
        assertNull(
            "Plush teddy bear (ImageNet class 850 >= 0.25) must be rejected by detectDomesticPet",
            PetRecognitionEngine.detectDomesticPet(
                probs = teddyProbs, analysis = AnimalTaxonomy.analyze(teddyProbs),
                isLocalizedCrop = true, deferWildToJury = true
            )
        )
        val sphynxProbs = FloatArray(1000).apply { this[285] = 0.44f /* Egyptian cat */; this[51] = 0.22f /* triceratops */ }
        val sphynxDet = PetRecognitionEngine.detectDomesticPet(
            probs = sphynxProbs, analysis = AnimalTaxonomy.analyze(sphynxProbs),
            isLocalizedCrop = true, semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.85f, deferWildToJury = true
        )
        assertEquals("Sphynx cat with triceratops dinosaur bleed must still detect as CAT", PetRecognitionEngine.PetSpecies.CAT, sphynxDet?.species)

        val dogClaimedGpVerdict = SubjectVerificationJury.PetVerdict(
            domesticPetProb = 0.96f,
            claimedSpeciesProb = 0.02f,
            topNonPet = SubjectVerificationJury.PetConcept.NO_ANIMAL,
            topNonPetProb = 0.01f,
            reject = false,
            reason = "accept",
            resolvedDomesticConcept = SubjectVerificationJury.PetConcept.GUINEA_PIG,
            resolvedDomesticProb = 0.72f,
            runnerUpDomesticConcept = SubjectVerificationJury.PetConcept.SMALL_PET,
            runnerUpDomesticProb = 0.20f,
            winnerVsRunnerUpRawMargin = 0.019f,
            winnerVsClaimedRawMargin = 0.055f,
            tightTopDomesticConcept = SubjectVerificationJury.PetConcept.GUINEA_PIG,
            wideTopDomesticConcept = SubjectVerificationJury.PetConcept.GUINEA_PIG,
            domesticConceptProbs = mapOf(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.72f,
                SubjectVerificationJury.PetConcept.SMALL_PET to 0.20f,
                SubjectVerificationJury.PetConcept.DOG to 0.02f
            )
        )
        assertEquals(
            "YOLO-misclassified DOG that both SigLIP views overwhelmingly call GUINEA_PIG (72% vs 2% DOG) must correct to GUINEA_PIG",
            PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(
                claimed = PetRecognitionEngine.PetSpecies.DOG,
                verdict = dogClaimedGpVerdict,
                detectorCorroboratesClaimed = true
            )
        )

        // 9. Calibrated DINOv2-Base 992-dim thresholds & linear patch pooling weight (0.08f, no SSR inflation)
        assertEquals(0.08f, com.luminagallery.drive.data.repository.ai.PetVisualEmbeddingEngine.MASKED_PATCH_POOL_WEIGHT, 1e-4f)
        assertEquals(
            0.835f,
            PetRecognitionEngine.singletonThresholdFor(PetRecognitionEngine.PET_DINOV2_BASE_EMBEDDING_DIM, PetRecognitionEngine.PetSpecies.DOG),
            1e-4f
        )
        assertEquals(
            0.795f,
            PetRecognitionEngine.clusterThresholdFor(PetRecognitionEngine.PET_DINOV2_BASE_EMBEDDING_DIM, PetRecognitionEngine.PetSpecies.DOG),
            1e-4f
        )
    }

    @Test
    fun v2313ForensicAudit_rescuesGroupsProfilesPetsAndPreservesBystanderAndHardNegativeGuards() {
        // 1. Seated birthday-party table group (`grp-036`): closest depth kids + 3rd table kid + clown profile survive PB3
        val grp036Faces = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.02f, 0.60f, 0.085f, 0.74f),
                sharpnessScore = 10.1f, edgeAcuityScore = 21.3f, matchedPersonHeight = 0.34f,
                absEulerY = 46.6f, aiSubjectSaliency = 0.00f, relMaxDim = 0.080f,
                scenePersonCount = 17, aiDepthScore = 0.84f, rawFeatureNorm = 26.0f, yoloPersonScore = 0.88f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.12f, 0.60f, 0.18f, 0.69f),
                sharpnessScore = 12.5f, edgeAcuityScore = 25.0f, matchedPersonHeight = 0.25f,
                absEulerY = 42.5f, aiSubjectSaliency = 0.00f, relMaxDim = 0.068f,
                scenePersonCount = 17, aiDepthScore = 0.70f, rawFeatureNorm = 23.7f, yoloPersonScore = 0.80f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 2, box = PersonMemoryEngine.FaceBox(0.24f, 0.49f, 0.298f, 0.58f),
                sharpnessScore = 20.4f, edgeAcuityScore = 22.8f, matchedPersonHeight = 0.28f,
                absEulerY = 50.2f, aiSubjectSaliency = 0.04f, relMaxDim = 0.064f,
                scenePersonCount = 17, aiDepthScore = 0.47f, rawFeatureNorm = 26.2f, yoloPersonScore = 0.86f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 3, box = PersonMemoryEngine.FaceBox(0.17f, 0.15f, 0.214f, 0.23f),
                sharpnessScore = 16.3f, edgeAcuityScore = 27.6f, matchedPersonHeight = 0.49f,
                absEulerY = 57.5f, aiSubjectSaliency = 0.00f, relMaxDim = 0.052f,
                scenePersonCount = 17, aiDepthScore = 0.30f, rawFeatureNorm = 21.5f, yoloPersonScore = 0.86f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 4, box = PersonMemoryEngine.FaceBox(0.60f, 0.25f, 0.665f, 0.36f),
                sharpnessScore = 22.0f, edgeAcuityScore = 44.0f, matchedPersonHeight = 0.48f,
                absEulerY = 8.0f, aiSubjectSaliency = 0.82f, relMaxDim = 0.072f,
                scenePersonCount = 17, aiDepthScore = 0.52f, rawFeatureNorm = 25.0f, yoloPersonScore = 0.90f
            )
        )
        val grp036Tiers = FaceClusteringEngine.classifyFaceSalience(grp036Faces)
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, grp036Tiers[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, grp036Tiers[1])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, grp036Tiers[2])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, grp036Tiers[3])

        // 2. Adversarial bystander control: small stranger behind a huge close-up selfie stays BACKGROUND_PASSERBY
        val selfiePlusStranger = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.25f, 0.15f, 0.50f, 0.52f),
                sharpnessScore = 28.0f, edgeAcuityScore = 54.0f, matchedPersonHeight = 0.85f,
                absEulerY = 5.0f, aiSubjectSaliency = 0.96f, relMaxDim = 0.31f,
                scenePersonCount = 2, aiDepthScore = 0.92f, rawFeatureNorm = 28.0f, yoloPersonScore = 0.96f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.76f, 0.30f, 0.815f, 0.38f),
                sharpnessScore = 22.0f, edgeAcuityScore = 44.0f, matchedPersonHeight = 0.40f,
                absEulerY = 12.0f, aiSubjectSaliency = 0.01f, relMaxDim = 0.064f,
                scenePersonCount = 2, aiDepthScore = 0.15f, rawFeatureNorm = 24.0f, yoloPersonScore = 0.85f
            )
        )
        assertEquals(
            "Small low-saliency distant stranger behind a 25% selfie must stay BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            FaceClusteringEngine.classifyFaceSalience(selfiePlusStranger)[1]
        )

        // 3. `ang-018` foreground driver (sal=1.0, dep=0.90, pH=0.54, norm=23.4, sharp=7.4) is NOT dropped as tinyStray
        val ang018Faces = listOf(
            FaceClusteringEngine.FaceSalienceInput(
                index = 0, box = PersonMemoryEngine.FaceBox(0.29f, 0.32f, 0.33f, 0.41f),
                sharpnessScore = 7.4f, edgeAcuityScore = 17.5f, matchedPersonHeight = 0.54f,
                absEulerY = 55.3f, aiSubjectSaliency = 1.00f, relMaxDim = 0.056f,
                scenePersonCount = 2, aiDepthScore = 0.90f, rawFeatureNorm = 23.4f, yoloPersonScore = 0.92f
            ),
            FaceClusteringEngine.FaceSalienceInput(
                index = 1, box = PersonMemoryEngine.FaceBox(0.60f, 0.25f, 0.65f, 0.35f),
                sharpnessScore = 24.0f, edgeAcuityScore = 48.0f, matchedPersonHeight = 0.60f,
                absEulerY = 10.0f, aiSubjectSaliency = 0.95f, relMaxDim = 0.068f,
                scenePersonCount = 2, aiDepthScore = 0.85f, rawFeatureNorm = 26.0f, yoloPersonScore = 0.95f
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, FaceClusteringEngine.classifyFaceSalience(ang018Faces)[0])

        // 4. Crisp 15x20 corroborated large-group back-row face (`hotel14`) & crisp side-profile driver (`ang-001`) pass blur gate
        assertFalse(
            "Razor-sharp 15x20 confirmed large-group face (sharp=87.4, edge=91.8) must pass blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 15f, faceHeightPx = 20f, imageWidthPx = 1024f, imageHeightPx = 576f,
                sharpnessScore = 87.4f, contrastScore = 35.3f, edgeAcuityScore = 91.8f,
                isGroupPhoto = true, isConfirmedForegroundSubject = true
            )
        )
        assertFalse(
            "Crisp foreground side-profile driver (`ang-001`, sharp=13.1, c=40.8, edge=26.0, minAx=8.4) must pass directional smear guard",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 84f, faceHeightPx = 145f, imageWidthPx = 1024f, imageHeightPx = 714f,
                sharpnessScore = 13.1f, contrastScore = 40.8f, edgeAcuityScore = 26.0f,
                minAxisEdgeAcuity = 8.4f, maxAxisEdgeAcuity = 24.3f,
                isGroupPhoto = true, isConfirmedForegroundSubject = true
            )
        )

        // 5. Full-body 55-64 deg profiles (`grp-022[5], grp-033[0], grp-036[3]`) promote cleanly while ear-only blobs stay blocked
        assertTrue(
            FaceClusteringEngine.shouldPromoteCorroboratedThreeQuarterFace(
                absEulerY = 64.1f, relWidth = 0.040f, maxRelWidth = 0.070f, minSidePx = 36f,
                yoloPersonScore = 0.95f, confirmedFace = true, aiSubjectSaliency = 1.00f,
                juryRealHumanProb = 0.72f, rawFeatureNorm = 19.1f, isFlagshipR50OrR100 = true,
                isBackgroundPasserby = false, isPosedGroupMember = true, scrfdConfidence = 0.76f,
                relHeight = 0.110f, matchedPersonHeight = 0.90f
            )
        )

        // 6. Pets: Persian cat w/ ML Kit wildlife noise, rabbit & guinea pig in hay pen, tight-confirmed DOG->GUINEA_PIG (w=DOG), and CAT->GUINEA_PIG locked
        val persianProbs = FloatArray(1000).apply { this[283] = 0.81f /* Persian cat */; this[24] = 0.12f /* great grey owl bleed */ }
        val persianDet = PetRecognitionEngine.detectDomesticPet(
            probs = persianProbs, analysis = AnimalTaxonomy.analyze(persianProbs),
            mlKitLabels = listOf("Lion" to 0.80f, "Cat" to 0.95f),
            isLocalizedCrop = true, semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.77f, deferWildToJury = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, persianDet?.species)

        val rabbitProbs = FloatArray(1000).apply { this[330] = 0.50f /* wood rabbit */ }
        val rabbitDet = PetRecognitionEngine.detectDomesticPet(
            probs = rabbitProbs, analysis = AnimalTaxonomy.analyze(rabbitProbs),
            mlKitLabels = listOf("Pasture" to 0.70f, "Cat" to 0.90f),
            isLocalizedCrop = true, deferWildToJury = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.RABBIT, rabbitDet?.species)

        val gpProbs = FloatArray(1000).apply { this[338] = 0.59f /* guinea pig */ }
        val gpDet = PetRecognitionEngine.detectDomesticPet(
            probs = gpProbs, analysis = AnimalTaxonomy.analyze(gpProbs),
            mlKitLabels = listOf("Cat" to 0.96f, "Pet" to 0.85f),
            isLocalizedCrop = true, deferWildToJury = true
        )
        assertEquals(PetRecognitionEngine.PetSpecies.GUINEA_PIG, gpDet?.species)

        val tightGpWideDogVerdict = SubjectVerificationJury.PetVerdict(
            domesticPetProb = 0.93f, claimedSpeciesProb = 0.02f,
            topNonPet = SubjectVerificationJury.PetConcept.FARM_ANIMAL, topNonPetProb = 0.02f,
            reject = false, reason = "accept",
            resolvedDomesticConcept = SubjectVerificationJury.PetConcept.GUINEA_PIG, resolvedDomesticProb = 0.87f,
            runnerUpDomesticConcept = SubjectVerificationJury.PetConcept.SMALL_PET, runnerUpDomesticProb = 0.03f,
            winnerVsRunnerUpRawMargin = 0.030f, winnerVsClaimedRawMargin = 0.035f,
            tightTopDomesticConcept = SubjectVerificationJury.PetConcept.GUINEA_PIG,
            wideTopDomesticConcept = SubjectVerificationJury.PetConcept.DOG,
            domesticConceptProbs = mapOf(
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.87f,
                SubjectVerificationJury.PetConcept.SMALL_PET to 0.03f,
                SubjectVerificationJury.PetConcept.DOG to 0.02f
            )
        )
        assertEquals(
            "Overwhelming tight-confirmed 87% GUINEA_PIG (w=DOG from cluttered hutch) must correct DOG -> GUINEA_PIG",
            PetRecognitionEngine.PetSpecies.GUINEA_PIG,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.DOG, tightGpWideDogVerdict, true)
        )
        assertEquals(
            "CAT -> GUINEA_PIG must stay strictly locked when wide view disagrees!",
            PetRecognitionEngine.PetSpecies.CAT,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.CAT, tightGpWideDogVerdict, true)
        )
    }
    @Test
    fun `group blur recovery requires readable detail on both axes`() {
        assertTrue(FaceClusteringEngine.hasReadableGroupFaceDetail(41f, 9f, 25.1f, 30.8f, 14f, 28.7f))
        assertTrue(FaceClusteringEngine.hasReadableGroupFaceDetail(44f, 8.7f, 22.5f, 28.9f, 13.9f, 26.4f))
        assertFalse(FaceClusteringEngine.hasReadableGroupFaceDetail(44f, 8.7f, 22.5f, 28.9f, 11f, 36f))
        assertFalse(FaceClusteringEngine.hasReadableGroupFaceDetail(27f, 9f, 25.1f, 30.8f, 14f, 28.7f))
        assertFalse(FaceClusteringEngine.hasReadableGroupFaceDetail(44f, 5f, 25.1f, 30.8f, 14f, 28.7f))
    }

    @Test
    fun `poster layout suppression needs a page cue and small portraits without a foreground subject`() {
        val printedFaces = List(8) { index ->
            val x = 0.1f + index * 0.10f
            FaceClusteringEngine.FaceSalienceInput(
                index = index,
                box = PersonMemoryEngine.FaceBox(x, 0.20f, x + 0.05f, 0.28f),
                matchedPersonHeight = 0.19f,
                aiSubjectSaliency = 0.03f
            )
        }
        val poster = listOf("Poster" to 0.83f, "News" to 0.62f)
        val strongerPageCue = listOf("Poster" to 0.78f, "News" to 0.76f)
        assertTrue(FaceClusteringEngine.isPrintedPortraitLayout(poster, printedFaces))
        assertTrue(FaceClusteringEngine.isPrintedPortraitLayout(strongerPageCue, printedFaces))
        assertFalse(FaceClusteringEngine.isPrintedPortraitLayout(
            listOf("Poster" to 0.78f, "News" to 0.62f), printedFaces
        ))
        assertFalse(FaceClusteringEngine.isPrintedPortraitLayout(poster.take(1), printedFaces))
        val foreground = printedFaces.first().copy(
            box = PersonMemoryEngine.FaceBox(0.39f, 0.30f, 0.52f, 0.51f),
            matchedPersonHeight = 0.70f,
            aiSubjectSaliency = 0.81f
        )
        assertFalse(FaceClusteringEngine.isPrintedPortraitLayout(poster, printedFaces + foreground))
        assertFalse(FaceClusteringEngine.isPrintedPortraitLayout(strongerPageCue, printedFaces + foreground))
    }

    @Test
    fun `seated guests can form a group behind a close face`() {
        fun guest(index: Int, x: Float, y: Float, width: Float, depth: Float, yaw: Float = 12f) =
            FaceClusteringEngine.FaceSalienceInput(
                index = index,
                box = PersonMemoryEngine.FaceBox(x, y, x + width, y + width * 1.6f),
                sharpnessScore = 13f,
                edgeAcuityScore = 26f,
                matchedPersonHeight = 0.60f,
                aiDepthScore = depth,
                absEulerY = yaw,
                rawFeatureNorm = 23f,
                yoloPersonScore = 0.89f
            )
        val nearFace = guest(0, 0.79f, 0.25f, 0.20f, 0.96f)
        val guests = listOf(
            guest(1, 0.02f, 0.41f, 0.08f, 0.29f, yaw = 55f),
            guest(2, 0.21f, 0.47f, 0.07f, 0.20f),
            guest(3, 0.43f, 0.48f, 0.04f, 0.03f)
        )
        val distantBystander = guest(4, 0.38f, 0.28f, 0.035f, 0.01f)
        assertEquals(setOf(1, 2, 3), FaceClusteringEngine.seatedGroupPeerIndices(guests + nearFace + distantBystander))
        assertTrue(FaceClusteringEngine.seatedGroupPeerIndices(guests.take(2) + nearFace).isEmpty())
        assertTrue(FaceClusteringEngine.hasDiningSceneCue(listOf("Tableware" to 0.89f)))
        assertFalse(FaceClusteringEngine.hasDiningSceneCue(listOf("Crowd" to 0.99f, "Meal" to 0.40f)))
    }

    @Test
    fun `small standing subjects require coherent posed peers`() {
        val row = (0..5).map { index ->
            val x = 0.21f + index * 0.09f
            val y = 0.40f + (index % 2) * 0.028f
            FaceClusteringEngine.FaceSalienceInput(
                index = index, box = PersonMemoryEngine.FaceBox(x, y, x + 0.023f, y + 0.034f),
                sharpnessScore = 70f, edgeAcuityScore = 64f, matchedPersonHeight = 0.36f,
                absEulerY = 8f, aiSubjectSaliency = 0.94f, scenePersonCount = 8, aiDepthScore = 0.66f,
                rawFeatureNorm = 23f, yoloPersonScore = 0.69f
            )
        }
        val bystander = row.first().copy(index = 6, aiDepthScore = 0.47f, aiSubjectSaliency = 0.53f)
        val poster = row.first().copy(index = 7, matchedPersonHeight = 0.16f)
        assertEquals((0..5).toSet(), FaceClusteringEngine.standingGroupPeerIndices(row + bystander + poster))
        assertTrue(FaceClusteringEngine.standingGroupPeerIndices(row.take(3)).isEmpty())
    }

    @Test
    fun `seated front row joins a verified crowd portrait while isolated faces stay out`() {
        fun face(index: Int, x: Float, y: Float, depth: Float = 0.30f) =
            FaceClusteringEngine.FaceSalienceInput(
                index = index,
                box = PersonMemoryEngine.FaceBox(x - 0.012f, y - 0.018f, x + 0.012f, y + 0.018f),
                sharpnessScore = 22f,
                edgeAcuityScore = 38f,
                matchedPersonHeight = 0.23f,
                absEulerY = 10f,
                aiSubjectSaliency = 0.90f,
                scenePersonCount = 18,
                aiDepthScore = depth,
                rawFeatureNorm = 24f,
                yoloPersonScore = 0.71f
            )
        val group = List(18) { i -> face(i, 0.27f + 0.087f * (i % 6), 0.29f + 0.075f * (i / 6)) }
        val front = List(5) { i -> face(20 + i, 0.22f + 0.12f * i, 0.58f - 0.008f * i) }
            .map { if (it.index == 21) it.copy(sharpnessScore = 11f) else it }
        val isolated = face(30, 0.90f, 0.59f)
        val differentDepth = face(31, 0.74f, 0.57f, depth = 0.73f)
        val peers = FaceClusteringEngine.crowdedPortraitPeerIndices(group + front + isolated + differentDepth)
        assertTrue(peers.containsAll(front.map { it.index }))
        assertFalse(isolated.index in peers)
        assertFalse(differentDepth.index in peers)
        assertFalse(front[1].index in FaceClusteringEngine.crowdedPortraitPeerIndices(group + front[1]))
        val verified = group + front[1]
        val layout = group + front.map { face ->
            if (face.index == front[1].index) face
            else face.copy(yoloPersonScore = 0.35f, matchedPersonHeight = 0.12f)
        }
        val recovered = FaceClusteringEngine.crowdedPortraitPeerIndices(verified, layout + isolated)
        assertTrue(front[1].index in recovered)
        assertFalse(isolated.index in recovered)
    }

    @Test
    fun `corroborated small face links only with strong visual evidence`() {
        val query = FloatArray(512).also { it[0] = 1f }
        val high = FaceClusteringEngine.ClusterCandidate("high", query, 1, false)
        val weak = FaceClusteringEngine.ClusterCandidate("weak", FloatArray(512).also { it[0] = 0.60f; it[1] = 0.80f }, 1, false)
        val face = FaceClusteringEngine.PhotoFaceForAssignment(1, query, 0.7f, isUnclearBlurryOnly = true,
            allowStrongUnnamedSingleton = true)
        assertEquals("high", FaceClusteringEngine.assignPhotoFacesToClusters(listOf(face), listOf(high, weak))[1]?.personId)
        assertTrue(FaceClusteringEngine.assignPhotoFacesToClusters(listOf(face), listOf(weak)).isEmpty())
        assertTrue(FaceClusteringEngine.assignPhotoFacesToClusters(listOf(face), listOf(high, high.copy(personId = "rival"))).isEmpty())
    }

    @Test
    fun `shadow recovery distinguishes bilateral detail from a smeared dark crop`() {
        assertTrue(FaceClusteringEngine.hasReadableShadowDetail(48f, 5.3f, 7.4f, 10.4f, 6.4f, 8.3f))
        assertFalse(FaceClusteringEngine.hasReadableShadowDetail(48f, 5.3f, 7.4f, 10.4f, 4f, 12f))
        assertFalse(FaceClusteringEngine.hasReadableShadowDetail(48f, 2f, 7.4f, 10.4f, 6.4f, 8.3f))
    }

    @Test
    fun animalInstanceNms_collapsesSplitCatHeadWhilePreservingAdjacentPets() {
        // 1. Single cat emitted as overlapping full body + head sub-box (high containment, moderate IoU):
        //    MUST collapse before mutual mask carving splits the cat into two boxes!
        assertTrue(
            "Head duplicate inside full-body cat box must be suppressed before mask carving",
            SemanticSegmentationEngine.shouldSuppressDuplicateAnimalInstance(
                sameClass = true,
                boxIou = 0.457f,
                boxContainment = 0.916f,
                maskIou = 0.42f,
                maskContainment = 0.88f
            )
        )

        // 2. Two adjacent side-by-side lorikeets with modest box overlap and low mask overlap: BOTH survive
        assertFalse(
            "Side-by-side lorikeets with separate silhouettes must stay distinct",
            SemanticSegmentationEngine.shouldSuppressDuplicateAnimalInstance(
                sameClass = true,
                boxIou = 0.213f,
                boxContainment = 0.367f,
                maskIou = 0.08f,
                maskContainment = 0.12f
            )
        )

        // 3. Two cuddling cats overlapping significantly in bounding box (~50%) but mostly disjoint in mask:
        assertFalse(
            "Cuddling cats with low maskIoU and low maskContainment must both stay",
            SemanticSegmentationEngine.shouldSuppressDuplicateAnimalInstance(
                sameClass = true,
                boxIou = 0.50f,
                boxContainment = 0.54f,
                maskIou = 0.08f,
                maskContainment = 0.14f
            )
        )

        // 4. Verify pixel-space computeTwoMaskedBoxesOverlap distinguishes contained head mask vs side-by-side masks
        val fullCatMask = FloatArray(10 * 10) { 0.85f }
        val headCatMask = FloatArray(10 * 10) { 0.90f }
        val fullCatBox = PersonMemoryEngine.FaceBox(0.44f, 0.39f, 1.00f, 0.65f)
        val headCatBox = PersonMemoryEngine.FaceBox(0.44f, 0.41f, 0.74f, 0.66f)
        val (splitIoU, splitContainment) = SemanticSegmentationEngine.computeTwoMaskedBoxesOverlap(
            boxA = fullCatBox, maskA = fullCatMask, wA = 10, hA = 10,
            boxB = headCatBox, maskB = headCatMask, wB = 10, hB = 10
        )
        assertTrue("Contained head mask must report high maskContainment ($splitContainment)", splitContainment >= 0.80f)
        assertTrue("Expected moderate maskIoU < 0.75 ($splitIoU)", splitIoU in 0.35f..0.75f)
    }

    @Test
    fun petCandidatesAndDedup_skipsMergedMultiPetMlKitBoxAndCollapsesMaskedSubPart() {
        val bird1 = PersonMemoryEngine.FaceBox(0.38f, 0.38f, 0.58f, 0.51f)
        val bird2 = PersonMemoryEngine.FaceBox(0.51f, 0.35f, 0.66f, 0.53f)
        val mergedMlKitBox = PersonMemoryEngine.FaceBox(0.32f, 0.35f, 0.68f, 0.55f)
        val nonSemanticRabbitBox = PersonMemoryEngine.FaceBox(0.05f, 0.55f, 0.28f, 0.78f)
        val regions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 1024,
            imageHeight = 1500,
            mlKitObjectBoxes = listOf(mergedMlKitBox, nonSemanticRabbitBox),
            humanFaceBoxes = emptyList(),
            wholeAnimal = null,
            semanticAnimalBoxes = listOf(bird1, bird2)
        )
        assertEquals(3, regions.size)
        assertFalse(
            "Merged ML Kit box covering >= 2 YOLO semantic pets must be skipped: $regions",
            regions.any { !it.fromSemanticMask && it.box.left < 0.35f && it.box.right > 0.65f }
        )
        assertTrue(
            "Distinct non-semantic ML Kit box beside a semantic pet must still be kept: $regions",
            regions.any { !it.fromSemanticMask && it.box.left < 0.08f }
        )

        data class MaskedDummyPet(
            val id: String,
            val species: PetRecognitionEngine.PetSpecies,
            val box: PersonMemoryEngine.FaceBox,
            val score: Float,
            val fromSemantic: Boolean,
            val mask: FloatArray? = FloatArray(100) { 0.85f }
        )
        val dedupedBirds = PetRecognitionEngine.deduplicatePetDetections(
            items = listOf(
                MaskedDummyPet("mergedMl", PetRecognitionEngine.PetSpecies.BIRD, mergedMlKitBox, 0.99f, fromSemantic = false, mask = null),
                MaskedDummyPet("yoloLeft", PetRecognitionEngine.PetSpecies.BIRD, bird1, 0.85f, fromSemantic = true),
                MaskedDummyPet("yoloRight", PetRecognitionEngine.PetSpecies.BIRD, bird2, 0.88f, fromSemantic = true)
            ),
            boxOf = { it.box },
            speciesOf = { it.species },
            scoreOf = { it.score },
            isSemanticMaskOf = { it.fromSemantic }
        )
        assertEquals("Both individual YOLO birds must survive while merged non-semantic ML box is dropped", 2, dedupedBirds.size)
        assertTrue(dedupedBirds.all { it.fromSemantic })

        val fullCat = MaskedDummyPet("fullCat", PetRecognitionEngine.PetSpecies.CAT, PersonMemoryEngine.FaceBox(0.44f, 0.39f, 1.00f, 0.65f), 0.92f, true)
        val headCat = MaskedDummyPet("headCat", PetRecognitionEngine.PetSpecies.CAT, PersonMemoryEngine.FaceBox(0.44f, 0.41f, 0.74f, 0.66f), 0.78f, true)
        val dedupedCat = PetRecognitionEngine.deduplicatePetDetections(
            items = listOf(fullCat, headCat),
            boxOf = { it.box },
            speciesOf = { it.species },
            scoreOf = { it.score },
            maskIoUProvider = { a, b ->
                SemanticSegmentationEngine.computeTwoMaskedBoxesOverlap(
                    a.box, a.mask!!, 10, 10, b.box, b.mask!!, 10, 10
                ).first
            },
            maskContainmentProvider = { a, b ->
                SemanticSegmentationEngine.computeTwoMaskedBoxesOverlap(
                    a.box, a.mask!!, 10, 10, b.box, b.mask!!, 10, 10
                ).second
            },
            isSemanticMaskOf = { it.fromSemantic }
        )
        assertEquals("Contained cat head sub-part must collapse into full cat detection", 1, dedupedCat.size)
        assertEquals("fullCat", dedupedCat.single().id)
    }

    @Test
    fun petJury_dualDetectorClutterGuard_rescuesFeedingParrotsWhileRejectingToysWildAndNoise() {
        fun petScores(vararg pairs: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray =
            FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.01f }.apply {
                for ((c, v) in pairs) this[c.ordinal] = v
            }

        // Exact SigLIP 2 scores from feeding Rainbow Lorikeets (Bird 2: PERSON clutter, Bird 3: NO_ANIMAL cup clutter)
        val bird3Tight = petScores(
            SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0858f,
            SubjectVerificationJury.PetConcept.PERSON to 0.0765f,
            SubjectVerificationJury.PetConcept.PET_BIRD to 0.0631f,
            SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0516f
        )
        val bird3WideNoise = petScores(
            SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.090f,
            SubjectVerificationJury.PetConcept.PERSON to 0.082f,
            SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.061f,
            SubjectVerificationJury.PetConcept.PET_BIRD to 0.052f
        )
        val uncorroboratedBird3 = SubjectVerificationJury.judgePet(
            tightScores = bird3Tight,
            wideScores = bird3WideNoise,
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = false
        )
        assertTrue("Without dual detector confirmation, NO_ANIMAL-heavy crop stays rejected", uncorroboratedBird3.reject)

        val dualBird3 = SubjectVerificationJury.judgePet(
            tightScores = bird3Tight,
            wideScores = bird3WideNoise,
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertFalse("Dual YOLO+EfficientNet confirmed parrot with silver cup clutter must be rescued: $dualBird3", dualBird3.reject)
        assertEquals("accept-dual-clutter", dualBird3.reason)
        assertEquals(SubjectVerificationJury.PetConcept.PET_BIRD, dualBird3.resolvedDomesticConcept)
        assertEquals(
            PetRecognitionEngine.PetSpecies.BIRD,
            SubjectVerificationJury.resolveCorrectedPetSpecies(PetRecognitionEngine.PetSpecies.BIRD, dualBird3, detectorCorroboratesClaimed = true)
        )

        val bird2Tight = petScores(
            SubjectVerificationJury.PetConcept.PERSON to 0.0761f,
            SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0753f,
            SubjectVerificationJury.PetConcept.PET_BIRD to 0.0588f,
            SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0526f
        )
        val dualBird2 = SubjectVerificationJury.judgePet(
            tightScores = bird2Tight,
            wideScores = bird3WideNoise,
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertFalse("Dual-confirmed bird perched on gloved arm must be rescued: $dualBird2", dualBird2.reject)

        // Exact SigLIP 2 scores from user_birds3_bottom & user_birds2hi_left (LogSumExp vs mean asymmetry on TOY):
        val b3BottomRescued = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0838f,
                SubjectVerificationJury.PetConcept.PERSON to 0.0779f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.0510f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0517f,
                SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.0456f,
                SubjectVerificationJury.PetConcept.WILD_ZOO_ANIMAL to 0.0209f,
                SubjectVerificationJury.PetConcept.MONKEY to 0.0191f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.0856f,
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0852f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.0546f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0519f
            ),
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertFalse("user_birds3_bottom confirmed by YOLO+Eff with fusedBird > fusedToy must be rescued: $b3BottomRescued", b3BottomRescued.reject)
        assertEquals("accept-dual-clutter", b3BottomRescued.reason)

        val b2HiLeftRescued = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0850f,
                SubjectVerificationJury.PetConcept.PERSON to 0.0815f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.0605f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0589f,
                SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.0477f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0880f,
                SubjectVerificationJury.PetConcept.PERSON to 0.0774f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.0708f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0610f
            ),
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertFalse("user_birds2hi_left confirmed by YOLO+Eff must be rescued: $b2HiLeftRescued", b2HiLeftRescued.reject)
        assertEquals("accept-dual-clutter", b2HiLeftRescued.reason)

        // Negative safety controls MUST stay rejected even when strongDualDetectorConfirmation = true:
        val heldPlushToy = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.132f,
                SubjectVerificationJury.PetConcept.DOG to 0.095f,
                SubjectVerificationJury.PetConcept.PERSON to 0.110f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.140f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.125f,
                SubjectVerificationJury.PetConcept.DOG to 0.070f
            ),
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Held plush toy must STILL be rejected even with strongDualDetectorConfirmation", heldPlushToy.reject)

        val b3BottomStretchRescued = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0884f,
                SubjectVerificationJury.PetConcept.PERSON to 0.0749f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.0480f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0480f,
                SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.0459f,
                SubjectVerificationJury.PetConcept.WILD_ZOO_ANIMAL to 0.0198f,
                SubjectVerificationJury.PetConcept.MONKEY to 0.0206f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.0814f,
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.0795f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.0580f,
                SubjectVerificationJury.PetConcept.GUINEA_PIG to 0.0590f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.0518f,
                SubjectVerificationJury.PetConcept.FARM_ANIMAL to 0.0448f
            ),
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertFalse("Feeding lorikeet at OOD-safe dual floor with wTop=GUINEA_PIG must be rescued: $b3BottomStretchRescued", b3BottomStretchRescued.reject)
        assertEquals("accept-dual-clutter", b3BottomStretchRescued.reason)

        val fusedToyBeatsBird = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.083f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.051f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.059f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.084f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.052f,
                SubjectVerificationJury.PetConcept.TOY_OR_STATUE to 0.059f
            ),
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Toy beating claimed species in fused score must stay rejected", fusedToyBeatsBird.reject)

        val wildSceneBird = SubjectVerificationJury.judgePet(
            tightScores = bird3Tight,
            wideScores = bird3WideNoise,
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            hasLivestockOrZooInScene = true,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Livestock/zoo scene must NEVER trigger dual-clutter bypass", wildSceneBird.reject)

        val oodNoise = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.080f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.044f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.082f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.046f
            ),
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Low OOD cosine (< 0.045 tight / < 0.050 best) must stay rejected even with dual confirmation", oodNoise.reject)

        val wildBirdThreat = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.085f,
                SubjectVerificationJury.PetConcept.PET_BIRD to 0.068f,
                SubjectVerificationJury.PetConcept.WILD_ZOO_ANIMAL to 0.066f
            ),
            wideScores = bird3WideNoise,
            claimed = SubjectVerificationJury.PetConcept.PET_BIRD,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Wild-animal threat must block dual-clutter rescue", wildBirdThreat.reject)
    }

    @Test
    fun matchedPersonHeight_anatomicalFit_blocksForegroundCoatHijackAndHardensStageScreenBystander() {
        // 1. User 2-lorikeet photo: distant background girl overlapped by giant foreground black coat!
        val bgGirlFace = PersonMemoryEngine.FaceBox(0.763f, 0.183f, 0.810f, 0.221f)
        val girlOwnBody = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.695f, 0.163f, 0.869f, 0.480f),
            score = 0.902f
        )
        val foregroundCoatArm = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.544f, 0.198f, 0.993f, 0.993f),
            score = 0.734f
        )
        val resolvedHeight = SemanticSegmentationEngine.matchedPersonHeightForFace(
            faceBox = bgGirlFace,
            persons = listOf(girlOwnBody, foregroundCoatArm)
        )
        assertEquals(
            "Anatomical head-to-body fit must select girl's own body (0.317), never foreground coat (0.795)",
            0.317f,
            resolvedHeight,
            0.005f
        )

        val girlSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = bgGirlFace,
                    sharpnessScore = 18f,
                    ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    matchedPersonHeight = resolvedHeight,
                    absEulerY = 12f,
                    aiSubjectSaliency = 0.005f,
                    maskForegroundFraction = 0.09f,
                    relMaxDim = 0.045f,
                    hasNoForegroundSubject = false,
                    scenePersonCount = 2,
                    aiDepthScore = 0.053f,
                    sceneForegroundDepth = 0.827f
                )
            )
        )
        assertEquals(
            "Background child behind close-up foreground pets must become BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            girlSalience[0]
        )

        // 2. Stage concert LED screen guy with slight U2-Net-P saliency bleed near foreground shoulders:
        val fgWomanBox = PersonMemoryEngine.FaceBox(0.45f, 0.64f, 0.59f, 0.88f)
        val screenGuyFace = PersonMemoryEngine.FaceBox(0.235f, 0.290f, 0.275f, 0.373f)
        val screenProjectionBody = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.180f, 0.279f, 0.289f, 0.766f),
            score = 0.648f
        )
        val standingGuyBody = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.261f, 0.156f, 0.487f, 0.998f),
            score = 0.836f
        )
        val screenMatchedH = SemanticSegmentationEngine.matchedPersonHeightForFace(
            faceBox = screenGuyFace,
            persons = listOf(screenProjectionBody, standingGuyBody)
        )
        assertEquals(
            "Screen face must match its centered torso (0.487) rather than neighboring foreground person (0.842)",
            0.487f,
            screenMatchedH,
            0.005f
        )
        val stageSalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0,
                    box = fgWomanBox,
                    sharpnessScore = 24f,
                    matchedPersonHeight = 0.36f,
                    aiSubjectSaliency = 0.88f,
                    relMaxDim = 0.19f,
                    scenePersonCount = 4,
                    aiDepthScore = 0.82f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1,
                    box = screenGuyFace,
                    sharpnessScore = 15f,
                    matchedPersonHeight = screenMatchedH,
                    aiSubjectSaliency = 0.22f,
                    relMaxDim = 0.055f,
                    scenePersonCount = 4,
                    aiDepthScore = 0.04f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, stageSalience[0])
        assertEquals(
            "Extreme depth-separated LED screen face with minor saliency bleed must stay BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            stageSalience[1]
        )

        // 3. Positive human controls MUST remain PRIMARY_SUBJECT:
        //    (a) Full-body standing adult (heightRatio ~ 8.5x, centered)
        val standingAdultFace = PersonMemoryEngine.FaceBox(0.46f, 0.14f, 0.54f, 0.22f)
        val standingAdultBody = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.38f, 0.12f, 0.62f, 0.80f),
            score = 0.92f
        )
        assertEquals(
            0.68f,
            SemanticSegmentationEngine.matchedPersonHeightForFace(standingAdultFace, listOf(standingAdultBody)),
            0.005f
        )
        //    (b) Held child at foreground depth next to foreground parent
        val parentBox = PersonMemoryEngine.FaceBox(0.32f, 0.25f, 0.48f, 0.44f)
        val heldChildBox = PersonMemoryEngine.FaceBox(0.50f, 0.38f, 0.56f, 0.46f)
        val familySalience = FaceClusteringEngine.classifyFaceSalience(
            listOf(
                FaceClusteringEngine.FaceSalienceInput(
                    index = 0, box = parentBox, sharpnessScore = 28f, matchedPersonHeight = 0.72f,
                    aiSubjectSaliency = 0.92f, relMaxDim = 0.18f, scenePersonCount = 2, aiDepthScore = 0.80f
                ),
                FaceClusteringEngine.FaceSalienceInput(
                    index = 1, box = heldChildBox, sharpnessScore = 24f, ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
                    matchedPersonHeight = 0.36f, aiSubjectSaliency = 0.12f, relMaxDim = 0.07f, scenePersonCount = 2, aiDepthScore = 0.76f
                )
            )
        )
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, familySalience[0])
        assertEquals(FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, familySalience[1])
    }

    @Test
    fun onnxRuntimeSupport_optimalInferenceThreadsScalesAcrossCores() {
        assertEquals(1, OnnxRuntimeSupport.optimalInferenceThreads(1))
        assertEquals(2, OnnxRuntimeSupport.optimalInferenceThreads(2))
        assertEquals(2, OnnxRuntimeSupport.optimalInferenceThreads(3))
        assertEquals(4, OnnxRuntimeSupport.optimalInferenceThreads(4))
        assertEquals(4, OnnxRuntimeSupport.optimalInferenceThreads(8))
    }

    @Test
    fun semanticEmbeddingCodec_unrolledScoringMatchesScalarReference() {
        val rng = java.util.Random(42)
        // 1. Non-multiple-of-4 vector (13-d): tail loop correctness for computeInt8InvNorm + dotQueryAgainstInt8
        val query13 = FloatArray(13) { (rng.nextFloat() - 0.5f) * 2f }
        val blob13 = ByteArray(13) { (rng.nextInt(240) - 120).toByte() }
        var refDot13 = 0f
        var refNormSq13 = 0f
        for (i in 0 until 13) {
            val b = blob13[i].toFloat()
            refDot13 += query13[i] * b
            refNormSq13 += b * b
        }
        val refInvNorm13 = 1f / kotlin.math.sqrt(refNormSq13)
        assertEquals(refInvNorm13, SemanticEmbeddingCodec.computeInt8InvNorm(blob13), 1e-5f)
        assertEquals(refDot13, SemanticEmbeddingCodec.dotQueryAgainstInt8(query13, blob13), 1e-4f)

        // 2. Full 768-d SigLIP2 scoreQueryAgainstInt8 + computeHubnessBaselines
        fun makeBlob(dim: Int): ByteArray = ByteArray(dim) { (rng.nextInt(240) - 120).toByte() }
        fun makeUnitQuery(dim: Int): FloatArray = FaceClusteringEngine.l2Normalize(
            FloatArray(dim) { (rng.nextFloat() - 0.5f) * 2f }
        )
        val dim = 768
        val blobs = (0 until 8).associate { idx -> "photo-$idx" to makeBlob(dim) }
        val probes = List(6) { makeUnitQuery(dim) }
        val query = makeUnitQuery(dim)

        for ((_, blob) in blobs) {
            var refDot = 0f
            var refNormSq = 0f
            for (i in 0 until dim) {
                val b = blob[i].toFloat()
                refDot += query[i] * b
                refNormSq += b * b
            }
            val refScore = (refDot / kotlin.math.sqrt(refNormSq)).coerceIn(-1f, 1f)
            assertEquals(refScore, SemanticEmbeddingCodec.scoreQueryAgainstInt8(query, blob), 1e-4f)
        }

        val baselines = SemanticEmbeddingCodec.computeHubnessBaselines(blobs, probes, topK = 4)
        assertEquals(blobs.size, baselines.size)
        for ((id, blob) in blobs) {
            val top4Mean = probes
                .map { probe -> SemanticEmbeddingCodec.scoreQueryAgainstInt8(probe, blob) }
                .sortedDescending()
                .take(4)
                .average()
                .toFloat()
            assertEquals(top4Mean, baselines[id] ?: -99f, 1e-4f)
        }
    }

    @Test
    fun petRecognitionEngine_calibratedDogDinoV2ThresholdsAndInvariantsHold() {
        assertEquals(0.700f, PetRecognitionEngine.PET_DINOV2_SINGLETON_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.660f, PetRecognitionEngine.PET_DINOV2_CLUSTER_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.730f, PetRecognitionEngine.PET_DINOV2_AUTO_CONSOLIDATE_THRESHOLD, 1e-4f)
        assertEquals(0.600f, PetRecognitionEngine.PET_DINOV2_SUGGEST_MERGE_MIN_THRESHOLD, 1e-4f)
        assertEquals(0.62f, PetRecognitionEngine.PET_DINOV2_CONTEXT_VISUAL_FLOOR, 1e-4f)

        // Ensure CAT / BIRD / DINOv2-Base thresholds remain at their calibrated baselines
        assertEquals(0.775f, PetRecognitionEngine.PET_DINOV2_CAT_SINGLETON_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.745f, PetRecognitionEngine.PET_DINOV2_CAT_CLUSTER_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.63f, PetRecognitionEngine.PET_DINOV2_BIRD_SINGLETON_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.59f, PetRecognitionEngine.PET_DINOV2_BIRD_CLUSTER_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.835f, PetRecognitionEngine.PET_DINOV2_BASE_SINGLETON_MATCH_THRESHOLD, 1e-4f)
        assertEquals(0.795f, PetRecognitionEngine.PET_DINOV2_BASE_CLUSTER_MATCH_THRESHOLD, 1e-4f)

        val probs = FloatArray(1000).apply {
            this[160] = 0.85f
            this[200] = 0.10f
        }
        val coat = FloatArray(PetRecognitionEngine.PET_COAT_SLOTS) { (it % 5) * 0.1f + 0.05f }
        val spatial = FloatArray(PetRecognitionEngine.PET_SPATIAL_SLOTS) { (it % 4) * 0.1f + 0.05f }
        val dino = FloatArray(PetRecognitionEngine.PET_DINOV2_VISUAL_SLOTS) { idx ->
            if (idx % 3 == 0) 0.25f else 0.05f
        }
        val vec = PetRecognitionEngine.buildDeepPetEmbedding(
            species = PetRecognitionEngine.PetSpecies.DOG,
            probs = probs,
            coatDescriptor = coat,
            spatialDescriptor = spatial,
            visualEmbedding = dino
        )
        assertEquals(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM, vec.size)
        var normSq = 0f
        for (v in vec) normSq += v * v
        assertEquals(1f, normSq, 1e-3f)
    }

    @Test
    fun petRecognitionEngine_computePetCandidateRegionsDropsDuplicateMlKitBoxAndKeepsMultiPet() {
        val catSemantic = PersonMemoryEngine.FaceBox(0.10f, 0.20f, 0.45f, 0.70f)
        val duplicateMlKit = PersonMemoryEngine.FaceBox(0.09f, 0.19f, 0.46f, 0.72f)
        val singleRegions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 1080,
            imageHeight = 1080,
            mlKitObjectBoxes = listOf(duplicateMlKit),
            semanticAnimalBoxes = listOf(catSemantic)
        )
        assertEquals(1, singleRegions.count { it.fromObjectDetector })
        assertTrue(singleRegions.any { it.fromSemanticMask })

        val dog1 = PersonMemoryEngine.FaceBox(0.08f, 0.25f, 0.44f, 0.82f)
        val dog2 = PersonMemoryEngine.FaceBox(0.52f, 0.22f, 0.90f, 0.85f)
        val multiRegions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = 1080,
            imageHeight = 1080,
            mlKitObjectBoxes = listOf(PersonMemoryEngine.FaceBox(0.06f, 0.20f, 0.92f, 0.88f)),
            semanticAnimalBoxes = listOf(dog1, dog2)
        )
        assertTrue(multiRegions.count { it.fromSemanticMask } >= 2)
    }
}
