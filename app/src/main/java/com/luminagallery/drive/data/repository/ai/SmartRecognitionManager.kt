package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.util.Size
import androidx.compose.runtime.Immutable
import androidx.exifinterface.media.ExifInterface
import androidx.room.withTransaction
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.common.MlKitException
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.local.HiddenLockedFolderManager
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.local.dao.LightFaceRow
import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.local.entity.SavedRejectedMergeEntity
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.coverBoxOrNull
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.toFaceBox
import com.luminagallery.drive.data.remote.DriveApiService
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.remote.auth.DriveAuthInterceptor
import com.luminagallery.drive.data.repository.DriveMapper
import com.luminagallery.drive.data.repository.DriveThumbnailFetcher
import com.luminagallery.drive.data.repository.OfflineMediaManager
import com.luminagallery.drive.domain.model.MediaItem
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit

@Immutable
data class SmartIndexProgress(
    val isIndexing: Boolean = false,
    val scannedInRun: Int = 0,
    val totalInRun: Int = 0,
    val totalIndexedPhotos: Int = 0,
    val totalEligiblePhotos: Int = 0,
    val remainingPhotos: Int = 0,
    val isDownloadingModels: Boolean = false,
    val isRunningInBackground: Boolean = false,
    val statusText: String? = null
)

@Immutable
data class PersonSummary(
    val personId: String,
    val name: String,
    val isHidden: Boolean,
    val isFavorite: Boolean,
    val coverCropPath: String?,
    val coverPhotoId: String?,
    val photoCount: Int,
    val photoIds: Set<String>,
    val entityKind: String = PersonClusterEntity.KIND_HUMAN,
    val ageBand: String = PersonClusterEntity.AGE_STANDARD,
    val minPhotoEpochMs: Long = 0L,
    val maxPhotoEpochMs: Long = 0L,
    val hasLinkedMultiAgePrototypes: Boolean = false
) {
    val isNamed: Boolean get() = name.isNotBlank()
    val isPet: Boolean get() = entityKind != PersonClusterEntity.KIND_HUMAN
    val petSpeciesLabel: String?
        get() = if (isPet) PetRecognitionEngine.PetSpecies.labelForEntityKind(entityKind) else null
    val isInfantOrToddler: Boolean get() = ageBand == PersonClusterEntity.AGE_INFANT_OR_TODDLER
    val isYoungChild: Boolean get() = ageBand == PersonClusterEntity.AGE_YOUNG_CHILD
    val isYouth: Boolean get() = isInfantOrToddler || isYoungChild
    val yearSpanLabel: String?
        get() = formatYearSpan(minPhotoEpochMs, maxPhotoEpochMs)
    val displayTitle: String get() = name.ifBlank {
        if (isPet) PetRecognitionEngine.PetSpecies.labelForEntityKind(entityKind) else "Unnamed"
    }

    companion object {
        internal fun formatYearSpan(minEpochMs: Long, maxEpochMs: Long): String? {
            if (minEpochMs <= 0L && maxEpochMs <= 0L) return null
            val lo = if (minEpochMs > 0L) minEpochMs else maxEpochMs
            val hi = if (maxEpochMs > 0L) maxEpochMs else minEpochMs
            val cal = java.util.Calendar.getInstance()
            cal.timeInMillis = minOf(lo, hi)
            val y1 = cal.get(java.util.Calendar.YEAR)
            cal.timeInMillis = maxOf(lo, hi)
            val y2 = cal.get(java.util.Calendar.YEAR)
            if (y1 < 1900 || y2 > 2100) return null
            return if (y1 == y2) "$y1" else "$y1–$y2"
        }
    }
}

@Immutable
data class SmartObjectChip(
    val label: String,
    val count: Int,
    val category: SmartObjectVocabulary.ObjectCategory?
)

@Immutable
data class PersonMergeSuggestionUi(
    val target: PersonSummary,
    val source: PersonSummary,
    val similarity: Float,
    val reason: FaceClusteringEngine.MergeSuggestionReason = FaceClusteringEngine.MergeSuggestionReason.SIMILAR_FACE
)

@Immutable
data class InteractiveFaceCandidateMatch(
    val personId: String,
    val name: String,
    val entityKind: String,
    val coverCropPath: String?,
    val photoCount: Int,
    val similarity: Float
) {
    val isPet: Boolean get() = entityKind != PersonClusterEntity.KIND_HUMAN
    val displayTitle: String get() = name.ifBlank {
        if (isPet) PetRecognitionEngine.PetSpecies.labelForEntityKind(entityKind) else "Unnamed"
    }
}

data class TargetedFaceScanResult(
    val box: PersonMemoryEngine.FaceBox,
    val entityKind: String,
    val existingFaceId: String?,
    val currentPersonId: String?,
    val embedding: FloatArray?,
    val cropPath: String?,
    val qualityScore: Float,
    val ageBand: FaceClusteringEngine.FaceAgeBand,
    val foundByDetector: Boolean,
    val rankedMatches: List<InteractiveFaceCandidateMatch>,
    val statusLabel: String
) {
    val isPet: Boolean get() = entityKind != PersonClusterEntity.KIND_HUMAN
}

@Serializable
private data class SavedPreservedProfileDto(
    val name: String,
    val isFavorite: Boolean,
    val photoIds: List<String>
)

/**
 * 100% on-device People (Face Recognition + Clustering) & Objects/Scenes AI indexing engine:
 *  - Scans BOTH on-device local photos/videos AND connected Google Drive thumbnails (`=s640`).
 *  - STRICTLY skips all locked & hidden albums (and every nested Drive descendant folder) BEFORE
 *    decoding or downloading a single byte, and automatically purges cached faces/labels if an
 *    album is later locked.
 *  - Supports interactive "Same person?" merge suggestions, preserving user-given names across
 *    rebuilds, full-library scans with Wi-Fi awareness for Drive, and bilingual EN+NL object search.
 */
class SmartRecognitionManager(
    private val context: Context,
    private val database: GalleryDatabase,
    private val localMediaRepository: LocalMediaRepository,
    private val offlineMediaManager: OfflineMediaManager,
    private val preferencesManager: PreferencesManager,
    private val okHttpClient: OkHttpClient,
    private val driveApi: DriveApiService,
    private val networkMonitor: NetworkMonitor
) {
    enum class ScanRunOutcome {
        COMPLETED_ALL,
        PAUSED_BY_USER,
        WAITING_FOR_WIFI,
        MODEL_DOWNLOADING,
        PARTIAL_BATCH,
        ALREADY_BUSY
    }
    private val smartDao = database.smartRecognitionDao()
    private val extrasDao = database.galleryExtrasDao()
    private val driveItemDao = database.driveItemDao()
    private val faceEngine = FaceEmbeddingEngine(context)
    private val objectEngine = ImageNetObjectEngine(context)
    private val metaPrefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val profileJson = Json { ignoreUnknownKeys = true }

    private val scanMutex = Mutex()
    private val interactiveScanMutex = Mutex()
    @Volatile
    private var pauseRequested: Boolean = false

    private val _progress = MutableStateFlow(SmartIndexProgress())
    val progress: StateFlow<SmartIndexProgress> = _progress.asStateFlow()

    private val _rejectedMergePairs = MutableStateFlow(
        metaPrefs.getStringSet(KEY_REJECTED_MERGE_PAIRS, emptySet())?.toSet().orEmpty()
    )

    private val managerScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    val rejectedMergePairsFlow: StateFlow<Set<String>> = combine(
        _rejectedMergePairs,
        smartDao.observeAllRejectedMerges()
    ) { legacyPairs, savedPairs ->
        if (savedPairs.isEmpty()) legacyPairs
        else legacyPairs + savedPairs.map { it.pairKey }
    }.stateIn(
        scope = managerScope,
        started = SharingStarted.Lazily,
        initialValue = _rejectedMergePairs.value
    )

    private val faceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setMinFaceSize(0.035f)
            .build()
        FaceDetection.getClient(options)
    }

    private val imageLabeler by lazy {
        val options = ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.55f)
            .build()
        ImageLabeling.getClient(options)
    }

    private val cropVerifierLabeler by lazy {
        val options = ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.42f)
            .build()
        ImageLabeling.getClient(options)
    }

    private val objectDetector by lazy {
        val options = ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
            .enableMultipleObjects()
            .build()
        ObjectDetection.getClient(options)
    }

    val allPersonsFlow: StateFlow<List<PersonClusterEntity>> = smartDao.observeAllPersons()
        .stateIn(
            scope = managerScope,
            started = SharingStarted.Lazily,
            initialValue = emptyList()
        )

    /** Lightweight face stream omitting 768-byte embedding BLOBs for instant People/Search/Viewer loads. */
    val allActiveLightFacesFlow: StateFlow<List<LightFaceRow>> = smartDao.observeAllActiveLightFaces()
        .stateIn(
            scope = managerScope,
            started = SharingStarted.Lazily,
            initialValue = emptyList()
        )

    val allActiveFacesFlow: Flow<List<DetectedFaceEntity>> = smartDao.observeAllActiveFaces()

    val smartIndexMapFlow: StateFlow<Map<String, PhotoSmartIndexEntity>> =
        smartDao.observeAllSmartIndex()
            .map { list -> list.associateBy { it.itemId } }
            .flowOn(Dispatchers.Default)
            .stateIn(
                scope = managerScope,
                started = SharingStarted.Lazily,
                initialValue = emptyMap()
            )

    fun warmCaches() {
        managerScope.launch {
            launch(Dispatchers.IO) { runCatching { ensurePersonMemoryMigrated() } }
            launch { allPersonsFlow.collect {} }
            launch { allActiveLightFacesFlow.collect {} }
            launch { smartIndexMapFlow.collect {} }
        }
    }

    fun getCachedPersons(): List<PersonClusterEntity> = allPersonsFlow.value

    fun getCachedActiveLightFaces(): List<LightFaceRow> = allActiveLightFacesFlow.value

    fun getCachedSmartIndexMap(): Map<String, PhotoSmartIndexEntity> = smartIndexMapFlow.value

    fun computeVisiblePersonsSync(
        visibleIds: Set<String>,
        includeHidden: Boolean = false
    ): List<PersonSummary> = buildVisiblePersonSummaries(
        persons = allPersonsFlow.value,
        faces = allActiveLightFacesFlow.value,
        visibleIds = visibleIds,
        includeHidden = includeHidden,
        skipYoungChildren = preferencesManager.latestPreferences.skipYoungChildrenInPeople
    )

    fun getCachedLightFacesForPerson(
        personId: String,
        visibleIds: Set<String>
    ): List<LightFaceRow> = allActiveLightFacesFlow.value
        .filter { it.personId == personId && it.itemId in visibleIds && !it.cropPath.isNullOrBlank() }
        .sortedByDescending { it.qualityScore }

    fun observePersonById(personId: String): Flow<PersonClusterEntity?> =
        smartDao.observePersonById(personId)

    fun observeFacesForPerson(personId: String): Flow<List<DetectedFaceEntity>> =
        smartDao.observeFacesForPerson(personId)

    fun observeLightFacesForPerson(personId: String): Flow<List<LightFaceRow>> =
        smartDao.observeLightFacesForPerson(personId)

    fun observeFacesForPhoto(itemId: String): Flow<List<DetectedFaceEntity>> =
        smartDao.observeFacesForPhoto(itemId)

    fun observeSmartIndexForPhoto(itemId: String): Flow<PhotoSmartIndexEntity?> =
        smartDao.observeSmartIndexForPhoto(itemId)

    /**
     * Instant single-photo on-demand AI recognition for the swipe-up Details sheet.
     *  - Never indexes or leaks locked/hidden vault items.
     *  - If already in `photo_smart_index`, returns its cached labels immediately.
     *  - If the background scan mutex is free, runs full face + animal/object recognition and
     *    persists to Room so People & Tags update immediately everywhere.
     *  - If a background scan is already running, falls back to a fast read-only label/animal pass
     *    so the user still gets instant animal & scene tags without waiting on the full scan.
     */
    suspend fun analyzePhotoOnDemand(item: MediaItem): List<String> = withContext(Dispatchers.IO) {
        if (item.isRaw) return@withContext emptyList()
        if (HiddenLockedFolderManager.isHiddenFileUri(item.localContentUri)) return@withContext emptyList()
        val blockedFolderIds = computeBlockedFolderIdsFromDb()
        if (item.parentId in blockedFolderIds) return@withContext emptyList()

        val existing = if (metaPrefs.getInt(KEY_AI_INDEX_VERSION, 0) >= CURRENT_AI_INDEX_VERSION) {
            smartDao.getSmartIndexForPhoto(item.id)
        } else null
        if (existing != null) {
            return@withContext existing.labelsCsv.split(",")
                .map { it.trim() }
                .filter { it.isNotEmpty() }
        }

        if (scanMutex.tryLock()) {
            try {
                ensurePersonMemoryMigrated()
                ensureAiIndexVersionCurrent()
                // Re-check inside lock
                smartDao.getSmartIndexForPhoto(item.id)?.let { cached ->
                    return@withContext cached.labelsCsv.split(",")
                        .map { it.trim() }
                        .filter { it.isNotEmpty() }
                }
                val bitmap = decodeScanBitmap(item) ?: return@withContext emptyList()
                try {
                    val inputImage = InputImage.fromBitmap(bitmap, 0)
                    val facesResult = runCatching {
                        Tasks.await(faceDetector.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                    }
                    val labelsResult = runCatching {
                        Tasks.await(imageLabeler.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                    }
                    if (isModelDownloadingException(facesResult.exceptionOrNull()) ||
                        isModelDownloadingException(labelsResult.exceptionOrNull())
                    ) {
                        return@withContext emptyList()
                    }
                    val detectedFaces = facesResult.getOrDefault(emptyList())
                    val rawMlLabels = labelsResult.getOrDefault(emptyList()).map { it.text to it.confidence }
                    val wholeProbs = objectEngine.classifyProbabilities(bitmap)
                    val wholeAnimal = wholeProbs?.let { AnimalTaxonomy.analyze(it) }
                    val rawImageNetLabels = if (wholeProbs != null) {
                        objectEngine.topLabels(wholeProbs, topK = 5, minConfidence = 0.22f, excludeAnimals = true)
                    } else {
                        emptyList()
                    }
                    val animalSpecificLabel = if (wholeProbs != null && wholeAnimal != null) {
                        wholeAnimal.dominantTopIndex
                            .takeIf { idx -> idx >= 0 && (wholeProbs.getOrNull(idx) ?: 0f) >= 0.25f }
                            ?.let { idx -> objectEngine.labelAt(idx) }
                    } else null

                    val mergedObjects = SmartObjectVocabulary.mergeSceneAndObjectLabels(
                        mlKitLabels = rawMlLabels,
                        imageNetLabels = rawImageNetLabels,
                        animal = wholeAnimal,
                        animalSpecificLabel = animalSpecificLabel
                    )
                    // If Face Detection threw a transient error, return tags immediately without
                    // caching a permanent faceCount=0 stamp in Room.
                    if (facesResult.isFailure) {
                        return@withContext mergedObjects.displayLabels
                    }
                    val now = System.currentTimeMillis()
                    val savedMemoryLookup = loadSavedMemoryLookup()
                    val inMemoryClusters = loadInMemoryClustersWithContext()
                    val photoCity = loadCityByItemIdMap()[item.id]
                    val dirtyClusterIds = LinkedHashSet<String>()
                    val skipYoungChildren = preferencesManager.latestPreferences.skipYoungChildrenInPeople
                    val newFaces = ArrayList<DetectedFaceEntity>(detectedFaces.size + 4)
                    val groupDetection = detectAllFacesWithGroupPass(
                        baseBitmap = bitmap,
                        item = item,
                        pass1MlFaces = detectedFaces,
                        wholePhotoMlLabels = rawMlLabels,
                        wholePhotoAnimal = wholeAnimal
                    )
                    val processedHumanFaces: List<DetectedFaceEntity>
                    try {
                        processedHumanFaces = processPhotoFaces(
                            bitmap = groupDetection.workingBitmap,
                            item = item,
                            candidates = groupDetection.candidates,
                            isGroupScene = groupDetection.isGroupScene,
                            now = now,
                            clusters = inMemoryClusters,
                            dirtyClusterIds = dirtyClusterIds,
                            wholePhotoAnimal = wholeAnimal,
                            wholePhotoMlLabels = rawMlLabels,
                            savedMemoryLookup = savedMemoryLookup,
                            skipYoungChildren = skipYoungChildren,
                            photoCity = photoCity
                        )
                        newFaces.addAll(processedHumanFaces)
                    } finally {
                        if (groupDetection.ownsWorkingBitmap) {
                            groupDetection.workingBitmap.recycle()
                        }
                    }
                    // Multi-pet detection (dogs, cats, bunnies, hamsters/guinea pigs, pet parrots — multiple per photo!)
                    val humanBoxes = processedHumanFaces.map {
                        PersonMemoryEngine.FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                    }
                    val ownerAdultIds = processedHumanFaces.mapNotNullTo(HashSet()) { f ->
                        val pid = f.personId ?: return@mapNotNullTo null
                        val st = inMemoryClusters[pid]
                        if (st != null && !st.entity.isPet && !st.resolvedAgeBand().isYouth) pid else null
                    }
                    val processedPets = processDomesticPets(
                        bitmap = bitmap,
                        item = item,
                        wholeProbs = wholeProbs,
                        wholeAnimal = wholeAnimal,
                        rawMlLabels = rawMlLabels,
                        now = now,
                        clusters = inMemoryClusters,
                        dirtyClusterIds = dirtyClusterIds,
                        savedMemoryLookup = savedMemoryLookup,
                        humanFaceBoxes = humanBoxes,
                        coOccurringAdultIds = ownerAdultIds,
                        photoCity = photoCity
                    )
                    newFaces.addAll(processedPets)

                    // Multi-frame local video sampling catches people & pets entering mid-video!
                    if (item.isLocal && item.isVideo) {
                        val extraVideoDetections = scanAdditionalVideoFrames(
                            item = item,
                            now = now,
                            clusters = inMemoryClusters,
                            dirtyClusterIds = dirtyClusterIds,
                            savedMemoryLookup = savedMemoryLookup,
                            skipYoungChildren = skipYoungChildren,
                            photoCity = photoCity,
                            alreadyAssignedPersonIds = newFaces.mapNotNullTo(HashSet()) { it.personId }
                        )
                        newFaces.addAll(extraVideoDetections)
                    }

                    val clustersToWrite = dirtyClusterIds.mapNotNull { inMemoryClusters[it]?.entity }
                    val indexEntry = PhotoSmartIndexEntity(
                        itemId = item.id,
                        dateModifiedMs = item.createdTimeEpochMs,
                        faceCount = newFaces.count { !isPetFaceId(it.faceId) },
                        labelsCsv = mergedObjects.displayLabels.joinToString(","),
                        labelSearchTokens = mergedObjects.searchTokens,
                        isDriveItem = !item.isLocal,
                        indexedAtEpochMs = now
                    )
                    database.withTransaction {
                        if (clustersToWrite.isNotEmpty()) smartDao.upsertPersons(clustersToWrite)
                        if (newFaces.isNotEmpty()) smartDao.upsertFaces(newFaces)
                        smartDao.upsertSmartIndex(listOf(indexEntry))
                    }
                    return@withContext mergedObjects.displayLabels
                } finally {
                    bitmap.recycle()
                }
            } finally {
                scanMutex.unlock()
            }
        } else {
            // Background scan is running: compute lightweight read-only labels immediately
            val bitmap = decodeScanBitmap(item) ?: return@withContext emptyList()
            try {
                val inputImage = InputImage.fromBitmap(bitmap, 0)
                val rawMlLabels = runCatching {
                    Tasks.await(imageLabeler.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                        .map { it.text to it.confidence }
                }.getOrDefault(emptyList())
                val wholeProbs = objectEngine.classifyProbabilities(bitmap)
                val wholeAnimal = wholeProbs?.let { AnimalTaxonomy.analyze(it) }
                val rawImageNetLabels = if (wholeProbs != null) {
                    objectEngine.topLabels(wholeProbs, topK = 5, minConfidence = 0.22f, excludeAnimals = true)
                } else {
                    emptyList()
                }
                val animalSpecificLabel = if (wholeProbs != null && wholeAnimal != null) {
                    wholeAnimal.dominantTopIndex
                        .takeIf { idx -> idx >= 0 && (wholeProbs.getOrNull(idx) ?: 0f) >= 0.25f }
                        ?.let { idx -> objectEngine.labelAt(idx) }
                } else null
                return@withContext SmartObjectVocabulary.mergeSceneAndObjectLabels(
                    mlKitLabels = rawMlLabels,
                    imageNetLabels = rawImageNetLabels,
                    animal = wholeAnimal,
                    animalSpecificLabel = animalSpecificLabel
                ).displayLabels
            } finally {
                bitmap.recycle()
            }
        }
    }

    fun pauseActiveScan() {
        pauseRequested = true
    }

    fun dismissMergeSuggestion(personIdA: String, personIdB: String) {
        val key = FaceClusteringEngine.canonicalPairKey(personIdA, personIdB)
        val updated = _rejectedMergePairs.value + key
        _rejectedMergePairs.value = updated
        metaPrefs.edit().putStringSet(KEY_REJECTED_MERGE_PAIRS, updated).apply()

        // Persist durably by stable memory IDs so "Not the same person" survives AI rebuilds!
        managerScope.launch(Dispatchers.IO) {
            runCatching {
                val now = System.currentTimeMillis()
                database.withTransaction {
                    val memA = ensureMemoryForPersonLocked(personId = personIdA, now = now) ?: return@withTransaction
                    val memB = ensureMemoryForPersonLocked(personId = personIdB, now = now) ?: return@withTransaction
                    if (memA.memoryId != memB.memoryId) {
                        val memPairKey = FaceClusteringEngine.canonicalPairKey(memA.memoryId, memB.memoryId)
                        smartDao.upsertRejectedMerge(
                            SavedRejectedMergeEntity(
                                pairKey = memPairKey,
                                memoryIdA = minOf(memA.memoryId, memB.memoryId),
                                memoryIdB = maxOf(memA.memoryId, memB.memoryId),
                                createdAtEpochMs = now
                            )
                        )
                    }
                }
            }
        }
    }

    /**
     * Clears all cached People clusters, face crops, and object tags so the library re-scans
     * cleanly from scratch — while keeping durable [SavedPersonMemoryEntity] names, user-combined
     * groups, favorites, hidden states, custom covers, exclusions, and "Not the same" rejections
     * completely intact in SQLite!
     */
    suspend fun resetAllIndexData(preserveNames: Boolean = true) = withContext(Dispatchers.IO) {
        pauseRequested = true
        scanMutex.lock()
        try {
            ensurePersonMemoryMigrated()
            if (preserveNames) {
                snapshotActiveRememberedClustersIntoMemory()
            } else {
                database.withTransaction {
                    smartDao.clearAllSavedPersonMemories()
                    smartDao.clearAllSavedPersonAnchors()
                    smartDao.clearAllRejectedMerges()
                }
                metaPrefs.edit().remove(KEY_PRESERVED_PROFILES).apply()
            }
            database.withTransaction {
                smartDao.clearAllFaces()
                smartDao.clearAllPersons()
                smartDao.clearAllSmartIndex()
            }
            faceEngine.clearAllCropFiles()
            _rejectedMergePairs.value = emptySet()
            metaPrefs.edit()
                .remove(KEY_REJECTED_MERGE_PAIRS)
                .putInt(KEY_AI_INDEX_VERSION, CURRENT_AI_INDEX_VERSION)
                .putInt(KEY_AVATAR_CROP_VERSION, CURRENT_AVATAR_CROP_VERSION)
                .putInt(KEY_PET_GROUPING_VERSION, CURRENT_PET_GROUPING_VERSION)
                .apply()
            _progress.value = SmartIndexProgress()
        } finally {
            scanMutex.unlock()
        }
    }

    /**
     * Public hook (e.g., after Cloud Profile restore) to immediately apply durable saved names,
     * favorites, hidden states, custom covers, and combined groups onto existing scanned clusters.
     */
    suspend fun reconcileSavedMemoriesNow() = withContext(Dispatchers.IO) {
        scanMutex.lock()
        try {
            ensurePersonMemoryMigrated()
            reconcileSavedPersonMemoriesLocked()
        } finally {
            scanMutex.unlock()
        }
    }

    private suspend fun ensureAiIndexVersionCurrent() {
        val savedVersion = metaPrefs.getInt(KEY_AI_INDEX_VERSION, 0)
        if (savedVersion >= CURRENT_AI_INDEX_VERSION) return
        ensurePersonMemoryMigrated()
        snapshotActiveRememberedClustersIntoMemory()
        database.withTransaction {
            smartDao.clearAllFaces()
            smartDao.clearAllPersons()
            smartDao.clearAllSmartIndex()
        }
        faceEngine.clearAllCropFiles()
        _rejectedMergePairs.value = emptySet()
        metaPrefs.edit()
            .remove(KEY_REJECTED_MERGE_PAIRS)
            .putInt(KEY_AI_INDEX_VERSION, CURRENT_AI_INDEX_VERSION)
            .putInt(KEY_AVATAR_CROP_VERSION, CURRENT_AVATAR_CROP_VERSION)
            .putInt(KEY_PET_GROUPING_VERSION, CURRENT_PET_GROUPING_VERSION)
            .apply()
    }

    /**
     * One-time migration moving any legacy `KEY_PRESERVED_PROFILES` JSON and any pre-existing
     * named/favorited/hidden `person_clusters` into the durable Room `saved_person_memory` +
     * `saved_person_anchors` tables. Safe & idempotent.
     */
    private suspend fun ensurePersonMemoryMigrated() {
        if (metaPrefs.getInt(KEY_PERSON_MEMORY_MIGRATED, 0) >= CURRENT_PERSON_MEMORY_VERSION) return
        val now = System.currentTimeMillis()
        database.withTransaction {
            val existingMemories = smartDao.getAllSavedPersonMemories()
            val memoryByLowerName = existingMemories
                .filter { it.name.isNotBlank() }
                .associateByTo(HashMap()) { it.name.trim().lowercase(Locale.US) }

            // 1. Migrate legacy SharedPreferences preserved profiles (if any exist)
            val legacyRaw = metaPrefs.getString(KEY_PRESERVED_PROFILES, null)
            if (!legacyRaw.isNullOrBlank()) {
                val legacyDtos = runCatching {
                    profileJson.decodeFromString<List<SavedPreservedProfileDto>>(legacyRaw)
                }.getOrDefault(emptyList())
                for (dto in legacyDtos) {
                    val cleanName = dto.name.trim()
                    if (cleanName.isEmpty() && !dto.isFavorite) continue
                    val existing = cleanName.takeIf { it.isNotEmpty() }
                        ?.let { memoryByLowerName[it.lowercase(Locale.US)] }
                    val memId = existing?.memoryId ?: newMemoryId()
                    val mergedMem = (existing ?: SavedPersonMemoryEntity(
                        memoryId = memId,
                        name = cleanName,
                        isFavorite = dto.isFavorite,
                        updatedAtEpochMs = now
                    )).copy(
                        name = cleanName.ifBlank { existing?.name.orEmpty() },
                        isFavorite = (existing?.isFavorite == true) || dto.isFavorite,
                        updatedAtEpochMs = now
                    )
                    smartDao.upsertSavedPersonMemory(mergedMem)
                    if (cleanName.isNotEmpty()) {
                        memoryByLowerName[cleanName.lowercase(Locale.US)] = mergedMem
                    }
                    val legacyAnchors = dto.photoIds.distinct().map { itemId ->
                        SavedPersonAnchorEntity(
                            anchorId = newAnchorId(),
                            memoryId = memId,
                            itemId = itemId,
                            bboxLeft = 0f,
                            bboxTop = 0f,
                            bboxRight = 1f,
                            bboxBottom = 1f,
                            originGroupId = PersonMemoryEngine.LEGACY_ORIGIN_GROUP,
                            isUserAssigned = false,
                            isExcluded = false,
                            qualityScore = 0.2f,
                            updatedAtEpochMs = now
                        )
                    }
                    if (legacyAnchors.isNotEmpty()) {
                        mergeAnchorsForMemoryLocked(memId, mergedMem, legacyAnchors)
                    }
                }
            }

            // 2. Capture any pre-existing named/favorited/hidden person_clusters with exact face boxes
            val unlinkedPersons = smartDao.getAllPersons().filter { person ->
                person.memoryId == null && (person.name.isNotBlank() || person.isFavorite || person.isHidden)
            }
            for (person in unlinkedPersons) {
                ensureMemoryForPersonLocked(
                    personId = person.personId,
                    overrideName = person.name.trim(),
                    overrideFavorite = person.isFavorite,
                    overrideHidden = person.isHidden,
                    now = now
                )
            }
        }
        metaPrefs.edit()
            .remove(KEY_PRESERVED_PROFILES)
            .putInt(KEY_PERSON_MEMORY_MIGRATED, CURRENT_PERSON_MEMORY_VERSION)
            .apply()
    }

    /**
     * Merges any newly-scanned faces belonging to already-remembered clusters into their durable
     * `saved_person_anchors` right before an AI rebuild—strictly additive so anchors from photos
     * not yet rescanned in an earlier partial rebuild are NEVER lost.
     */
    private suspend fun snapshotActiveRememberedClustersIntoMemory() {
        val now = System.currentTimeMillis()
        database.withTransaction {
            val persons = smartDao.getAllPersons().filter {
                !it.memoryId.isNullOrBlank() || it.name.isNotBlank() || it.isFavorite || it.isHidden
            }
            for (person in persons) {
                ensureMemoryForPersonLocked(
                    personId = person.personId,
                    now = now
                )
            }
        }
    }

    private suspend fun loadSavedMemoryLookup(): SavedMemoryLookup {
        val memories = smartDao.getAllSavedPersonMemories()
        if (memories.isEmpty()) return SavedMemoryLookup.EMPTY
        val anchors = smartDao.getAllSavedPersonAnchors()
        return SavedMemoryLookup(
            memoriesById = memories.associateBy { it.memoryId },
            anchorsByItemId = anchors.groupBy { it.itemId }
        )
    }

    private suspend fun getAllEffectiveRejectedPairKeys(): Set<String> {
        val saved = smartDao.getAllRejectedMerges()
        if (saved.isEmpty()) return _rejectedMergePairs.value
        return _rejectedMergePairs.value + saved.map { it.pairKey }
    }

    /**
     * Lightweight, non-scanning snapshot of how many eligible local & Drive photos/videos have
     * been indexed so Settings always displays accurate live progress even while idle.
     */
    suspend fun refreshProgressSnapshot() = withContext(Dispatchers.IO) {
        if (_progress.value.isIndexing || _progress.value.isDownloadingModels) return@withContext
        runCatching {
            val blockedFolderIds = computeBlockedFolderIdsFromDb()
            val localCandidates = if (localMediaRepository.hasMediaPermission()) {
                localMediaRepository.getCachedAllMedia().ifEmpty {
                    runCatching { localMediaRepository.observeAllLocalMedia().first() }.getOrDefault(emptyList())
                }.filter { item ->
                    item.isLocal &&
                        !item.isRaw &&
                        !item.localContentUri.isNullOrBlank() &&
                        item.parentId !in blockedFolderIds &&
                        !HiddenLockedFolderManager.isHiddenFileUri(item.localContentUri)
                }
            } else {
                emptyList()
            }
            val driveCandidates = driveItemDao.getAllNonTrashedMediaSync()
                .asSequence()
                .map(DriveMapper::entityToMediaItem)
                .filter { item ->
                    item.parentId !in blockedFolderIds &&
                        (!item.thumbnailLink.isNullOrBlank() || (!item.isVideo && offlineMediaManager.getOfflineFilePath(item.id) != null))
                }
                .toList()
            val allEligible = (localCandidates + driveCandidates).distinctBy { it.id }
            val stampRows = smartDao.getIndexedItemStamps()
            val existingStamps = HashMap<String, Long>(stampRows.size * 2)
            for (row in stampRows) existingStamps[row.itemId] = row.dateModifiedMs
            val remaining = filterUnindexedItems(allEligible, existingStamps).size
            val total = allEligible.size
            val indexed = (total - remaining).coerceAtLeast(0)
            if (!_progress.value.isIndexing && !_progress.value.isDownloadingModels) {
                _progress.value = _progress.value.copy(
                    totalIndexedPhotos = indexed,
                    totalEligiblePhotos = total,
                    remainingPhotos = remaining
                )
            }
        }
    }

    private suspend fun reconcileSavedPersonMemoriesLocked() {
        val memories = smartDao.getAllSavedPersonMemories()
        if (memories.isEmpty()) return
        val anchors = smartDao.getAllSavedPersonAnchors()
        val persons = smartDao.getAllPersons()
        if (persons.isEmpty()) return
        val activeFaces = smartDao.getAllActiveFacesSync()

        val facesByPerson = activeFaces.groupBy { it.personId }
        val clusterSnapshots = persons.map { p ->
            val pFaces = facesByPerson[p.personId].orEmpty()
            PersonMemoryEngine.ActiveClusterSnapshot(
                personId = p.personId,
                memoryId = p.memoryId,
                name = p.name,
                isFavorite = p.isFavorite,
                isHidden = p.isHidden,
                coverFaceId = p.coverFaceId,
                coverPhotoId = p.coverPhotoId,
                sampleCount = pFaces.size.coerceAtLeast(p.sampleCount),
                photoIds = pFaces.mapTo(HashSet(pFaces.size)) { it.itemId },
                entityKind = p.entityKind
            )
        }
        val faceSnapshots = activeFaces.mapNotNull { f ->
            val pid = f.personId ?: return@mapNotNull null
            PersonMemoryEngine.ActiveFaceSnapshot(
                faceId = f.faceId,
                itemId = f.itemId,
                personId = pid,
                box = PersonMemoryEngine.FaceBox(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom),
                qualityScore = f.qualityScore,
                cropPath = f.cropPath
            )
        }

        val plan = PersonMemoryEngine.planReconciliation(
            memories = memories,
            anchors = anchors,
            clusters = clusterSnapshots,
            faces = faceSnapshots
        )
        if (plan.links.isEmpty() && plan.merges.isEmpty() && plan.coverRestores.isEmpty()) return

        val now = System.currentTimeMillis()
        if (plan.links.isNotEmpty()) {
            database.withTransaction {
                for (link in plan.links) {
                    val target = smartDao.getPersonById(link.personId) ?: continue
                    smartDao.upsertPerson(
                        target.copy(
                            memoryId = link.memory.memoryId,
                            name = link.memory.name.ifBlank { target.name },
                            isFavorite = target.isFavorite || link.memory.isFavorite,
                            isHidden = target.isHidden || link.memory.isHidden,
                            updatedAtEpochMs = now
                        )
                    )
                }
            }
        }

        // Automatically re-combine split clusters belonging to the same saved memoryId!
        for (merge in plan.merges) {
            mergePersons(
                targetPersonId = merge.targetPersonId,
                sourcePersonIds = listOf(merge.sourcePersonId),
                isUserInitiated = false
            )
        }

        if (plan.coverRestores.isNotEmpty()) {
            database.withTransaction {
                for (cover in plan.coverRestores) {
                    val person = smartDao.getPersonById(cover.personId) ?: continue
                    smartDao.upsertPerson(
                        person.copy(
                            coverFaceId = cover.faceId,
                            coverPhotoId = cover.itemId,
                            coverCropPath = cover.cropPath ?: person.coverCropPath,
                            updatedAtEpochMs = now
                        )
                    )
                }
            }
        }
    }

    private suspend fun ensureMemoryForPersonLocked(
        personId: String,
        markUserMerged: Boolean = false,
        overrideName: String? = null,
        overrideFavorite: Boolean? = null,
        overrideHidden: Boolean? = null,
        overrideCoverFace: DetectedFaceEntity? = null,
        extraAnchors: List<SavedPersonAnchorEntity> = emptyList(),
        now: Long = System.currentTimeMillis()
    ): SavedPersonMemoryEntity? {
        val person = smartDao.getPersonById(personId) ?: return null
        val memId = person.memoryId?.takeIf { it.isNotBlank() } ?: newMemoryId()
        val existingMem = smartDao.getSavedPersonMemoryById(memId)

        val resolvedName = overrideName ?: person.name.trim().ifBlank { existingMem?.name.orEmpty() }
        val resolvedFavorite = overrideFavorite ?: (person.isFavorite || existingMem?.isFavorite == true)
        val resolvedHidden = overrideHidden ?: person.isHidden
        val resolvedCoverItem = overrideCoverFace?.itemId ?: existingMem?.coverItemId
        val resolvedCoverL = overrideCoverFace?.bboxLeft ?: existingMem?.coverBboxLeft
        val resolvedCoverT = overrideCoverFace?.bboxTop ?: existingMem?.coverBboxTop
        val resolvedCoverR = overrideCoverFace?.bboxRight ?: existingMem?.coverBboxRight
        val resolvedCoverB = overrideCoverFace?.bboxBottom ?: existingMem?.coverBboxBottom

        val updatedMem = SavedPersonMemoryEntity(
            memoryId = memId,
            name = resolvedName,
            isFavorite = resolvedFavorite,
            isHidden = resolvedHidden,
            isUserMerged = markUserMerged || (existingMem?.isUserMerged == true),
            coverItemId = resolvedCoverItem,
            coverBboxLeft = resolvedCoverL,
            coverBboxTop = resolvedCoverT,
            coverBboxRight = resolvedCoverR,
            coverBboxBottom = resolvedCoverB,
            updatedAtEpochMs = now,
            entityKind = person.entityKind
        )
        smartDao.upsertSavedPersonMemory(updatedMem)
        if (person.memoryId != memId) {
            smartDao.updatePersonMemoryId(personId, memId, now)
        }

        val currentFaces = smartDao.getFacesForPerson(personId)
        val faceAnchors = currentFaces.map { face ->
            face.toSavedAnchor(
                memoryId = memId,
                originGroupId = person.personId,
                isUserAssigned = overrideCoverFace != null && face.faceId == overrideCoverFace.faceId,
                isExcluded = false,
                now = now
            )
        }
        val combinedNew = faceAnchors + extraAnchors
        if (combinedNew.isNotEmpty()) {
            mergeAnchorsForMemoryLocked(memId, updatedMem, combinedNew)
        }
        return updatedMem
    }

    private suspend fun mergeAnchorsForMemoryLocked(
        memoryId: String,
        memory: SavedPersonMemoryEntity,
        incomingAnchors: List<SavedPersonAnchorEntity>
    ) {
        val existing = smartDao.getAnchorsForMemory(memoryId)
        val pruned = PersonMemoryEngine.pruneAndDeduplicateAnchors(
            anchors = existing + incomingAnchors,
            coverItemId = memory.coverItemId,
            coverBox = memory.coverBoxOrNull()
        )
        smartDao.deleteAnchorsForMemory(memoryId)
        if (pruned.isNotEmpty()) {
            smartDao.upsertSavedPersonAnchors(pruned)
        }
    }

    private suspend fun pruneMemoryIfNoUserStateLocked(
        memoryId: String,
        personId: String?,
        now: Long
    ) {
        val memory = smartDao.getSavedPersonMemoryById(memoryId) ?: return
        val hasExcluded = smartDao.getAnchorsForMemory(memoryId).any { it.isExcluded }
        val hasRejected = smartDao.getAllRejectedMerges().any {
            it.memoryIdA == memoryId || it.memoryIdB == memoryId
        }
        if (!PersonMemoryEngine.hasMeaningfulUserState(memory, hasExcluded, hasRejected)) {
            smartDao.deleteAnchorsForMemory(memoryId)
            smartDao.deleteSavedPersonMemories(listOf(memoryId))
            if (personId != null) {
                smartDao.updatePersonMemoryId(personId, null, now)
            }
        }
    }

    private fun DetectedFaceEntity.toSavedAnchor(
        memoryId: String,
        originGroupId: String,
        isUserAssigned: Boolean,
        isExcluded: Boolean,
        now: Long
    ): SavedPersonAnchorEntity = SavedPersonAnchorEntity(
        anchorId = newAnchorId(),
        memoryId = memoryId,
        itemId = itemId,
        bboxLeft = bboxLeft,
        bboxTop = bboxTop,
        bboxRight = bboxRight,
        bboxBottom = bboxBottom,
        originGroupId = originGroupId,
        isUserAssigned = isUserAssigned,
        isExcluded = isExcluded,
        qualityScore = qualityScore,
        updatedAtEpochMs = now
    )

    private fun newMemoryId(): String = "mem_${UUID.randomUUID().toString().take(12)}"
    private fun newAnchorId(): String = "anc_${UUID.randomUUID().toString().take(16)}"

    /**
     * Observes privacy-filtered [PersonSummary] items computed exclusively from [visibleItemIdsFlow]
     * so faces inside locked or hidden albums NEVER leak into People, Search, or Photo Counts.
     */
    fun observeVisiblePersons(
        visibleItemIdsFlow: Flow<Set<String>>,
        includeHidden: Boolean = false
    ): Flow<List<PersonSummary>> = combine(
        allPersonsFlow,
        allActiveLightFacesFlow,
        visibleItemIdsFlow,
        preferencesManager.preferencesFlow.map { it.skipYoungChildrenInPeople }.distinctUntilChanged()
    ) { persons, faces, visibleIds, skipYoungChildren ->
        buildVisiblePersonSummaries(persons, faces, visibleIds, includeHidden, skipYoungChildren)
    }.flowOn(Dispatchers.Default)

    private fun buildVisiblePersonSummaries(
        persons: List<PersonClusterEntity>,
        faces: List<LightFaceRow>,
        visibleIds: Set<String>,
        includeHidden: Boolean,
        skipYoungChildren: Boolean = false
    ): List<PersonSummary> {
        if (persons.isEmpty() || visibleIds.isEmpty()) return emptyList()
        val facesByPerson = HashMap<String, MutableList<LightFaceRow>>(persons.size)
        for (face in faces) {
            val pid = face.personId ?: continue
            if (face.itemId !in visibleIds) continue
            facesByPerson.getOrPut(pid) { mutableListOf() }.add(face)
        }

        return persons.mapNotNull { person ->
            if (!includeHidden && person.isHidden) return@mapNotNull null
            if (skipYoungChildren &&
                person.isInfantOrToddler &&
                person.name.isBlank() &&
                !person.isFavorite
            ) {
                return@mapNotNull null
            }
            val personFaces = facesByPerson[person.personId] ?: return@mapNotNull null
            if (personFaces.isEmpty()) return@mapNotNull null
            val photoIds = personFaces.mapTo(LinkedHashSet(personFaces.size)) { it.itemId }

            // Strictly hide 1-photo random stray dogs/cats until a pet appears in multiple photos
            if (!PetRecognitionEngine.shouldDisplayCluster(
                    entityKind = person.entityKind,
                    photoCount = photoIds.size,
                    isNamed = person.name.isNotBlank(),
                    isFavorite = person.isFavorite
                )
            ) {
                return@mapNotNull null
            }

            // Ensure the cover avatar itself belongs to a visible (unlocked) photo
            val safeCoverFace = personFaces.firstOrNull {
                it.faceId == person.coverFaceId && !it.cropPath.isNullOrBlank()
            } ?: personFaces.maxByOrNull { it.qualityScore }

            val decodedProtos = if (person.prototypesBlob.isNotEmpty()) {
                FaceClusteringEngine.decodePrototypes(person.prototypesBlob)
            } else {
                emptyList()
            }
            val hasMultiAge = if (person.isPet) {
                decodedProtos.size >= 2
            } else {
                decodedProtos.mapTo(HashSet()) { it.ageBand }.size >= 2
            }

            PersonSummary(
                personId = person.personId,
                name = person.name,
                isHidden = person.isHidden,
                isFavorite = person.isFavorite,
                coverCropPath = safeCoverFace?.cropPath ?: person.coverCropPath?.takeIf { person.coverPhotoId in visibleIds },
                coverPhotoId = safeCoverFace?.itemId ?: person.coverPhotoId?.takeIf { it in visibleIds },
                photoCount = photoIds.size,
                photoIds = photoIds,
                entityKind = person.entityKind,
                ageBand = person.ageBand,
                minPhotoEpochMs = person.minPhotoEpochMs,
                maxPhotoEpochMs = person.maxPhotoEpochMs,
                hasLinkedMultiAgePrototypes = hasMultiAge
            )
        }.sortedWith(
            compareByDescending<PersonSummary> { it.isFavorite }
                .thenBy { if (it.isNamed) 0 else 1 }
                .thenByDescending { it.photoCount }
                .thenBy { it.name.lowercase(Locale.US) }
        )
    }

    /**
     * Incrementally scans ONLY unindexed or modified local & connected Google Drive photos/videos
     * for faces + objects/scenes, strictly excluding all locked & hidden albums (and Drive subtrees).
     *
     * Optimized for 30,000+ photo libraries:
     *  - Reads only lightweight `(itemId, dateModifiedMs)` stamps from Room so 30,000 already-scanned
     *    photos are skipped in milliseconds and only brand-new photos are processed.
     *  - Commits progress checkpoints every 20 photos so pausing, locking the screen, losing Wi-Fi,
     *    or rebooting never loses progress or re-scans completed items.
     */
    suspend fun syncSmartIndex(
        maxNewItemsPerRun: Int = 120,
        includeDrive: Boolean = true,
        respectWifiOnlyForDrive: Boolean = true,
        requireWifiThroughout: Boolean = false,
        runningInBackgroundService: Boolean = false,
        shouldStop: () -> Boolean = { false },
        onProgressUpdate: (suspend (SmartIndexProgress) -> Unit)? = null
    ): ScanRunOutcome = withContext(Dispatchers.IO) {
        if (!scanMutex.tryLock()) return@withContext ScanRunOutcome.ALREADY_BUSY
        pauseRequested = false
        try {
            ensurePersonMemoryMigrated()
            ensureAiIndexVersionCurrent()

            val blockedFolderIds = computeBlockedFolderIdsFromDb()

            // Gather eligible local photos AND videos (1 fast thumbnail frame per video),
            // strictly skipping locked, hidden, and hidden-on-disk vault files!
            val localCandidates = if (localMediaRepository.hasMediaPermission()) {
                localMediaRepository.getCachedAllMedia().ifEmpty {
                    runCatching { localMediaRepository.observeAllLocalMedia().first() }.getOrDefault(emptyList())
                }.filter { item ->
                    item.isLocal &&
                        !item.isRaw &&
                        !item.localContentUri.isNullOrBlank() &&
                        item.parentId !in blockedFolderIds &&
                        !HiddenLockedFolderManager.isHiddenFileUri(item.localContentUri)
                }
            } else {
                emptyList()
            }

            // Gather eligible connected Google Drive photos AND videos (via lightweight server thumbnails),
            // strictly skipping locked & hidden Drive subtrees!
            val driveCandidates = if (includeDrive) {
                driveItemDao.getAllNonTrashedMediaSync()
                    .asSequence()
                    .map(DriveMapper::entityToMediaItem)
                    .filter { item ->
                        item.parentId !in blockedFolderIds &&
                            (!item.thumbnailLink.isNullOrBlank() || (!item.isVideo && offlineMediaManager.getOfflineFilePath(item.id) != null))
                    }
                    .toList()
            } else {
                emptyList()
            }

            val allEligible = (localCandidates + driveCandidates)
                .distinctBy { it.id }
                .sortedWith(
                    compareBy<MediaItem> { scanPriority(it) }
                        .thenByDescending { it.createdTimeEpochMs }
                )

            // Purge any previously cached face/object data that now belongs to a locked/hidden album
            purgeBlockedItemsFromCache(blockedFolderIds)

            // One-time fast upgrade of any legacy rotated black-corner avatars to clean unrotated
            // face-centered crops (preserves all person names, favorites, clusters, and embeddings!)
            migrateLegacyRotatedAvatarsIfNeeded(allEligible)

            // One-time targeted backfill grouping already-indexed domestic dog & cat photos into
            // Pets without re-scanning the rest of the library!
            backfillPetsFromIndexedPhotosIfNeeded(allEligible)

            // One-time fast verification pruning previously detected 3D prints, figurines & inanimate
            // false positives from unnamed, unpinned human clusters (never touches named/pinned people!)
            pruneExistingInanimateFalseFacesIfNeeded()

            // Fast 2-column SQLite stamp lookup (scales cleanly to 30,000+ photos in ~20ms)
            val stampRows = smartDao.getIndexedItemStamps()
            val existingStamps = HashMap<String, Long>(stampRows.size * 2)
            for (row in stampRows) {
                existingStamps[row.itemId] = row.dateModifiedMs
            }

            val unindexedAll = filterUnindexedItems(allEligible, existingStamps)
            val totalEligible = allEligible.size
            val alreadyIndexed = (totalEligible - unindexedAll.size).coerceAtLeast(0)

            // Clean up deleted-photo orphans periodically so the index never grows unbounded
            if (includeDrive && localMediaRepository.hasMediaPermission() && existingStamps.size > totalEligible + ORPHAN_PRUNE_THRESHOLD) {
                val eligibleIds = allEligible.mapTo(HashSet(totalEligible)) { it.id }
                val deletedIds = existingStamps.keys.filter { it !in eligibleIds }
                if (deletedIds.isNotEmpty()) {
                    purgeItemIdsFromCache(deletedIds)
                }
            }

            if (unindexedAll.isEmpty()) {
                runCatching { reconcileSavedPersonMemoriesLocked() }
                val doneProgress = SmartIndexProgress(
                    isIndexing = false,
                    scannedInRun = 0,
                    totalInRun = 0,
                    totalIndexedPhotos = totalEligible,
                    totalEligiblePhotos = totalEligible,
                    remainingPhotos = 0,
                    isRunningInBackground = false,
                    statusText = null
                )
                _progress.value = doneProgress
                onProgressUpdate?.invoke(doneProgress)
                return@withContext ScanRunOutcome.COMPLETED_ALL
            }

            val prefs = runCatching { preferencesManager.getCurrentPreferences() }.getOrNull()
            val net = networkMonitor.networkState.value
            if (shouldStopScanForWifi(requireWifiThroughout = requireWifiThroughout, isUnmeteredWifi = net.isUnmeteredWifi)) {
                val waitingProgress = SmartIndexProgress(
                    isIndexing = false,
                    scannedInRun = 0,
                    totalInRun = 0,
                    totalIndexedPhotos = alreadyIndexed,
                    totalEligiblePhotos = totalEligible,
                    remainingPhotos = unindexedAll.size,
                    isRunningInBackground = false,
                    statusText = "Paused · resumes automatically on Wi-Fi"
                )
                _progress.value = waitingProgress
                onProgressUpdate?.invoke(waitingProgress)
                return@withContext ScanRunOutcome.WAITING_FOR_WIFI
            }

            val canFetchOnlineDrive = net.isOnline && (!respectWifiOnlyForDrive || prefs?.wifiOnlyHighRes != true || net.isUnmeteredWifi)
            val filteredByNetwork = if (canFetchOnlineDrive) {
                unindexedAll
            } else {
                unindexedAll.filter { it.isLocal || (!it.isVideo && offlineMediaManager.getOfflineFilePath(it.id) != null) }
            }
            val runQueue = if (maxNewItemsPerRun == Int.MAX_VALUE) {
                filteredByNetwork
            } else {
                filteredByNetwork.take(maxNewItemsPerRun)
            }

            if (runQueue.isEmpty()) {
                val waitMsg = if (!net.isOnline) {
                    "Connect to the internet to scan Google Drive items"
                } else {
                    "Waiting for Wi-Fi to scan Google Drive thumbnails"
                }
                val waitingProgress = SmartIndexProgress(
                    isIndexing = false,
                    scannedInRun = 0,
                    totalInRun = 0,
                    totalIndexedPhotos = alreadyIndexed,
                    totalEligiblePhotos = totalEligible,
                    remainingPhotos = unindexedAll.size,
                    isRunningInBackground = false,
                    statusText = waitMsg
                )
                _progress.value = waitingProgress
                onProgressUpdate?.invoke(waitingProgress)
                return@withContext ScanRunOutcome.WAITING_FOR_WIFI
            }

            val savedMemoryLookup = loadSavedMemoryLookup()
            val cityByItemId = loadCityByItemIdMap()
            val inMemoryClusters = loadInMemoryClustersWithContext()

            var processedInQueue = 0
            var newlyIndexedCount = 0
            var stoppedForWifi = false
            var stoppedByUserOrSystem = false
            val totalRun = runQueue.size
            val initialProgress = SmartIndexProgress(
                isIndexing = true,
                scannedInRun = 0,
                totalInRun = totalRun,
                totalIndexedPhotos = alreadyIndexed,
                totalEligiblePhotos = totalEligible,
                remainingPhotos = unindexedAll.size,
                isRunningInBackground = runningInBackgroundService,
                statusText = if (runningInBackgroundService && requireWifiThroughout) {
                    "Scanning on Wi-Fi · safe to lock screen"
                } else if (runningInBackgroundService) {
                    "Scanning in background · safe to lock screen"
                } else {
                    "Scanning new photos & videos…"
                }
            )
            _progress.value = initialProgress
            onProgressUpdate?.invoke(initialProgress)

            val pendingIndexBatch = ArrayList<PhotoSmartIndexEntity>(BATCH_WRITE_SIZE)
            val pendingFacesBatch = ArrayList<DetectedFaceEntity>(BATCH_WRITE_SIZE * 2)
            val dirtyClusterIds = LinkedHashSet<String>()

            suspend fun flushPending() {
                if (pendingIndexBatch.isEmpty() && pendingFacesBatch.isEmpty() && dirtyClusterIds.isEmpty()) return
                val indicesToWrite = pendingIndexBatch.toList()
                val facesToWrite = pendingFacesBatch.toList()
                val clustersToWrite = dirtyClusterIds.mapNotNull { inMemoryClusters[it]?.entity }
                database.withTransaction {
                    if (clustersToWrite.isNotEmpty()) smartDao.upsertPersons(clustersToWrite)
                    if (facesToWrite.isNotEmpty()) smartDao.upsertFaces(facesToWrite)
                    if (indicesToWrite.isNotEmpty()) smartDao.upsertSmartIndex(indicesToWrite)
                }
                pendingIndexBatch.clear()
                pendingFacesBatch.clear()
                dirtyClusterIds.clear()
            }

            var activeBlockedIds = blockedFolderIds

            for (item in runQueue) {
                if (pauseRequested || shouldStop()) {
                    stoppedByUserOrSystem = true
                    break
                }
                if (shouldStopScanForWifi(
                        requireWifiThroughout = requireWifiThroughout,
                        isUnmeteredWifi = networkMonitor.networkState.value.isUnmeteredWifi
                    )
                ) {
                    stoppedForWifi = true
                    break
                }

                // Periodically refresh blocked folders (every 30 items instead of 30,000 DB queries!)
                if (processedInQueue > 0 && processedInQueue % BLOCKED_REFRESH_INTERVAL == 0) {
                    activeBlockedIds = computeBlockedFolderIdsFromDb()
                }
                if (item.parentId in activeBlockedIds) {
                    processedInQueue++
                    continue
                }

                val bitmap = decodeScanBitmap(item)
                if (bitmap == null) {
                    // For local files that genuinely fail to decode (corrupt/unsupported), persist an empty
                    // index stamp so future incremental scans never waste battery re-failing on them.
                    // For Drive items (which may fail transiently due to network hiccups), do NOT cache empty.
                    if (item.isLocal) {
                        pendingIndexBatch.add(
                            PhotoSmartIndexEntity(
                                itemId = item.id,
                                dateModifiedMs = item.createdTimeEpochMs,
                                faceCount = 0,
                                labelsCsv = "",
                                labelSearchTokens = "",
                                isDriveItem = false,
                                indexedAtEpochMs = System.currentTimeMillis()
                            )
                        )
                        newlyIndexedCount++
                        if (pendingIndexBatch.size >= BATCH_WRITE_SIZE) {
                            flushPending()
                        }
                    }
                    processedInQueue++
                    val stepProgress = SmartIndexProgress(
                        isIndexing = true,
                        scannedInRun = processedInQueue,
                        totalInRun = totalRun,
                        totalIndexedPhotos = (alreadyIndexed + newlyIndexedCount).coerceAtMost(totalEligible),
                        totalEligiblePhotos = totalEligible,
                        remainingPhotos = (unindexedAll.size - newlyIndexedCount).coerceAtLeast(0),
                        isRunningInBackground = runningInBackgroundService,
                        statusText = buildActiveScanStatusText(
                            isLocalItem = item.isLocal,
                            runningInBackground = runningInBackgroundService,
                            requireWifi = requireWifiThroughout
                        )
                    )
                    _progress.value = stepProgress
                    onProgressUpdate?.invoke(stepProgress)
                    continue
                }

                try {
                    val inputImage = InputImage.fromBitmap(bitmap, 0)
                    val facesResult = runCatching {
                        Tasks.await(faceDetector.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                    }
                    val labelsResult = runCatching {
                        Tasks.await(imageLabeler.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                    }

                    // If Play Services is still downloading unbundled ML Kit models on first launch, stop cleanly without caching empties
                    val faceErr = facesResult.exceptionOrNull()
                    val labelErr = labelsResult.exceptionOrNull()
                    if (isModelDownloadingException(faceErr) || isModelDownloadingException(labelErr)) {
                        flushPending()
                        val dlProgress = SmartIndexProgress(
                            isIndexing = false,
                            scannedInRun = processedInQueue,
                            totalInRun = totalRun,
                            totalIndexedPhotos = (alreadyIndexed + newlyIndexedCount).coerceAtMost(totalEligible),
                            totalEligiblePhotos = totalEligible,
                            remainingPhotos = (unindexedAll.size - newlyIndexedCount).coerceAtLeast(0),
                            isDownloadingModels = true,
                            isRunningInBackground = false,
                            statusText = "Downloading on-device AI models via Google Play Services…"
                        )
                        _progress.value = dlProgress
                        onProgressUpdate?.invoke(dlProgress)
                        return@withContext ScanRunOutcome.MODEL_DOWNLOADING
                    }
                    // If Face Detection failed transiently (not 0 faces, an actual exception), skip persisting
                    // an empty stamp so this photo will be retried cleanly instead of permanently marked empty.
                    if (faceErr != null) {
                        processedInQueue++
                        continue
                    }

                    val detectedFaces = facesResult.getOrDefault(emptyList())
                    val rawMlLabels = labelsResult.getOrDefault(emptyList())
                        .map { it.text to it.confidence }
                    // Full ImageNet softmax: animals are judged by summed group probability
                    // (all dog breeds vs all primates vs all birds ...), never by one look-alike class.
                    val wholeProbs = objectEngine.classifyProbabilities(bitmap)
                    val wholeAnimal = wholeProbs?.let { AnimalTaxonomy.analyze(it) }
                    val rawImageNetLabels = if (wholeProbs != null) {
                        objectEngine.topLabels(wholeProbs, topK = 5, minConfidence = 0.22f, excludeAnimals = true)
                    } else {
                        emptyList()
                    }
                    val animalSpecificLabel = if (wholeProbs != null && wholeAnimal != null) {
                        wholeAnimal.dominantTopIndex
                            .takeIf { idx -> idx >= 0 && (wholeProbs.getOrNull(idx) ?: 0f) >= 0.25f }
                            ?.let { idx -> objectEngine.labelAt(idx) }
                    } else null

                    val mergedObjects = SmartObjectVocabulary.mergeSceneAndObjectLabels(
                        mlKitLabels = rawMlLabels,
                        imageNetLabels = rawImageNetLabels,
                        animal = wholeAnimal,
                        animalSpecificLabel = animalSpecificLabel
                    )
                    val now = System.currentTimeMillis()
                    val skipYoungChildren = preferencesManager.latestPreferences.skipYoungChildrenInPeople
                    var acceptedFaces = 0

                    val groupDetection = detectAllFacesWithGroupPass(
                        baseBitmap = bitmap,
                        item = item,
                        pass1MlFaces = detectedFaces,
                        wholePhotoMlLabels = rawMlLabels,
                        wholePhotoAnimal = wholeAnimal
                    )
                    val processedHumanFaces: List<DetectedFaceEntity>
                    try {
                        processedHumanFaces = processPhotoFaces(
                            bitmap = groupDetection.workingBitmap,
                            item = item,
                            candidates = groupDetection.candidates,
                            isGroupScene = groupDetection.isGroupScene,
                            now = now,
                            clusters = inMemoryClusters,
                            dirtyClusterIds = dirtyClusterIds,
                            wholePhotoAnimal = wholeAnimal,
                            wholePhotoMlLabels = rawMlLabels,
                            savedMemoryLookup = savedMemoryLookup,
                            skipYoungChildren = skipYoungChildren,
                            photoCity = cityByItemId[item.id]
                        )
                        acceptedFaces = processedHumanFaces.size
                        pendingFacesBatch.addAll(processedHumanFaces)
                    } finally {
                        if (groupDetection.ownsWorkingBitmap) {
                            groupDetection.workingBitmap.recycle()
                        }
                    }

                    // Multi-pet detection (dogs, cats, bunnies, hamsters/guinea pigs, pet parrots — multiple per photo!)
                    val humanBoxes = processedHumanFaces.map {
                        PersonMemoryEngine.FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                    }
                    val ownerAdultIds = processedHumanFaces.mapNotNullTo(HashSet()) { f ->
                        val pid = f.personId ?: return@mapNotNullTo null
                        val st = inMemoryClusters[pid]
                        if (st != null && !st.entity.isPet && !st.resolvedAgeBand().isYouth) pid else null
                    }
                    val processedPets = processDomesticPets(
                        bitmap = bitmap,
                        item = item,
                        wholeProbs = wholeProbs,
                        wholeAnimal = wholeAnimal,
                        rawMlLabels = rawMlLabels,
                        now = now,
                        clusters = inMemoryClusters,
                        dirtyClusterIds = dirtyClusterIds,
                        savedMemoryLookup = savedMemoryLookup,
                        humanFaceBoxes = humanBoxes,
                        coOccurringAdultIds = ownerAdultIds,
                        photoCity = cityByItemId[item.id]
                    )
                    pendingFacesBatch.addAll(processedPets)

                    // Multi-frame local video sampling catches people & pets entering mid-video!
                    if (item.isLocal && item.isVideo) {
                        val seenIdsInVideo = HashSet<String>(processedHumanFaces.size + processedPets.size).apply {
                            processedHumanFaces.mapNotNullTo(this) { it.personId }
                            processedPets.mapNotNullTo(this) { it.personId }
                        }
                        val extraVideoDetections = scanAdditionalVideoFrames(
                            item = item,
                            now = now,
                            clusters = inMemoryClusters,
                            dirtyClusterIds = dirtyClusterIds,
                            savedMemoryLookup = savedMemoryLookup,
                            skipYoungChildren = skipYoungChildren,
                            photoCity = cityByItemId[item.id],
                            alreadyAssignedPersonIds = seenIdsInVideo
                        )
                        acceptedFaces += extraVideoDetections.count { !isPetFaceId(it.faceId) }
                        pendingFacesBatch.addAll(extraVideoDetections)
                    }

                    pendingIndexBatch.add(
                        PhotoSmartIndexEntity(
                            itemId = item.id,
                            dateModifiedMs = item.createdTimeEpochMs,
                            faceCount = acceptedFaces,
                            labelsCsv = mergedObjects.displayLabels.joinToString(","),
                            labelSearchTokens = mergedObjects.searchTokens,
                            isDriveItem = !item.isLocal,
                            indexedAtEpochMs = now
                        )
                    )

                    processedInQueue++
                    newlyIndexedCount++
                    if (pendingIndexBatch.size >= BATCH_WRITE_SIZE) {
                        flushPending()
                    }
                    // Periodically consolidate split clusters & re-apply saved memories during large 30k runs
                    if (newlyIndexedCount % PERIODIC_CONSOLIDATE_INTERVAL == 0) {
                        flushPending()
                        runCatching { reconcileSavedPersonMemoriesLocked() }
                        runCatching { consolidateSplitClusters() }
                        // Reload in-memory clusters so absorbed clusters never get resurrected
                        inMemoryClusters.clear()
                        inMemoryClusters.putAll(loadInMemoryClustersWithContext())
                    }
                    val stepProgress = SmartIndexProgress(
                        isIndexing = true,
                        scannedInRun = processedInQueue,
                        totalInRun = totalRun,
                        totalIndexedPhotos = (alreadyIndexed + newlyIndexedCount).coerceAtMost(totalEligible),
                        totalEligiblePhotos = totalEligible,
                        remainingPhotos = (unindexedAll.size - newlyIndexedCount).coerceAtLeast(0),
                        isRunningInBackground = runningInBackgroundService,
                        statusText = buildActiveScanStatusText(
                            isLocalItem = item.isLocal,
                            runningInBackground = runningInBackgroundService,
                            requireWifi = requireWifiThroughout
                        )
                    )
                    _progress.value = stepProgress
                    onProgressUpdate?.invoke(stepProgress)
                } finally {
                    bitmap.recycle()
                }
            }

            flushPending()

            // Post-scan durable memory restoration (names, combines, covers) & split cluster consolidation
            if (newlyIndexedCount > 0) {
                runCatching { reconcileSavedPersonMemoriesLocked() }
                runCatching { consolidateSplitClusters() }
            }

            val finalRemaining = (unindexedAll.size - newlyIndexedCount).coerceAtLeast(0)
            val finalStatus = when {
                stoppedForWifi -> "Paused · resumes automatically on Wi-Fi"
                stoppedByUserOrSystem && finalRemaining > 0 -> "Paused · $finalRemaining remaining"
                else -> null
            }
            val finalProgress = SmartIndexProgress(
                isIndexing = false,
                scannedInRun = processedInQueue,
                totalInRun = totalRun,
                totalIndexedPhotos = (alreadyIndexed + newlyIndexedCount).coerceAtMost(totalEligible),
                totalEligiblePhotos = totalEligible,
                remainingPhotos = finalRemaining,
                isRunningInBackground = false,
                statusText = finalStatus
            )
            _progress.value = finalProgress
            onProgressUpdate?.invoke(finalProgress)

            when {
                stoppedForWifi -> ScanRunOutcome.WAITING_FOR_WIFI
                stoppedByUserOrSystem -> ScanRunOutcome.PAUSED_BY_USER
                finalRemaining == 0 -> ScanRunOutcome.COMPLETED_ALL
                else -> ScanRunOutcome.PARTIAL_BATCH
            }
        } catch (ce: CancellationException) {
            _progress.value = _progress.value.copy(isIndexing = false, isRunningInBackground = false)
            throw ce
        } catch (_: Throwable) {
            _progress.value = _progress.value.copy(isIndexing = false, isRunningInBackground = false)
            ScanRunOutcome.PARTIAL_BATCH
        } finally {
            scanMutex.unlock()
        }
    }

    private data class GroupDetectionResult(
        val workingBitmap: Bitmap,
        val ownsWorkingBitmap: Boolean,
        val candidates: List<FaceEmbeddingEngine.DetectedFaceCandidate>,
        val isGroupScene: Boolean
    )

    private data class PreparedPhotoFace(
        val faceIndex: Int,
        val faceId: String,
        val embedding: FloatArray,
        val quality: Float,
        val cropPath: String?,
        val box: PersonMemoryEngine.FaceBox,
        val ageBand: FaceClusteringEngine.FaceAgeBand,
        val excludedMemoryIds: Set<String>,
        val positiveAnchor: PersonMemoryEngine.PositiveAnchorMatch?,
        val isSideProfileOnly: Boolean = false,
        val sharpnessScore: Float = 0f,
        val isBackgroundPasserby: Boolean = false
    )

    private fun hasWholePhotoGroupCue(wholePhotoMlLabels: List<Pair<String, Float>>): Boolean =
        wholePhotoMlLabels.any { (raw, conf) ->
            conf >= 0.52f && raw.trim().lowercase(Locale.US) in WHOLE_PHOTO_GROUP_SCENE_LABELS
        }

    private fun hasWholePhotoHumanOrGroupCue(wholePhotoMlLabels: List<Pair<String, Float>>): Boolean =
        wholePhotoMlLabels.any { (raw, conf) ->
            conf >= 0.55f && raw.trim().lowercase(Locale.US) in WHOLE_PHOTO_HUMAN_OR_GROUP_LABELS
        }

    private fun detectionPriorityScore(
        cand: FaceEmbeddingEngine.DetectedFaceCandidate,
        imageWidth: Float
    ): Float {
        val sizeBonus = if (imageWidth > 0f) (cand.width / imageWidth).coerceIn(0f, 0.5f) else 0f
        return cand.landmarkCompletenessCount * 4f +
            (if (cand.hasClassification) 2f else 0f) +
            (if (cand.sourceTileScale > 1.1f) 1.5f else 0f) +
            sizeBonus
    }

    /**
     * Padded downscale rescue pass: ML Kit's accurate detector occasionally misses very large
     * close-up portraits or edge-cropped selfies (>45% frame width or touching borders) while
     * still detecting small background people. Shrinking the image to 65% inside a neutral gray
     * padded canvas immediately recovers those foreground main subjects.
     */
    private fun runPaddedCloseupFacePass(source: Bitmap): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        val sw = source.width
        val sh = source.height
        if (sw < 120 || sh < 120) return emptyList()
        val maxDim = maxOf(sw, sh).toFloat()
        val baseDown = if (maxDim > 960f) 960f / maxDim else 1f
        val canvasW = (sw * baseDown).toInt().coerceAtLeast(160)
        val canvasH = (sh * baseDown).toInt().coerceAtLeast(160)
        val innerFraction = 0.66f
        val drawW = canvasW * innerFraction
        val drawH = canvasH * innerFraction
        val padX = (canvasW - drawW) * 0.5f
        val padY = (canvasH - drawH) * 0.5f

        val padded = runCatching { Bitmap.createBitmap(canvasW, canvasH, Bitmap.Config.ARGB_8888) }.getOrNull()
            ?: return emptyList()
        return try {
            val canvas = Canvas(padded)
            canvas.drawColor(Color.rgb(128, 128, 128))
            val dst = RectF(padX, padY, padX + drawW, padY + drawH)
            canvas.drawBitmap(source, null, dst, Paint(Paint.FILTER_BITMAP_FLAG))

            val mlFaces = runCatching {
                Tasks.await(
                    faceDetector.process(InputImage.fromBitmap(padded, 0)),
                    ML_TIMEOUT_SEC,
                    TimeUnit.SECONDS
                )
            }.getOrDefault(emptyList())
            val invScaleX = sw.toFloat() / drawW.coerceAtLeast(1f)
            val invScaleY = sh.toFloat() / drawH.coerceAtLeast(1f)
            mlFaces.map { face ->
                val raw = FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(
                    face = face,
                    offsetX = -padX,
                    offsetY = -padY,
                    sourceTileScale = 0.85f
                )
                raw.scaledTo(invScaleX, invScaleY)
            }
        } finally {
            padded.recycle()
        }
    }

    /**
     * Shadow-lift gamma rescue pass: recovers backlit or shadowed foreground subjects (e.g.
     * standing in front of a bright sky/window where sunlit background strangers get detected
     * while the darker main subject is missed).
     */
    private fun runShadowLiftFacePass(source: Bitmap): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        val sw = source.width
        val sh = source.height
        if (sw < 120 || sh < 120) return emptyList()
        val maxDim = maxOf(sw, sh).toFloat()
        val scale = if (maxDim > 768f) 768f / maxDim else 1f
        val tw = (sw * scale).toInt().coerceAtLeast(120)
        val th = (sh * scale).toInt().coerceAtLeast(120)

        val lifted = runCatching { Bitmap.createBitmap(tw, th, Bitmap.Config.ARGB_8888) }.getOrNull()
            ?: return emptyList()
        return try {
            val canvas = Canvas(lifted)
            canvas.drawBitmap(source, null, RectF(0f, 0f, tw.toFloat(), th.toFloat()), Paint(Paint.FILTER_BITMAP_FLAG))
            applyShadowLiftInPlace(lifted)
            val mlFaces = runCatching {
                Tasks.await(
                    faceDetector.process(InputImage.fromBitmap(lifted, 0)),
                    ML_TIMEOUT_SEC,
                    TimeUnit.SECONDS
                )
            }.getOrDefault(emptyList())
            val invX = sw.toFloat() / tw.toFloat()
            val invY = sh.toFloat() / th.toFloat()
            mlFaces.map { face ->
                FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(face, sourceTileScale = 0.9f)
                    .scaledTo(invX, invY)
            }
        } finally {
            lifted.recycle()
        }
    }

    private fun applyShadowLiftInPlace(bitmap: Bitmap) {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val lut = SHADOW_LIFT_GAMMA_LUT
        for (i in pixels.indices) {
            val px = pixels[i]
            val a = px ushr 24
            val r = lut[(px ushr 16) and 0xFF]
            val g = lut[(px ushr 8) and 0xFF]
            val b = lut[px and 0xFF]
            pixels[i] = (a shl 24) or (r shl 16) or (g shl 8) or b
        }
        bitmap.setPixels(pixels, 0, w, 0, 0, w, h)
    }

    private data class CropVisualQuality(
        val sharpness: Float,
        val contrast: Float
    )

    /**
     * Fast single-pass Laplacian sharpness + luma contrast metric over the center 64×64 patch of a
     * face verification crop. Drops unreadable blurry/washed-out background smudges and separates
     * bokeh-blurred bystanders from sharp foreground/group subjects.
     */
    private fun computeCropVisualQuality(crop: Bitmap): CropVisualQuality {
        val w = crop.width
        val h = crop.height
        if (w < 24 || h < 24) return CropVisualQuality(0f, 0f)
        val x0 = (w * 0.20f).toInt().coerceIn(0, w - 16)
        val y0 = (h * 0.20f).toInt().coerceIn(0, h - 16)
        val pw = (w * 0.60f).toInt().coerceIn(16, minOf(64, w - x0))
        val ph = (h * 0.60f).toInt().coerceIn(16, minOf(64, h - y0))
        val pixels = IntArray(pw * ph)
        crop.getPixels(pixels, 0, pw, x0, y0, pw, ph)
        val luma = FloatArray(pw * ph)
        var lumaSum = 0.0
        var lumaSumSq = 0.0
        for (idx in pixels.indices) {
            val p = pixels[idx]
            val yVal = ((p ushr 16) and 0xFF) * 0.299f +
                ((p ushr 8) and 0xFF) * 0.587f +
                (p and 0xFF) * 0.114f
            luma[idx] = yVal
            lumaSum += yVal
            lumaSumSq += yVal * yVal
        }
        val nLuma = pixels.size.coerceAtLeast(1)
        val lumaMean = lumaSum / nLuma
        val contrastStd = kotlin.math.sqrt((lumaSumSq / nLuma - lumaMean * lumaMean).coerceAtLeast(0.0)).toFloat()

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in 1 until ph - 1) {
            val row = y * pw
            for (x in 1 until pw - 1) {
                val lap = -4f * luma[row + x] +
                    luma[row + x - 1] + luma[row + x + 1] +
                    luma[row - pw + x] + luma[row + pw + x]
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        if (count <= 0) return CropVisualQuality(0f, contrastStd)
        val mean = sum / count
        val variance = (sumSq / count - mean * mean).coerceAtLeast(0.0)
        return CropVisualQuality(
            sharpness = kotlin.math.sqrt(variance).toFloat(),
            contrast = contrastStd
        )
    }

    /**
     * Multi-pass face detection specifically designed so:
     *  - Main foreground subjects (large close-ups, edge-cropped selfies, backlit/shadowed portraits)
     *    are NEVER missed even when tiny background people are detected in Pass 1.
     *  - Crowded / distant group photos run overlapping high-resolution tiles (plus a centered
     *    portrait tile so 2×2 seams never split a center subject) and deduplicate cleanly via NMS.
     *  - Clean solo portraits, landscapes, food, and screenshots stay fast (zero wasted work).
     */
    private fun detectAllFacesWithGroupPass(
        baseBitmap: Bitmap,
        item: MediaItem,
        pass1MlFaces: List<Face>,
        wholePhotoMlLabels: List<Pair<String, Float>>,
        wholePhotoAnimal: AnimalTaxonomy.Analysis? = null,
        forceDeepRescue: Boolean = false
    ): GroupDetectionResult {
        val pass1Candidates = pass1MlFaces.map { FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(it) }
        val baseW = baseBitmap.width.toFloat().coerceAtLeast(1f)
        val baseH = baseBitmap.height.toFloat().coerceAtLeast(1f)
        val hasGroupLabel = hasWholePhotoGroupCue(wholePhotoMlLabels)
        val hasHumanOrGroupCue = hasWholePhotoHumanOrGroupCue(wholePhotoMlLabels)
        val hasDistantHumanCue = pass1Candidates.isEmpty() && (wholePhotoAnimal?.humanCueMass ?: 0f) >= 0.25f

        val rescueCandidates = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(pass1Candidates.size + 6)
        rescueCandidates.addAll(pass1Candidates)

        // Foreground Main-Subject Rescue Pass 1: Padded downscale catches close-up/edge-cropped main
        // subjects that ML Kit skips at 1× (including when only tiny background faces appeared in Pass 1!).
        val hasClearForegroundPass1 = rescueCandidates.any { it.width >= baseW * 0.11f }
        if (forceDeepRescue || (!hasClearForegroundPass1 && (pass1Candidates.isNotEmpty() || hasHumanOrGroupCue || hasDistantHumanCue))) {
            rescueCandidates.addAll(runPaddedCloseupFacePass(baseBitmap))
        }

        // Foreground Main-Subject Rescue Pass 2: Shadow-lift gamma recovers backlit foreground subjects
        // standing against bright sky/windows when sunlit background faces were detected instead!
        val hasForegroundAfterPad = rescueCandidates.any { it.width >= baseW * 0.10f }
        if (forceDeepRescue || (!hasForegroundAfterPad && (pass1Candidates.isNotEmpty() || hasHumanOrGroupCue || hasDistantHumanCue))) {
            rescueCandidates.addAll(runShadowLiftFacePass(baseBitmap))
        }

        val preTileMerged = FaceClusteringEngine.deduplicateDetectedFaces(
            items = rescueCandidates,
            boxOf = { it.toNormalizedBox(baseW, baseH) },
            scoreOf = { detectionPriorityScore(it, baseW) }
        )

        val hasSmallSingleFace = preTileMerged.size == 1 && preTileMerged[0].width < baseW * 0.14f
        val shouldTile = forceDeepRescue ||
            preTileMerged.size >= 2 ||
            hasSmallSingleFace ||
            hasDistantHumanCue ||
            (preTileMerged.size <= 1 && hasHumanOrGroupCue)

        if (!shouldTile) {
            return GroupDetectionResult(
                workingBitmap = baseBitmap,
                ownsWorkingBitmap = false,
                candidates = preTileMerged,
                isGroupScene = hasGroupLabel
            )
        }

        val hasTinyFaces = forceDeepRescue ||
            preTileMerged.isEmpty() ||
            preTileMerged.size >= 3 ||
            preTileMerged.any { it.width < baseW * 0.085f }
        val upgradedBitmap = if (hasTinyFaces && !item.isVideo) {
            decodeGroupHiResBitmap(item, minRequiredWidth = baseBitmap.width + 64)
        } else {
            null
        }
        val workBitmap = upgradedBitmap ?: baseBitmap
        val ownsWorkBitmap = upgradedBitmap != null
        val scaleX = workBitmap.width.toFloat() / baseW
        val scaleY = workBitmap.height.toFloat() / baseH

        val scaledPass1 = if (ownsWorkBitmap) {
            preTileMerged.map { it.scaledTo(scaleX, scaleY) }
        } else {
            preTileMerged
        }

        val lacksForegroundFace = scaledPass1.none { it.width >= workBitmap.width * 0.12f }
        val tiles = FaceClusteringEngine.computeGroupTileRegions(
            imageWidth = workBitmap.width,
            imageHeight = workBitmap.height,
            faceCountPass1 = scaledPass1.size,
            hasSmallFaces = hasTinyFaces || hasSmallSingleFace,
            includeCenterPortraitTile = forceDeepRescue || lacksForegroundFace
        )
        if (tiles.isEmpty()) {
            return GroupDetectionResult(
                workingBitmap = workBitmap,
                ownsWorkingBitmap = ownsWorkBitmap,
                candidates = scaledPass1,
                isGroupScene = scaledPass1.size >= 2 || hasGroupLabel
            )
        }

        val allDetections = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(scaledPass1.size + tiles.size * 4)
        allDetections.addAll(scaledPass1)

        for (tile in tiles) {
            val tileBmp = runCatching {
                Bitmap.createBitmap(workBitmap, tile.left, tile.top, tile.width, tile.height)
            }.getOrNull() ?: continue
            try {
                val tileFaces = runCatching {
                    Tasks.await(
                        faceDetector.process(InputImage.fromBitmap(tileBmp, 0)),
                        ML_TIMEOUT_SEC,
                        TimeUnit.SECONDS
                    )
                }.getOrDefault(emptyList())
                val tileScale = workBitmap.width.toFloat() / tile.width.toFloat().coerceAtLeast(1f)
                for (mlFace in tileFaces) {
                    val mapped = FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(
                        face = mlFace,
                        offsetX = tile.left.toFloat(),
                        offsetY = tile.top.toFloat(),
                        sourceTileScale = tileScale
                    )
                    // Skip faces cut off by an interior tile border — the overlapping neighbor tile sees them whole!
                    if (FaceClusteringEngine.isClippedByInteriorTileBorder(
                            faceLeft = mapped.left,
                            faceTop = mapped.top,
                            faceRight = mapped.right,
                            faceBottom = mapped.bottom,
                            tile = tile,
                            fullWidth = workBitmap.width,
                            fullHeight = workBitmap.height
                        )
                    ) {
                        continue
                    }
                    allDetections.add(mapped)
                }
            } finally {
                tileBmp.recycle()
            }
        }

        val imgW = workBitmap.width.toFloat().coerceAtLeast(1f)
        val imgH = workBitmap.height.toFloat().coerceAtLeast(1f)
        val merged = FaceClusteringEngine.deduplicateDetectedFaces(
            items = allDetections,
            boxOf = { it.toNormalizedBox(imgW, imgH) },
            scoreOf = { detectionPriorityScore(it, imgW) }
        )
        return GroupDetectionResult(
            workingBitmap = workBitmap,
            ownsWorkingBitmap = ownsWorkBitmap,
            candidates = merged,
            isGroupScene = merged.size >= 2 || hasGroupLabel
        )
    }

    /**
     * Two-phase group-aware, youth-safe photo face pipeline:
     *  - Phase A: Strict anatomical geometry gate (group-calibrated), non-human AI crop veto
     *    (tighter crop for small group faces), age-band classification (babies/toddlers/children),
     *    and MobileFaceNet 5-point aligned TTA embedding extraction.
     *  - Phase B: User-saved anchors first (with anti-poison sanity guard on non-user-assigned
     *    rebuilt anchors), then optimal 1-to-1 per-photo cluster assignment so sharp foreground
     *    faces claim their identity before weaker faces, then quality-weighted centroid updates.
     */
    private fun processPhotoFaces(
        bitmap: Bitmap,
        item: MediaItem,
        candidates: List<FaceEmbeddingEngine.DetectedFaceCandidate>,
        isGroupScene: Boolean,
        now: Long,
        clusters: LinkedHashMap<String, MutableClusterState>,
        dirtyClusterIds: LinkedHashSet<String>,
        wholePhotoAnimal: AnimalTaxonomy.Analysis? = null,
        wholePhotoMlLabels: List<Pair<String, Float>> = emptyList(),
        savedMemoryLookup: SavedMemoryLookup = SavedMemoryLookup.EMPTY,
        skipYoungChildren: Boolean = false,
        photoCity: String? = null,
        frameSuffix: String = "",
        alreadyAssignedPersonIds: Set<String> = emptySet()
    ): List<DetectedFaceEntity> {
        if (candidates.isEmpty()) return emptyList()

        val imgW = bitmap.width.toFloat().coerceAtLeast(1f)
        val imgH = bitmap.height.toFloat().coerceAtLeast(1f)
        val isGroupPhoto = isGroupScene || candidates.size >= 2
        val minFacePx = if (isGroupPhoto) 38f else 48f

        // Gate 1 across all candidates first so we know how many anatomically valid human faces sit in this photo.
        // Candid 3/4 side profiles (38..56°) are accepted in attach-only recovery mode (never drift centroids or spawn junk clusters).
        val allowPartialForeground = (wholePhotoAnimal?.animalMass ?: 0f) < 0.18f
        val gate1Passed = ArrayList<Triple<Int, FaceEmbeddingEngine.DetectedFaceCandidate, Boolean>>(candidates.size)
        for ((idx, cand) in candidates.withIndex()) {
            val frontalValid = FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = cand.left,
                bboxTop = cand.top,
                bboxRight = cand.right,
                bboxBottom = cand.bottom,
                imageWidthPx = imgW,
                eulerY = cand.eulerY,
                eulerX = cand.eulerX,
                eyeA = cand.leftEye,
                eyeB = cand.rightEye,
                nose = cand.nose,
                mouth = cand.primaryMouthPoint,
                hasClassification = cand.hasClassification,
                minFacePx = minFacePx,
                isGroupPhoto = isGroupPhoto,
                allowPartialForegroundLandmarks = allowPartialForeground
            )
            if (frontalValid) {
                gate1Passed.add(Triple(idx, cand, false))
            } else if (FaceClusteringEngine.isSideProfileRecoveryValid(
                    bboxLeft = cand.left,
                    bboxTop = cand.top,
                    bboxRight = cand.right,
                    bboxBottom = cand.bottom,
                    imageWidthPx = imgW,
                    eulerY = cand.eulerY,
                    eulerX = cand.eulerX,
                    eyeA = cand.leftEye,
                    eyeB = cand.rightEye,
                    nose = cand.nose,
                    mouth = cand.primaryMouthPoint
                )
            ) {
                gate1Passed.add(Triple(idx, cand, true))
            }
        }
        if (gate1Passed.isEmpty()) return emptyList()

        val confirmedHumanGroupScene = isGroupPhoto && (gate1Passed.size >= 2 || hasWholePhotoGroupCue(wholePhotoMlLabels))
        val singleFaceInPhoto = gate1Passed.size <= 1
        val itemAnchors = savedMemoryLookup.anchorsByItemId[item.id].orEmpty()
        val humanMemoryIds = savedMemoryLookup.memoriesById.values
            .filter { it.entityKind == PersonClusterEntity.KIND_HUMAN }
            .mapTo(HashSet()) { it.memoryId }

        // Phase A: Gate 2 (AI Non-Human Verification) + Age Classification + Gate 3 (5-Point Embedding)
        val rawPrepared = ArrayList<PreparedPhotoFace>(gate1Passed.size)
        for ((idx, cand, isSideProfileOnly) in gate1Passed) {
            // Keep verification crop tight around the face (1.28×) so holding pets or standing near
            // background objects doesn't bleed into the crop and falsely veto a real main subject!
            val verifyPadding = if (cand.width >= 68f) 1.28f else 1.32f
            val verifyBitmap = faceEngine.extractUprightFaceCrop(
                source = bitmap,
                candidate = cand,
                paddingFactor = verifyPadding
            ) ?: continue

            val cropPath: String?
            val embedding: FloatArray?
            val ageBand: FaceClusteringEngine.FaceAgeBand
            val sharpnessScore: Float
            val detectedBox = cand.toNormalizedBox(imgW, imgH)
            val excludedMemoryIds = PersonMemoryEngine.findExcludedMemoryIds(
                detected = detectedBox,
                anchorsForItem = itemAnchors,
                singleFaceInPhoto = singleFaceInPhoto
            )
            val positiveAnchor = PersonMemoryEngine.findBestPositiveMemoryMatch(
                detected = detectedBox,
                anchorsForItem = itemAnchors,
                validMemoryIds = humanMemoryIds,
                excludedMemoryIds = excludedMemoryIds,
                singleFaceInPhoto = singleFaceInPhoto
            )

            try {
                val cropMlLabels = runCatching {
                    Tasks.await(
                        cropVerifierLabeler.process(InputImage.fromBitmap(verifyBitmap, 0)),
                        ML_TIMEOUT_SEC,
                        TimeUnit.SECONDS
                    ).map { it.text to it.confidence }
                }.getOrDefault(emptyList())
                val cropProbs = objectEngine.classifyProbabilities(verifyBitmap)
                val cropImageNetLabels = cropProbs?.let {
                    objectEngine.topLabels(it, topK = 5, minConfidence = 0.16f)
                }.orEmpty()
                val cropAnimal = cropProbs?.let { AnimalTaxonomy.analyze(it) }
                val mlKitHumanConf = cropMlLabels
                    .asSequence()
                    .filter { (label, _) -> label.trim().lowercase(Locale.US) in MLKIT_STRONG_HUMAN_PORTRAIT_LABELS }
                    .maxOfOrNull { it.second } ?: 0f

                if (cropAnimal != null && AnimalTaxonomy.isNonHumanFace(
                        crop = cropAnimal,
                        wholePhoto = wholePhotoAnimal,
                        mlKitHumanConfidence = mlKitHumanConf,
                        hasMlKitCropLabels = cropMlLabels.isNotEmpty(),
                        isConfirmedHumanGroupScene = confirmedHumanGroupScene
                    )
                ) {
                    continue
                }
                if (SmartObjectVocabulary.isNonHumanFaceCrop(
                        cropMlKitLabels = cropMlLabels,
                        cropImageNetLabels = cropImageNetLabels,
                        wholePhotoMlKitLabels = wholePhotoMlLabels,
                        isConfirmedHumanGroupScene = confirmedHumanGroupScene
                    )
                ) {
                    continue
                }

                ageBand = FaceClusteringEngine.classifyFaceAgeBand(
                    cropMlLabels = cropMlLabels,
                    wholePhotoMlLabels = wholePhotoMlLabels,
                    cropInfantCueMass = cropAnimal?.infantCueMass ?: 0f,
                    wholePhotoInfantCueMass = wholePhotoAnimal?.infantCueMass ?: 0f,
                    bboxWidth = cand.width,
                    bboxHeight = cand.height,
                    eulerX = cand.eulerX,
                    eyeA = cand.leftEye,
                    eyeB = cand.rightEye,
                    nose = cand.nose,
                    mouth = cand.primaryMouthPoint,
                    detectedFacesInPhoto = gate1Passed.size
                )

                // Respect user's optional "Skip babies & toddlers" toggle while keeping explicitly
                // named / favorited children intact
                if (skipYoungChildren && ageBand == FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER) {
                    val anchorMem = positiveAnchor?.memoryId?.let { savedMemoryLookup.memoriesById[it] }
                    val isProtectedNamedChild = anchorMem != null &&
                        (anchorMem.name.isNotBlank() || anchorMem.isFavorite || positiveAnchor.isUserAssigned)
                    if (!isProtectedNamedChild) {
                        continue
                    }
                }

                // Gate 2.5: Drop unreadable blurry, out-of-focus bokeh, or washed-out low-res background
                // smudges before generating embeddings (unless explicitly user-assigned!).
                val visualQuality = computeCropVisualQuality(verifyBitmap)
                sharpnessScore = visualQuality.sharpness
                val isUserExplicitAnchor = positiveAnchor?.isUserAssigned == true
                if (!isUserExplicitAnchor && FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                        faceWidthPx = cand.width,
                        faceHeightPx = cand.height,
                        imageWidthPx = imgW,
                        sharpnessScore = visualQuality.sharpness,
                        contrastScore = visualQuality.contrast,
                        isGroupPhoto = confirmedHumanGroupScene
                    )
                ) {
                    continue
                }

                // Gate 3: Canonical 5-point InsightFace aligned MobileFaceNet embedding
                // Babies, young kids & small group faces automatically get 4-pass multi-scale + flip TTA!
                val useEnhancedTta = ageBand.isYouth || cand.width < 68f
                embedding = faceEngine.computeEmbedding(
                    source = bitmap,
                    candidate = cand,
                    enhancedMultiScaleTta = useEnhancedTta
                )
                if (embedding == null || embedding.isEmpty()) continue

                val faceId = "${item.id}_f$idx$frameSuffix"
                val portraitAvatar = faceEngine.extractAvatarPortraitCrop(bitmap, cand)
                cropPath = if (portraitAvatar != null) {
                    try {
                        faceEngine.saveAvatarBitmap(portraitAvatar, "${faceId}_v2")
                    } finally {
                        portraitAvatar.recycle()
                    }
                } else {
                    faceEngine.saveAvatarBitmap(verifyBitmap, "${faceId}_v2")
                }
            } finally {
                verifyBitmap.recycle()
            }

            val quality = FaceClusteringEngine.computeFaceQualityScore(
                faceWidthPx = cand.width,
                faceHeightPx = cand.height,
                imageWidthPx = imgW,
                eulerY = cand.eulerY,
                eulerX = cand.eulerX,
                leftEyeOpen = cand.leftEyeOpenProb,
                rightEyeOpen = cand.rightEyeOpenProb,
                smilingProb = cand.smilingProb
            )

            rawPrepared.add(
                PreparedPhotoFace(
                    faceIndex = idx,
                    faceId = "${item.id}_f$idx$frameSuffix",
                    embedding = embedding,
                    quality = quality,
                    cropPath = cropPath,
                    box = detectedBox,
                    ageBand = ageBand,
                    excludedMemoryIds = excludedMemoryIds,
                    positiveAnchor = positiveAnchor,
                    isSideProfileOnly = isSideProfileOnly,
                    sharpnessScore = sharpnessScore
                )
            )
        }

        if (rawPrepared.isEmpty()) return emptyList()

        // Classify foreground subjects vs tiny/blurred background strangers: background passersby
        // may attach cleanly to an ALREADY KNOWN person with 0 centroid drift, but NEVER spawn
        // random unknown stranger clusters behind your main portrait subjects!
        val salienceByFaceIdx = FaceClusteringEngine.classifyFaceSalience(
            rawPrepared.map { pf ->
                FaceClusteringEngine.FaceSalienceInput(
                    index = pf.faceIndex,
                    box = pf.box,
                    sharpnessScore = pf.sharpnessScore
                )
            }
        )
        val prepared = rawPrepared.map { pf ->
            val userExplicit = pf.positiveAnchor?.isUserAssigned == true
            val isPasserby = !userExplicit &&
                salienceByFaceIdx[pf.faceIndex] == FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY
            if (isPasserby) pf.copy(isBackgroundPasserby = true) else pf
        }

        val photoEpochMs = item.createdTimeEpochMs
        val usedPersonIdsInPhoto = HashSet<String>(prepared.size + alreadyAssignedPersonIds.size).apply {
            addAll(alreadyAssignedPersonIds)
        }
        val assignedPersonByFaceIdx = HashMap<Int, String>(prepared.size)

        fun forbiddenPersonIdsFor(pf: PreparedPhotoFace): Set<String> {
            if (pf.excludedMemoryIds.isEmpty()) return usedPersonIdsInPhoto
            val combined = HashSet<String>(usedPersonIdsInPhoto)
            for ((pid, st) in clusters) {
                if (st.entity.memoryId != null && st.entity.memoryId in pf.excludedMemoryIds) {
                    combined.add(pid)
                }
            }
            return combined
        }

        fun attachToExistingCluster(
            state: MutableClusterState,
            pf: PreparedPhotoFace,
            claimMemory: SavedPersonMemoryEntity? = null
        ): String {
            val activeMem = claimMemory ?: state.entity.memoryId?.let { savedMemoryLookup.memoriesById[it] }
            val attachOnlyNoDrift = pf.isSideProfileOnly || pf.isBackgroundPasserby
            val updateWeight = if (attachOnlyNoDrift) {
                0f
            } else {
                FaceClusteringEngine.computeCentroidUpdateWeight(
                    faceQuality = pf.quality,
                    existingSampleCount = state.entity.sampleCount,
                    faceAgeBand = pf.ageBand
                )
            }
            // Keep the global centroid un-smeared when an adult cluster holds linked baby/child prototypes:
            // multi-age prototypes track every era separately in `prototypesBlob`!
            val primaryBandBefore = state.resolvedAgeBand()
            val shouldUpdateGlobalCentroid = !attachOnlyNoDrift &&
                (state.entity.sampleCount <= 1 || pf.ageBand == primaryBandBefore)
            val updatedCentroid = if (shouldUpdateGlobalCentroid) {
                FaceClusteringEngine.updateRunningCentroid(
                    oldCentroid = state.centroid,
                    oldCount = state.entity.sampleCount,
                    newEmbedding = pf.embedding,
                    sampleWeight = updateWeight
                )
            } else {
                state.centroid
            }
            val updatedPrototypes = if (attachOnlyNoDrift) {
                state.prototypes
            } else {
                FaceClusteringEngine.updatePrototypeBank(
                    existing = state.prototypes,
                    newEmbedding = pf.embedding,
                    ageBand = pf.ageBand,
                    photoEpochMs = photoEpochMs,
                    sampleWeight = updateWeight
                )
            }
            val isSavedCoverMatch = activeMem != null &&
                PersonMemoryEngine.matchesSavedCover(activeMem, item.id, pf.box, singleFaceInPhoto)
            val hasLockedSavedCover = activeMem?.coverItemId != null &&
                state.entity.coverPhotoId == activeMem.coverItemId &&
                !state.entity.coverCropPath.isNullOrBlank()
            val shouldUpgradeCover = isSavedCoverMatch ||
                (!attachOnlyNoDrift && !hasLockedSavedCover && (state.entity.coverCropPath.isNullOrBlank() ||
                    (pf.cropPath != null && pf.quality > state.bestCoverQuality + 0.04f)))

            state.centroid = updatedCentroid
            state.prototypes = updatedPrototypes
            state.recordAgeBand(pf.ageBand)
            if (shouldUpgradeCover && pf.cropPath != null) {
                state.bestCoverQuality = if (isSavedCoverMatch) 1.5f else pf.quality
            }
            val nextMinEpoch = mergeMinEpoch(state.entity.minPhotoEpochMs, photoEpochMs)
            val nextMaxEpoch = mergeMaxEpoch(state.entity.maxPhotoEpochMs, photoEpochMs)
            state.entity = state.entity.copy(
                memoryId = activeMem?.memoryId ?: state.entity.memoryId,
                name = activeMem?.name?.takeIf { it.isNotBlank() } ?: state.entity.name,
                isFavorite = state.entity.isFavorite || (activeMem?.isFavorite == true),
                isHidden = state.entity.isHidden || (activeMem?.isHidden == true),
                centroidBlob = FaceClusteringEngine.encodeEmbedding(updatedCentroid),
                sampleCount = state.entity.sampleCount + 1,
                coverFaceId = if (shouldUpgradeCover) pf.faceId else state.entity.coverFaceId,
                coverPhotoId = if (shouldUpgradeCover) item.id else state.entity.coverPhotoId,
                coverCropPath = if (shouldUpgradeCover && pf.cropPath != null) pf.cropPath else state.entity.coverCropPath,
                updatedAtEpochMs = now,
                ageBand = state.resolvedAgeBand().storageKey,
                minPhotoEpochMs = nextMinEpoch,
                maxPhotoEpochMs = nextMaxEpoch,
                prototypesBlob = FaceClusteringEngine.encodePrototypes(updatedPrototypes)
            )
            return state.entity.personId
        }

        // Phase B1: Assign durable saved-memory anchored faces first (explicit user assignments first!)
        val anchoredFaces = prepared
            .filter { it.positiveAnchor != null }
            .sortedWith(
                compareByDescending<PreparedPhotoFace> { it.positiveAnchor?.isUserAssigned == true }
                    .thenByDescending { it.quality }
            )
        for (pf in anchoredFaces) {
            val anchor = pf.positiveAnchor ?: continue
            val memory = savedMemoryLookup.memoriesById[anchor.memoryId] ?: continue
            val forbidden = forbiddenPersonIdsFor(pf)
            val existingLinked = clusters.values.firstOrNull {
                it.entity.memoryId == anchor.memoryId && it.entity.personId !in forbidden
            }
            if (existingLinked != null) {
                // Heal pre-v5 misgroupings on auto-snapshotted (non-user-assigned) anchors if they
                // strongly contradict every prototype of the established cluster (unless user explicitly merged ages).
                if (!anchor.isUserAssigned && !memory.isUserMerged && existingLinked.entity.sampleCount >= 2) {
                    val bestProtoSim = existingLinked.prototypes
                        .maxOfOrNull { FaceClusteringEngine.cosineSimilarity(pf.embedding, it.embedding) }
                        ?: FaceClusteringEngine.cosineSimilarity(pf.embedding, existingLinked.centroid)
                    val hasMatchingAgeProto = existingLinked.prototypes.any { it.ageBand == pf.ageBand }
                    val ageClash = pf.ageBand == FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER &&
                        existingLinked.resolvedAgeBand() == FaceClusteringEngine.FaceAgeBand.STANDARD &&
                        !hasMatchingAgeProto
                    if (bestProtoSim < 0.44f || ageClash) {
                        continue
                    }
                }
                val pid = attachToExistingCluster(existingLinked, pf, claimMemory = memory)
                assignedPersonByFaceIdx[pf.faceIndex] = pid
                usedPersonIdsInPhoto.add(pid)
                dirtyClusterIds.add(pid)
            } else {
                val unlinkedCandidates = clusters.values
                    .filter {
                        it.entity.entityKind == PersonClusterEntity.KIND_HUMAN &&
                            it.entity.memoryId == null &&
                            it.entity.name.isBlank()
                    }
                    .map { it.toClusterCandidate() }
                val unlinkedMatch = FaceClusteringEngine.findBestMatchingCluster(
                    embedding = pf.embedding,
                    candidates = unlinkedCandidates,
                    forbiddenPersonIds = forbidden,
                    faceAgeBand = pf.ageBand,
                    faceQuality = pf.quality,
                    photoEpochMs = photoEpochMs,
                    context = FaceClusteringEngine.PhotoMatchContext(
                        photoEpochMs = photoEpochMs,
                        albumId = item.parentId,
                        city = photoCity
                    )
                )
                val claimedState = unlinkedMatch?.let { clusters[it.personId] }
                val pid = if (claimedState != null) {
                    attachToExistingCluster(claimedState, pf, claimMemory = memory)
                } else {
                    createNewCluster(
                        clusters = clusters,
                        faceId = pf.faceId,
                        photoId = item.id,
                        cropPath = pf.cropPath,
                        embedding = pf.embedding,
                        quality = pf.quality,
                        now = now,
                        memory = memory,
                        entityKind = PersonClusterEntity.KIND_HUMAN,
                        ageBand = pf.ageBand,
                        photoEpochMs = photoEpochMs
                    )
                }
                assignedPersonByFaceIdx[pf.faceIndex] = pid
                usedPersonIdsInPhoto.add(pid)
                dirtyClusterIds.add(pid)
            }
        }

        fun assignWave(
            waveFaces: List<PreparedPhotoFace>,
            coOccurringAdultIds: Set<String>
        ) {
            if (waveFaces.isEmpty()) return
            val humanCandidates = clusters.values
                .filter { it.entity.entityKind == PersonClusterEntity.KIND_HUMAN }
                .map { it.toClusterCandidate() }
            if (humanCandidates.isEmpty()) return

            val matchContext = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = photoEpochMs,
                albumId = item.parentId,
                city = photoCity,
                coOccurringAdultIds = coOccurringAdultIds
            )
            val assignmentInputs = waveFaces.map { pf ->
                val excludedPids = if (pf.excludedMemoryIds.isEmpty()) {
                    emptySet()
                } else {
                    clusters.values
                        .filter { it.entity.memoryId != null && it.entity.memoryId in pf.excludedMemoryIds }
                        .mapTo(HashSet()) { it.entity.personId }
                }
                FaceClusteringEngine.PhotoFaceForAssignment(
                    faceIndex = pf.faceIndex,
                    embedding = pf.embedding,
                    qualityScore = pf.quality,
                    ageBand = pf.ageBand,
                    photoEpochMs = photoEpochMs,
                    forbiddenPersonIds = excludedPids,
                    context = matchContext,
                    isSideProfileOnly = pf.isSideProfileOnly,
                    isBackgroundPasserby = pf.isBackgroundPasserby
                )
            }
            val optimalMatches = FaceClusteringEngine.assignPhotoFacesToClusters(
                faces = assignmentInputs,
                candidates = humanCandidates,
                alreadyUsedPersonIds = usedPersonIdsInPhoto
            )
            for (pf in waveFaces) {
                val match = optimalMatches[pf.faceIndex] ?: continue
                val matchedState = clusters[match.personId] ?: continue
                if (match.personId in usedPersonIdsInPhoto) continue
                val pid = attachToExistingCluster(matchedState, pf)
                assignedPersonByFaceIdx[pf.faceIndex] = pid
                usedPersonIdsInPhoto.add(pid)
                dirtyClusterIds.add(pid)
            }
        }

        // Phase B2 Wave 1: Match adults (STANDARD) first so we immediately know which parents /
        // caregivers are standing beside any babies or young children in this photo!
        val remainingAdults = prepared.filter { it.faceIndex !in assignedPersonByFaceIdx && !it.ageBand.isYouth }
        assignWave(remainingAdults, coOccurringAdultIds = emptySet())

        // Collect all recognized adult personIds in this photo to guide youth matching in Wave 2
        val coOccurringAdultIdsInPhoto = HashSet<String>()
        for ((_, pid) in assignedPersonByFaceIdx) {
            val st = clusters[pid]
            if (st != null && st.entity.entityKind == PersonClusterEntity.KIND_HUMAN && !st.resolvedAgeBand().isYouth) {
                coOccurringAdultIdsInPhoto.add(pid)
            }
        }

        // Phase B2 Wave 2: Match babies & young children with full burst + city + parent context!
        val remainingYouth = prepared.filter { it.faceIndex !in assignedPersonByFaceIdx && it.ageBand.isYouth }
        assignWave(remainingYouth, coOccurringAdultIds = coOccurringAdultIdsInPhoto)

        // Phase B3: Create clean new clusters for any remaining unmatched primary frontal faces (sharpest first).
        // Unmatched 3/4 side-profile recovery faces AND tiny/blurred background passersby are cleanly
        // skipped so they never spawn noisy stranger clusters behind your main portrait subjects!
        val unmatched = prepared
            .filter { it.faceIndex !in assignedPersonByFaceIdx && !it.isSideProfileOnly && !it.isBackgroundPasserby }
            .sortedByDescending { it.quality }
        for (pf in unmatched) {
            val pid = createNewCluster(
                clusters = clusters,
                faceId = pf.faceId,
                photoId = item.id,
                cropPath = pf.cropPath,
                embedding = pf.embedding,
                quality = pf.quality,
                now = now,
                ageBand = pf.ageBand,
                photoEpochMs = photoEpochMs
            )
            assignedPersonByFaceIdx[pf.faceIndex] = pid
            usedPersonIdsInPhoto.add(pid)
            dirtyClusterIds.add(pid)
        }

        // Update live in-memory recent moments & adult companion co-occurrence maps for subsequent photos in this scan
        val moment = FaceClusteringEngine.RecentPhotoMoment(
            epochMs = photoEpochMs,
            albumId = item.parentId,
            city = photoCity
        )
        val allAdultIdsFinal = HashSet<String>()
        for (pid in usedPersonIdsInPhoto) {
            val st = clusters[pid] ?: continue
            st.recordMoment(moment)
            if (st.entity.entityKind == PersonClusterEntity.KIND_HUMAN && !st.resolvedAgeBand().isYouth) {
                allAdultIdsFinal.add(pid)
            }
        }
        if (allAdultIdsFinal.isNotEmpty() && usedPersonIdsInPhoto.size >= 2) {
            for (pid in usedPersonIdsInPhoto) {
                val st = clusters[pid] ?: continue
                for (adultId in allAdultIdsFinal) {
                    if (adultId != pid) st.recordCompanionAdult(adultId)
                }
            }
        }

        return prepared.mapNotNull { pf ->
            val pid = assignedPersonByFaceIdx[pf.faceIndex] ?: return@mapNotNull null
            DetectedFaceEntity(
                faceId = pf.faceId,
                itemId = item.id,
                personId = pid,
                embeddingBlob = FaceClusteringEngine.encodeEmbedding(pf.embedding),
                bboxLeft = pf.box.left,
                bboxTop = pf.box.top,
                bboxRight = pf.box.right,
                bboxBottom = pf.box.bottom,
                qualityScore = pf.quality,
                cropPath = pf.cropPath,
                isExcludedByUser = false,
                detectedAtEpochMs = now,
                ageBand = pf.ageBand.storageKey,
                photoEpochMs = photoEpochMs
            )
        }
    }

    private data class LocalizedPetCandidate(
        val species: PetRecognitionEngine.PetSpecies,
        val confidence: Float,
        val box: PersonMemoryEngine.FaceBox,
        val probs: FloatArray,
        val fromObjectDetector: Boolean
    )

    private data class PreparedPhotoPet(
        val petIndex: Int,
        val faceId: String,
        val species: PetRecognitionEngine.PetSpecies,
        val embedding: FloatArray,
        val quality: Float,
        val cropPath: String?,
        val box: PersonMemoryEngine.FaceBox,
        val excludedMemoryIds: Set<String>,
        val positiveMemoryId: String?
    )

    /**
     * Multi-pet detection & clustering pipeline supporting unmistakable household **dogs**, **cats**,
     * **rabbits/bunnies**, **small furry pets** (hamsters & guinea pigs), and **pet parrots** —
     * including multiple pets in one photo and pets photographed beside humans!
     *
     * Uses ML Kit Object Detection (`enableMultipleObjects`) + adaptive split proposals classified by
     * EfficientNet-Lite2, NMS deduplication, spatial coat-zone Re-ID (224-dim), multi-prototype
     * persistence, burst/owner context matching, and optimal 1-to-1 per-photo assignment.
     */
    private fun processDomesticPets(
        bitmap: Bitmap,
        item: MediaItem,
        wholeProbs: FloatArray?,
        wholeAnimal: AnimalTaxonomy.Analysis?,
        rawMlLabels: List<Pair<String, Float>>,
        now: Long,
        clusters: LinkedHashMap<String, MutableClusterState>,
        dirtyClusterIds: LinkedHashSet<String>,
        savedMemoryLookup: SavedMemoryLookup = SavedMemoryLookup.EMPTY,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        coOccurringAdultIds: Set<String> = emptySet(),
        photoCity: String? = null,
        frameSuffix: String = "",
        alreadyAssignedPersonIds: Set<String> = emptySet()
    ): List<DetectedFaceEntity> {
        val imgW = bitmap.width
        val imgH = bitmap.height
        if (imgW < 64 || imgH < 64) return emptyList()

        if (!PetRecognitionEngine.shouldRunMultiPetLocalization(
                wholeAnimal = wholeAnimal,
                rawMlLabels = rawMlLabels,
                humanFaceCount = humanFaceBoxes.size
            )
        ) {
            return emptyList()
        }

        // 1. Run ML Kit Object Detection for tight multi-object bounding boxes (dogs, cats, bunnies, birds...)
        val mlObjectBoxes = runCatching {
            val detected = Tasks.await(
                objectDetector.process(InputImage.fromBitmap(bitmap, 0)),
                ML_TIMEOUT_SEC,
                TimeUnit.SECONDS
            )
            detected.mapNotNull { obj ->
                val rect = obj.boundingBox
                val l = (rect.left.toFloat() / imgW).coerceIn(0f, 1f)
                val t = (rect.top.toFloat() / imgH).coerceIn(0f, 1f)
                val r = (rect.right.toFloat() / imgW).coerceIn(0f, 1f)
                val b = (rect.bottom.toFloat() / imgH).coerceIn(0f, 1f)
                if (r > l + 0.05f && b > t + 0.05f) PersonMemoryEngine.FaceBox(l, t, r, b) else null
            }
        }.getOrDefault(emptyList())

        val candidateRegions = PetRecognitionEngine.computePetCandidateRegions(
            imageWidth = imgW,
            imageHeight = imgH,
            mlKitObjectBoxes = mlObjectBoxes,
            humanFaceBoxes = humanFaceBoxes,
            wholeAnimal = wholeAnimal
        )

        val rawDetections = ArrayList<LocalizedPetCandidate>(candidateRegions.size + 1)

        // 2. Classify each localized region with EfficientNet-Lite2 + strict domestic pet gating
        for (region in candidateRegions) {
            val leftPx = (region.box.left * imgW).toInt().coerceIn(0, imgW - 1)
            val topPx = (region.box.top * imgH).toInt().coerceIn(0, imgH - 1)
            val cropW = ((region.box.right - region.box.left) * imgW).toInt().coerceIn(1, imgW - leftPx)
            val cropH = ((region.box.bottom - region.box.top) * imgH).toInt().coerceIn(1, imgH - topPx)
            if (cropW < 48 || cropH < 48) continue

            val subBmp = runCatching { Bitmap.createBitmap(bitmap, leftPx, topPx, cropW, cropH) }.getOrNull() ?: continue
            try {
                val subProbs = objectEngine.classifyProbabilities(subBmp) ?: continue
                val subAnalysis = AnimalTaxonomy.analyze(subProbs)
                val det = PetRecognitionEngine.detectDomesticPet(
                    probs = subProbs,
                    analysis = subAnalysis,
                    mlKitLabels = rawMlLabels,
                    isLocalizedCrop = true
                ) ?: continue
                rawDetections.add(
                    LocalizedPetCandidate(
                        species = det.species,
                        confidence = det.confidence,
                        box = region.box,
                        probs = subProbs,
                        fromObjectDetector = region.fromObjectDetector
                    )
                )
            } finally {
                subBmp.recycle()
            }
        }

        // 3. Fallback to whole-photo square if an extreme close-up pet filled the frame and no sub-box fired
        if (rawDetections.isEmpty() && wholeProbs != null && wholeAnimal != null) {
            val wholeDet = PetRecognitionEngine.detectDomesticPet(
                probs = wholeProbs,
                analysis = wholeAnimal,
                mlKitLabels = rawMlLabels,
                isLocalizedCrop = false
            )
            if (wholeDet != null) {
                val shortSide = minOf(imgW, imgH)
                val ox = (imgW - shortSide) / 2
                val oy = (imgH - shortSide) / 2
                rawDetections.add(
                    LocalizedPetCandidate(
                        species = wholeDet.species,
                        confidence = wholeDet.confidence,
                        box = PersonMemoryEngine.FaceBox(
                            left = (ox.toFloat() / imgW).coerceIn(0f, 1f),
                            top = (oy.toFloat() / imgH).coerceIn(0f, 1f),
                            right = ((ox + shortSide).toFloat() / imgW).coerceIn(0f, 1f),
                            bottom = ((oy + shortSide).toFloat() / imgH).coerceIn(0f, 1f)
                        ),
                        probs = wholeProbs,
                        fromObjectDetector = false
                    )
                )
            }
        }

        if (rawDetections.isEmpty()) return emptyList()

        // 4. NMS deduplication keeping up to MAX_PETS_PER_PHOTO distinct pets (preferring tight ObjectDetector boxes)
        val deduped = PetRecognitionEngine.deduplicatePetDetections(
            items = rawDetections,
            boxOf = { it.box },
            speciesOf = { it.species },
            scoreOf = { cand ->
                cand.confidence +
                    (if (cand.fromObjectDetector) 0.08f else 0f) -
                    (cand.box.area * 0.06f)
            }
        )
        if (deduped.isEmpty()) return emptyList()

        val avatarSize = FaceEmbeddingEngine.AVATAR_SIZE_PX
        val itemAnchors = savedMemoryLookup.anchorsByItemId[item.id].orEmpty()
        val singlePetInPhoto = deduped.size <= 1
        val prepared = ArrayList<PreparedPhotoPet>(deduped.size)

        // 5. Extract crisp centered square avatar + 224-dim breed/global-coat/spatial-marking embedding per pet
        for ((idx, det) in deduped.withIndex()) {
            val boxW = ((det.box.right - det.box.left) * imgW).coerceAtLeast(32f)
            val boxH = ((det.box.bottom - det.box.top) * imgH).coerceAtLeast(32f)
            val cx = ((det.box.left + det.box.right) * 0.5f) * imgW
            val cy = ((det.box.top + det.box.bottom) * 0.5f) * imgH
            val desiredSide = maxOf(boxW, boxH).coerceIn(48f, minOf(imgW, imgH).toFloat())
            val cropSide = desiredSide.toInt().coerceIn(48, minOf(imgW, imgH))
            val cropLeft = (cx - cropSide * 0.5f).toInt().coerceIn(0, (imgW - cropSide).coerceAtLeast(0))
            val cropTop = (cy - cropSide * 0.5f).toInt().coerceIn(0, (imgH - cropSide).coerceAtLeast(0))

            val petAvatar = runCatching {
                val crop = Bitmap.createBitmap(bitmap, cropLeft, cropTop, cropSide, cropSide)
                try {
                    if (crop.width == avatarSize && crop.height == avatarSize) crop
                    else Bitmap.createScaledBitmap(crop, avatarSize, avatarSize, true).also {
                        if (it !== crop) crop.recycle()
                    }
                } catch (t: Throwable) {
                    crop.recycle()
                    throw t
                }
            }.getOrNull() ?: continue

            val faceId = "${item.id}_pet$idx$frameSuffix"
            val coatDesc: FloatArray
            val spatialDesc: FloatArray
            val cropPath: String?
            try {
                val pixels = IntArray(avatarSize * avatarSize)
                petAvatar.getPixels(pixels, 0, avatarSize, 0, 0, avatarSize, avatarSize)
                coatDesc = PetRecognitionEngine.computeCoatColorDescriptor(pixels, avatarSize, avatarSize)
                spatialDesc = PetRecognitionEngine.computeSpatialCoatDescriptor(pixels, avatarSize, avatarSize)
                cropPath = faceEngine.saveAvatarBitmap(petAvatar, "${faceId}_v3")
            } finally {
                petAvatar.recycle()
            }

            val embedding = PetRecognitionEngine.buildPetEmbedding(
                species = det.species,
                probs = det.probs,
                coatDescriptor = coatDesc,
                spatialDescriptor = spatialDesc
            )
            if (embedding.isEmpty()) continue

            val excludedMemoryIds = PersonMemoryEngine.findExcludedMemoryIds(
                detected = det.box,
                anchorsForItem = itemAnchors,
                singleFaceInPhoto = singlePetInPhoto
            )
            val speciesMemoryIds = savedMemoryLookup.memoriesById.values
                .filter { it.entityKind == det.species.entityKind }
                .mapTo(HashSet()) { it.memoryId }
            val matchedMemoryId = PersonMemoryEngine.findBestPositiveMemoryId(
                detected = det.box,
                anchorsForItem = itemAnchors,
                validMemoryIds = speciesMemoryIds,
                excludedMemoryIds = excludedMemoryIds,
                singleFaceInPhoto = singlePetInPhoto
            )

            val tightnessBonus = if (det.fromObjectDetector) 0.06f else 0f
            val quality = (det.confidence + tightnessBonus).coerceIn(0.32f, 1f)
            prepared.add(
                PreparedPhotoPet(
                    petIndex = idx,
                    faceId = faceId,
                    species = det.species,
                    embedding = embedding,
                    quality = quality,
                    cropPath = cropPath,
                    box = det.box,
                    excludedMemoryIds = excludedMemoryIds,
                    positiveMemoryId = matchedMemoryId
                )
            )
        }

        if (prepared.isEmpty()) return emptyList()

        val photoEpochMs = item.createdTimeEpochMs
        val petContext = FaceClusteringEngine.PhotoMatchContext(
            photoEpochMs = photoEpochMs,
            albumId = item.parentId,
            city = photoCity,
            coOccurringAdultIds = coOccurringAdultIds
        )
        val usedPetClusterIds = HashSet<String>(prepared.size + alreadyAssignedPersonIds.size).apply {
            addAll(alreadyAssignedPersonIds)
        }
        val assignedByPetIdx = HashMap<Int, String>(prepared.size)

        fun forbiddenIdsFor(pp: PreparedPhotoPet): Set<String> {
            if (pp.excludedMemoryIds.isEmpty()) return usedPetClusterIds
            val combined = HashSet<String>(usedPetClusterIds)
            for ((pid, st) in clusters) {
                if (st.entity.memoryId != null && st.entity.memoryId in pp.excludedMemoryIds) {
                    combined.add(pid)
                }
            }
            return combined
        }

        fun attachToPetCluster(
            state: MutableClusterState,
            pp: PreparedPhotoPet,
            claimMemory: SavedPersonMemoryEntity? = null
        ): String {
            val activeMem = claimMemory ?: state.entity.memoryId?.let { savedMemoryLookup.memoriesById[it] }
            val updatedCentroid = FaceClusteringEngine.updateRunningCentroid(
                oldCentroid = state.centroid,
                oldCount = state.entity.sampleCount,
                newEmbedding = pp.embedding
            )
            val updatedPrototypes = FaceClusteringEngine.updatePrototypeBank(
                existing = state.prototypes,
                newEmbedding = pp.embedding,
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                photoEpochMs = photoEpochMs,
                sampleWeight = pp.quality.coerceIn(0.45f, 1.0f)
            )
            val isSavedCoverMatch = activeMem != null &&
                PersonMemoryEngine.matchesSavedCover(activeMem, item.id, pp.box, singleFaceInPhoto = singlePetInPhoto)
            val hasLockedSavedCover = activeMem?.coverItemId != null &&
                state.entity.coverPhotoId == activeMem.coverItemId &&
                !state.entity.coverCropPath.isNullOrBlank()
            val shouldUpgradeCover = isSavedCoverMatch ||
                (!hasLockedSavedCover && (state.entity.coverCropPath.isNullOrBlank() ||
                    (pp.cropPath != null && pp.quality > state.bestCoverQuality + 0.04f)))

            state.centroid = updatedCentroid
            state.prototypes = updatedPrototypes
            if (shouldUpgradeCover && pp.cropPath != null) {
                state.bestCoverQuality = if (isSavedCoverMatch) 1.5f else pp.quality
            }
            val nextMinEpoch = mergeMinEpoch(state.entity.minPhotoEpochMs, photoEpochMs)
            val nextMaxEpoch = mergeMaxEpoch(state.entity.maxPhotoEpochMs, photoEpochMs)
            state.entity = state.entity.copy(
                memoryId = activeMem?.memoryId ?: state.entity.memoryId,
                name = activeMem?.name?.takeIf { it.isNotBlank() } ?: state.entity.name,
                isFavorite = state.entity.isFavorite || (activeMem?.isFavorite == true),
                isHidden = state.entity.isHidden || (activeMem?.isHidden == true),
                centroidBlob = FaceClusteringEngine.encodeEmbedding(updatedCentroid),
                sampleCount = state.entity.sampleCount + 1,
                coverFaceId = if (shouldUpgradeCover) pp.faceId else state.entity.coverFaceId,
                coverPhotoId = if (shouldUpgradeCover) item.id else state.entity.coverPhotoId,
                coverCropPath = if (shouldUpgradeCover && pp.cropPath != null) pp.cropPath else state.entity.coverCropPath,
                updatedAtEpochMs = now,
                minPhotoEpochMs = nextMinEpoch,
                maxPhotoEpochMs = nextMaxEpoch,
                prototypesBlob = FaceClusteringEngine.encodePrototypes(updatedPrototypes)
            )
            return state.entity.personId
        }

        // Phase P1: Restore durable saved-memory anchored pets first
        for (pp in prepared.filter { it.positiveMemoryId != null }.sortedByDescending { it.quality }) {
            val memId = pp.positiveMemoryId ?: continue
            val memory = savedMemoryLookup.memoriesById[memId]
            val forbidden = forbiddenIdsFor(pp)
            val existingLinked = clusters.values.firstOrNull {
                it.entity.entityKind == pp.species.entityKind &&
                    it.entity.memoryId == memId &&
                    it.entity.personId !in forbidden
            }
            val pid = if (existingLinked != null) {
                attachToPetCluster(existingLinked, pp, claimMemory = memory)
            } else {
                val unlinkedCandidates = clusters.values
                    .filter {
                        it.entity.entityKind == pp.species.entityKind &&
                            it.entity.memoryId == null &&
                            it.entity.name.isBlank()
                    }
                    .map { it.toClusterCandidate() }
                val claimed = PetRecognitionEngine.findBestMatchingPetCluster(
                    species = pp.species,
                    embedding = pp.embedding,
                    candidates = unlinkedCandidates,
                    forbiddenPersonIds = forbidden,
                    context = petContext
                )?.let { clusters[it.personId] }
                if (claimed != null) {
                    attachToPetCluster(claimed, pp, claimMemory = memory)
                } else {
                    createNewCluster(
                        clusters = clusters,
                        faceId = pp.faceId,
                        photoId = item.id,
                        cropPath = pp.cropPath,
                        embedding = pp.embedding,
                        quality = pp.quality,
                        now = now,
                        memory = memory,
                        entityKind = pp.species.entityKind,
                        photoEpochMs = photoEpochMs
                    )
                }
            }
            assignedByPetIdx[pp.petIndex] = pid
            usedPetClusterIds.add(pid)
            dirtyClusterIds.add(pid)
        }

        // Phase P2: Optimal 1-to-1 per-photo matching for remaining pets so 2+ pets never collide
        val remainingPets = prepared.filter { it.petIndex !in assignedByPetIdx }
        if (remainingPets.isNotEmpty()) {
            val petClusterCandidates = clusters.values
                .filter { it.entity.isPet }
                .map { it.toClusterCandidate() }
            val assignmentInputs = remainingPets.map { pp ->
                PetRecognitionEngine.PhotoPetForAssignment(
                    petIndex = pp.petIndex,
                    species = pp.species,
                    embedding = pp.embedding,
                    qualityScore = pp.quality,
                    context = petContext
                )
            }
            val optimalMatches = PetRecognitionEngine.assignPhotoPetsToClusters(
                pets = assignmentInputs,
                candidates = petClusterCandidates,
                alreadyUsedPersonIds = usedPetClusterIds
            )
            for (pp in remainingPets) {
                val match = optimalMatches[pp.petIndex] ?: continue
                if (match.personId in forbiddenIdsFor(pp)) continue
                val matchedState = clusters[match.personId] ?: continue
                val pid = attachToPetCluster(matchedState, pp)
                assignedByPetIdx[pp.petIndex] = pid
                usedPetClusterIds.add(pid)
                dirtyClusterIds.add(pid)
            }
        }

        // Phase P3: Create new pet clusters for any remaining unmatched pets
        for (pp in prepared.filter { it.petIndex !in assignedByPetIdx }.sortedByDescending { it.quality }) {
            val pid = createNewCluster(
                clusters = clusters,
                faceId = pp.faceId,
                photoId = item.id,
                cropPath = pp.cropPath,
                embedding = pp.embedding,
                quality = pp.quality,
                now = now,
                entityKind = pp.species.entityKind,
                photoEpochMs = photoEpochMs
            )
            assignedByPetIdx[pp.petIndex] = pid
            usedPetClusterIds.add(pid)
            dirtyClusterIds.add(pid)
        }

        // Record live moments & owner co-occurrence on matched pets for subsequent burst/home photos
        val moment = FaceClusteringEngine.RecentPhotoMoment(
            epochMs = photoEpochMs,
            albumId = item.parentId,
            city = photoCity
        )
        for ((_, pid) in assignedByPetIdx) {
            val st = clusters[pid] ?: continue
            st.recordMoment(moment)
            for (ownerId in coOccurringAdultIds) {
                st.recordCompanionAdult(ownerId)
            }
        }

        return prepared.mapNotNull { pp ->
            val pid = assignedByPetIdx[pp.petIndex] ?: return@mapNotNull null
            DetectedFaceEntity(
                faceId = pp.faceId,
                itemId = item.id,
                personId = pid,
                embeddingBlob = FaceClusteringEngine.encodeEmbedding(pp.embedding),
                bboxLeft = pp.box.left,
                bboxTop = pp.box.top,
                bboxRight = pp.box.right,
                bboxBottom = pp.box.bottom,
                qualityScore = pp.quality,
                cropPath = pp.cropPath,
                isExcludedByUser = false,
                detectedAtEpochMs = now,
                ageBand = PersonClusterEntity.AGE_STANDARD,
                photoEpochMs = photoEpochMs
            )
        }
    }

    /**
     * Targeted backfill over already-indexed photos tagged with any pet/animal label (`Dog`, `Cat`,
     * `Rabbit`, `Rodent`, `Parrot`, `Pet`, `Animal`) so existing multi-pet, bunny, hamster/guinea pig,
     * and pet parrot photos upgrade cleanly without re-scanning landscapes or human portraits!
     */
    private suspend fun backfillPetsFromIndexedPhotosIfNeeded(allEligible: List<MediaItem>) {
        if (metaPrefs.getInt(KEY_PET_GROUPING_VERSION, 0) >= CURRENT_PET_GROUPING_VERSION) return
        val smartEntries = smartDao.getAllSmartIndex()
        if (smartEntries.isEmpty()) {
            metaPrefs.edit().putInt(KEY_PET_GROUPING_VERSION, CURRENT_PET_GROUPING_VERSION).apply()
            return
        }
        val itemsById = allEligible.associateBy { it.id }
        val activeFaces = smartDao.getAllActiveFacesSync()
        val facesByItemId = activeFaces.groupBy { it.itemId }

        val petQueryTokens = listOf("dog", "cat", "rabbit", "bunny", "rodent", "hamster", "guinea", "parrot", "pet", "animal")
        val candidatePetItems = smartEntries.mapNotNull { entry ->
            val matchesPetToken = petQueryTokens.any { tok ->
                SmartObjectVocabulary.tokensMatch(entry.labelsCsv, tok) ||
                    SmartObjectVocabulary.tokensMatch(entry.labelSearchTokens, tok)
            }
            if (!matchesPetToken) return@mapNotNull null
            // Skip if already upgraded with v3 224-dim pet embeddings
            val existingPetFaces = facesByItemId[entry.itemId].orEmpty().filter { isPetFaceId(it.faceId) }
            val alreadyUpgraded = existingPetFaces.isNotEmpty() && existingPetFaces.all {
                it.embeddingBlob.size == PetRecognitionEngine.PET_EMBEDDING_DIM * 4
            }
            if (alreadyUpgraded) return@mapNotNull null
            itemsById[entry.itemId]
        }
        if (candidatePetItems.isEmpty()) {
            metaPrefs.edit().putInt(KEY_PET_GROUPING_VERSION, CURRENT_PET_GROUPING_VERSION).apply()
            return
        }

        val savedMemoryLookup = loadSavedMemoryLookup()
        val inMemoryClusters = loadInMemoryClustersWithContext()
        val cityByItemId = loadCityByItemIdMap()
        val newPetFaces = ArrayList<DetectedFaceEntity>()
        val obsoleteLegacyPetFaceIds = ArrayList<String>()
        val affectedLegacyClusterIds = HashSet<String>()
        val dirtyClusterIds = LinkedHashSet<String>()
        var anyDeferred = false
        val now = System.currentTimeMillis()

        for (item in candidatePetItems) {
            if (pauseRequested) {
                anyDeferred = true
                break
            }
            val bitmap = decodeScanBitmap(item)
            if (bitmap == null) {
                if (!item.isLocal) anyDeferred = true
                continue
            }
            try {
                val wholeProbs = objectEngine.classifyProbabilities(bitmap)
                val wholeAnimal = wholeProbs?.let { AnimalTaxonomy.analyze(it) }
                val rawMlLabels = runCatching {
                    Tasks.await(imageLabeler.process(InputImage.fromBitmap(bitmap, 0)), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                        .map { it.text to it.confidence }
                }.getOrDefault(emptyList())

                val existingForPhoto = facesByItemId[item.id].orEmpty()
                val existingHumanFaces = existingForPhoto.filterNot { isPetFaceId(it.faceId) }
                val humanBoxes = existingHumanFaces.map {
                    PersonMemoryEngine.FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                }
                val ownerIds = existingHumanFaces.mapNotNullTo(HashSet()) { f ->
                    val pid = f.personId ?: return@mapNotNullTo null
                    val st = inMemoryClusters[pid]
                    if (st != null && !st.entity.isPet && !st.resolvedAgeBand().isYouth) pid else null
                }

                val petFaces = processDomesticPets(
                    bitmap = bitmap,
                    item = item,
                    wholeProbs = wholeProbs,
                    wholeAnimal = wholeAnimal,
                    rawMlLabels = rawMlLabels,
                    now = now,
                    clusters = inMemoryClusters,
                    dirtyClusterIds = dirtyClusterIds,
                    savedMemoryLookup = savedMemoryLookup,
                    humanFaceBoxes = humanBoxes,
                    coOccurringAdultIds = ownerIds,
                    photoCity = cityByItemId[item.id]
                )
                if (petFaces.isNotEmpty()) {
                    // Replace obsolete 160-dim legacy `_pet0` rows on this item cleanly
                    for (oldPet in existingForPhoto.filter { isPetFaceId(it.faceId) && it.embeddingBlob.size != PetRecognitionEngine.PET_EMBEDDING_DIM * 4 }) {
                        obsoleteLegacyPetFaceIds.add(oldPet.faceId)
                        oldPet.personId?.let { affectedLegacyClusterIds.add(it) }
                    }
                    newPetFaces.addAll(petFaces)
                }
            } finally {
                bitmap.recycle()
            }
        }

        if (newPetFaces.isNotEmpty() || dirtyClusterIds.isNotEmpty() || obsoleteLegacyPetFaceIds.isNotEmpty()) {
            val clustersToWrite = dirtyClusterIds.mapNotNull { inMemoryClusters[it]?.entity }
            database.withTransaction {
                if (obsoleteLegacyPetFaceIds.isNotEmpty()) {
                    obsoleteLegacyPetFaceIds.chunked(400).forEach { chunk ->
                        smartDao.deleteFacesByIds(chunk)
                    }
                }
                if (clustersToWrite.isNotEmpty()) smartDao.upsertPersons(clustersToWrite)
                if (newPetFaces.isNotEmpty()) smartDao.upsertFaces(newPetFaces)
                for (pid in affectedLegacyClusterIds) {
                    recalculateClusterAfterRemoval(pid)
                }
            }
            runCatching { reconcileSavedPersonMemoriesLocked() }
            runCatching { consolidateSplitClusters() }
        }
        if (!anyDeferred) {
            metaPrefs.edit().putInt(KEY_PET_GROUPING_VERSION, CURRENT_PET_GROUPING_VERSION).apply()
        }
    }

    /**
     * One-time lightweight verification pass over already-cached `160x160` portrait crops of
     * unnamed, unpinned human clusters to remove 3D prints, figurines, statues, and inanimate
     * pareidolia false positives without re-scanning the entire library or touching named people.
     */
    private suspend fun pruneExistingInanimateFalseFacesIfNeeded() {
        if (metaPrefs.getInt(KEY_INANIMATE_PRUNE_VERSION, 0) >= CURRENT_INANIMATE_PRUNE_VERSION) return
        val persons = smartDao.getAllPersons()
        val candidatePersonIds = persons
            .filter {
                !it.isPet &&
                    it.name.isBlank() &&
                    !it.isFavorite &&
                    !it.isHidden &&
                    it.memoryId.isNullOrBlank()
            }
            .mapTo(HashSet()) { it.personId }
        if (candidatePersonIds.isEmpty()) {
            metaPrefs.edit().putInt(KEY_INANIMATE_PRUNE_VERSION, CURRENT_INANIMATE_PRUNE_VERSION).apply()
            return
        }

        val activeFaces = smartDao.getAllActiveFacesSync()
            .filter { it.personId in candidatePersonIds && !it.cropPath.isNullOrBlank() }
        if (activeFaces.isEmpty()) {
            metaPrefs.edit().putInt(KEY_INANIMATE_PRUNE_VERSION, CURRENT_INANIMATE_PRUNE_VERSION).apply()
            return
        }

        val badFaceIds = ArrayList<String>()
        val affectedPersonIds = HashSet<String>()
        var interrupted = false

        for (face in activeFaces) {
            if (pauseRequested) {
                interrupted = true
                break
            }
            val path = face.cropPath ?: continue
            val cropFile = File(path)
            if (!cropFile.isFile) continue
            val bmp = runCatching { BitmapFactory.decodeFile(cropFile.absolutePath) }.getOrNull() ?: continue
            try {
                val cropMlLabels = runCatching {
                    Tasks.await(
                        cropVerifierLabeler.process(InputImage.fromBitmap(bmp, 0)),
                        ML_TIMEOUT_SEC,
                        TimeUnit.SECONDS
                    ).map { it.text to it.confidence }
                }.getOrDefault(emptyList())
                val cropProbs = objectEngine.classifyProbabilities(bmp)
                val cropImageNetLabels = cropProbs?.let {
                    objectEngine.topLabels(it, topK = 5, minConfidence = 0.16f)
                }.orEmpty()
                val cropAnimal = cropProbs?.let { AnimalTaxonomy.analyze(it) }
                val mlKitHumanConf = cropMlLabels
                    .asSequence()
                    .filter { (label, _) -> label.trim().lowercase(Locale.US) in MLKIT_STRONG_HUMAN_PORTRAIT_LABELS }
                    .maxOfOrNull { it.second } ?: 0f

                val isFake = (cropAnimal != null && AnimalTaxonomy.isNonHumanFace(
                    crop = cropAnimal,
                    wholePhoto = null,
                    mlKitHumanConfidence = mlKitHumanConf,
                    hasMlKitCropLabels = cropMlLabels.isNotEmpty()
                )) || SmartObjectVocabulary.isNonHumanFaceCrop(
                    cropMlKitLabels = cropMlLabels,
                    cropImageNetLabels = cropImageNetLabels
                )
                if (isFake) {
                    badFaceIds.add(face.faceId)
                    face.personId?.let { affectedPersonIds.add(it) }
                    faceEngine.deleteCropFile(path)
                }
            } finally {
                bmp.recycle()
            }
        }

        if (badFaceIds.isNotEmpty()) {
            database.withTransaction {
                for (fid in badFaceIds) {
                    smartDao.excludeFaceFromPerson(fid)
                }
                for (pid in affectedPersonIds) {
                    recalculateClusterAfterRemoval(pid)
                }
            }
        }
        if (!interrupted) {
            metaPrefs.edit().putInt(KEY_INANIMATE_PRUNE_VERSION, CURRENT_INANIMATE_PRUNE_VERSION).apply()
        }
    }

    /**
     * Loads all active (non-excluded) detected faces across [photoIds] so the "Not this person"
     * sheet can highlight the exact detected face bounding box and list other faces in group photos.
     */
    suspend fun getActiveFacesForPhotos(photoIds: Collection<String>): List<DetectedFaceEntity> =
        withContext(Dispatchers.IO) {
            val distinct = photoIds.distinct()
            if (distinct.isEmpty()) return@withContext emptyList()
            distinct.chunked(400)
                .flatMap { chunk -> smartDao.getFacesForPhotos(chunk) }
                .filterNot { it.isExcludedByUser }
        }

    private suspend fun consolidateSplitClusters() {
        val allPersons = smartDao.getAllPersons().filterNot { it.isHidden }
        if (allPersons.size < 2) return
        val candidates = allPersons.map { person ->
            val faces = smartDao.getFacesForPerson(person.personId)
            val topExemplars = if (!person.isPet) {
                faces.sortedByDescending { it.qualityScore }
                    .take(5)
                    .map { FaceClusteringEngine.decodeEmbedding(it.embeddingBlob) }
                    .filter { it.isNotEmpty() }
            } else {
                emptyList()
            }
            val resolvedAge = if (faces.isNotEmpty() && !person.isPet) {
                resolveMajorityAgeBand(faces)
            } else {
                FaceClusteringEngine.FaceAgeBand.fromStorageKey(person.ageBand)
            }
            val (minEpoch, maxEpoch) = resolvePhotoEpochSpan(faces, person.minPhotoEpochMs, person.maxPhotoEpochMs)
            val prototypes = if (person.prototypesBlob.isNotEmpty()) {
                FaceClusteringEngine.decodePrototypes(person.prototypesBlob)
            } else {
                emptyList()
            }
            FaceClusteringEngine.ClusterCandidate(
                personId = person.personId,
                centroid = FaceClusteringEngine.decodeEmbedding(person.centroidBlob),
                sampleCount = faces.size.coerceAtLeast(person.sampleCount),
                isNamed = person.name.isNotBlank(),
                photoIds = faces.mapTo(HashSet(faces.size)) { it.itemId },
                memoryId = person.memoryId,
                entityKind = person.entityKind,
                ageBand = resolvedAge,
                minPhotoEpochMs = minEpoch,
                maxPhotoEpochMs = maxEpoch,
                exemplarEmbeddings = topExemplars,
                prototypes = prototypes
            )
        }
        val merges = FaceClusteringEngine.findAutoConsolidationPairs(
            clusters = candidates,
            rejectedPairs = getAllEffectiveRejectedPairKeys()
        )
        if (merges.isEmpty()) return
        for (merge in merges) {
            mergePersons(
                targetPersonId = merge.targetPersonId,
                sourcePersonIds = listOf(merge.sourcePersonId),
                isUserInitiated = false
            )
        }
    }

    private fun createNewCluster(
        clusters: LinkedHashMap<String, MutableClusterState>,
        faceId: String,
        photoId: String,
        cropPath: String?,
        embedding: FloatArray,
        quality: Float,
        now: Long,
        memory: SavedPersonMemoryEntity? = null,
        entityKind: String = PersonClusterEntity.KIND_HUMAN,
        ageBand: FaceClusteringEngine.FaceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
        photoEpochMs: Long = 0L
    ): String {
        val newId = "person_${UUID.randomUUID().toString().take(12)}"
        val validEpoch = photoEpochMs.coerceAtLeast(0L)
        val initialPrototypes = if (embedding.isNotEmpty()) {
            listOf(
                FaceClusteringEngine.FacePrototype(
                    embedding = FaceClusteringEngine.l2Normalize(embedding),
                    ageBand = ageBand,
                    minEpochMs = validEpoch,
                    maxEpochMs = validEpoch,
                    sampleCount = 1
                )
            )
        } else {
            emptyList()
        }
        val entity = PersonClusterEntity(
            personId = newId,
            name = memory?.name.orEmpty(),
            isHidden = memory?.isHidden == true,
            isFavorite = memory?.isFavorite == true,
            coverFaceId = faceId,
            coverPhotoId = photoId,
            coverCropPath = cropPath,
            centroidBlob = FaceClusteringEngine.encodeEmbedding(embedding),
            sampleCount = 1,
            updatedAtEpochMs = now,
            memoryId = memory?.memoryId,
            entityKind = memory?.entityKind ?: entityKind,
            ageBand = ageBand.storageKey,
            minPhotoEpochMs = validEpoch,
            maxPhotoEpochMs = validEpoch,
            prototypesBlob = FaceClusteringEngine.encodePrototypes(initialPrototypes)
        )
        clusters[newId] = MutableClusterState.fromEntity(entity, bestCoverQuality = quality)
        return newId
    }

    // ── People Management Actions (Name, Combine/Merge, Hide, Favorite, Cover, Split) ──

    suspend fun findExistingPersonByName(name: String, excludePersonId: String? = null): PersonClusterEntity? =
        withContext(Dispatchers.IO) {
            val clean = name.trim()
            if (clean.isEmpty()) return@withContext null
            smartDao.getAllPersons().firstOrNull {
                it.personId != excludePersonId && it.name.equals(clean, ignoreCase = true)
            }
        }

    suspend fun renamePerson(personId: String, newName: String) = withContext(Dispatchers.IO) {
        val clean = newName.trim()
        val now = System.currentTimeMillis()
        database.withTransaction {
            val person = smartDao.getPersonById(personId) ?: return@withTransaction
            smartDao.renamePerson(
                personId = personId,
                name = clean,
                updatedAt = now
            )
            if (clean.isNotEmpty()) {
                ensureMemoryForPersonLocked(
                    personId = personId,
                    overrideName = clean,
                    now = now
                )
            } else {
                val memId = person.memoryId
                if (!memId.isNullOrBlank()) {
                    smartDao.getSavedPersonMemoryById(memId)?.let { existing ->
                        smartDao.upsertSavedPersonMemory(existing.copy(name = "", updatedAtEpochMs = now))
                    }
                    pruneMemoryIfNoUserStateLocked(memId, personId, now)
                }
            }
        }
    }

    suspend fun setPersonHidden(personId: String, hidden: Boolean) = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        database.withTransaction {
            val person = smartDao.getPersonById(personId) ?: return@withTransaction
            smartDao.setPersonHidden(
                personId = personId,
                hidden = hidden,
                updatedAt = now
            )
            if (hidden) {
                ensureMemoryForPersonLocked(
                    personId = personId,
                    overrideHidden = true,
                    now = now
                )
            } else {
                val memId = person.memoryId
                if (!memId.isNullOrBlank()) {
                    smartDao.getSavedPersonMemoryById(memId)?.let { existing ->
                        smartDao.upsertSavedPersonMemory(existing.copy(isHidden = false, updatedAtEpochMs = now))
                    }
                    pruneMemoryIfNoUserStateLocked(memId, personId, now)
                }
            }
        }
    }

    suspend fun togglePersonFavorite(personId: String) = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        database.withTransaction {
            val current = smartDao.getPersonById(personId) ?: return@withTransaction
            val nextFav = !current.isFavorite
            smartDao.setPersonFavorite(
                personId = personId,
                favorite = nextFav,
                updatedAt = now
            )
            if (nextFav) {
                ensureMemoryForPersonLocked(
                    personId = personId,
                    overrideFavorite = true,
                    now = now
                )
            } else {
                val memId = current.memoryId
                if (!memId.isNullOrBlank()) {
                    smartDao.getSavedPersonMemoryById(memId)?.let { existing ->
                        smartDao.upsertSavedPersonMemory(existing.copy(isFavorite = false, updatedAtEpochMs = now))
                    }
                    pruneMemoryIfNoUserStateLocked(memId, personId, now)
                }
            }
        }
    }

    suspend fun setPersonCoverFace(personId: String, faceId: String) = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        database.withTransaction {
            val person = smartDao.getPersonById(personId) ?: return@withTransaction
            val face = smartDao.getFaceById(faceId) ?: return@withTransaction
            if (face.personId != personId) return@withTransaction
            smartDao.upsertPerson(
                person.copy(
                    coverFaceId = face.faceId,
                    coverPhotoId = face.itemId,
                    coverCropPath = face.cropPath ?: person.coverCropPath,
                    updatedAtEpochMs = now
                )
            )
            ensureMemoryForPersonLocked(
                personId = personId,
                overrideCoverFace = face,
                now = now
            )
        }
    }

    /**
     * Combines multiple person clusters into [targetPersonId] inside one Room transaction:
     * preserves the preferred name, merges all faces, recomputes the L2-normalized centroid
     * across every face embedding, picks the sharpest cover portrait, removes absorbed clusters,
     * and durably saves the combined face anchors from every sub-group into `saved_person_memory`
     * so future detection/embedding rebuilds automatically re-combine them!
     */
    suspend fun mergePersons(
        targetPersonId: String,
        sourcePersonIds: List<String>,
        overrideName: String? = null,
        isUserInitiated: Boolean = true
    ): String = withContext(Dispatchers.IO) {
        val sourcesToMerge = sourcePersonIds.distinct().filter { it != targetPersonId }
        if (sourcesToMerge.isEmpty()) return@withContext targetPersonId

        val now = System.currentTimeMillis()
        database.withTransaction {
            val target = smartDao.getPersonById(targetPersonId) ?: return@withTransaction
            val sourceEntities = sourcesToMerge.mapNotNull { smartDao.getPersonById(it) }
            if (sourceEntities.isEmpty()) return@withTransaction

            // Capture faces per source cluster BEFORE reassigning so each combined sub-group
            // keeps a distinct originGroupId for balanced long-term anchor retention!
            val targetFacesBefore = smartDao.getFacesForPerson(targetPersonId)
            val sourceFacesByCluster = sourceEntities.associate { src ->
                src.personId to smartDao.getFacesForPerson(src.personId)
            }

            val resolvedName = overrideName?.trim()?.takeIf { it.isNotEmpty() }
                ?: target.name.takeIf { it.isNotBlank() }
                ?: sourceEntities.firstOrNull { it.name.isNotBlank() }?.name
                ?: ""
            val mergedFavorite = target.isFavorite || sourceEntities.any { it.isFavorite }

            val existingMemoryIds = buildList {
                target.memoryId?.takeIf { it.isNotBlank() }?.let { add(it) }
                sourceEntities
                    .sortedWith(
                        compareByDescending<PersonClusterEntity> { it.name.isNotBlank() }
                            .thenByDescending { it.isFavorite }
                            .thenByDescending { it.sampleCount }
                    )
                    .mapNotNull { it.memoryId?.takeIf { id -> id.isNotBlank() } }
                    .forEach { if (it !in this) add(it) }
            }

            val survivingMemoryId: String? = existingMemoryIds.firstOrNull()
                ?: if (isUserInitiated || resolvedName.isNotBlank() || mergedFavorite) newMemoryId() else null

            if (survivingMemoryId != null) {
                val absorbedMemoryIds = existingMemoryIds.filter { it != survivingMemoryId }
                val survivingExisting = smartDao.getSavedPersonMemoryById(survivingMemoryId)
                val absorbedExisting = absorbedMemoryIds.mapNotNull { smartDao.getSavedPersonMemoryById(it) }
                val allExistingMemories = listOfNotNull(survivingExisting) + absorbedExisting

                val resolvedMemName = resolvedName.ifBlank {
                    allExistingMemories.firstOrNull { it.name.isNotBlank() }?.name.orEmpty()
                }
                val coverOwner = survivingExisting?.takeIf { !it.coverItemId.isNullOrBlank() }
                    ?: absorbedExisting.firstOrNull { !it.coverItemId.isNullOrBlank() }

                val mergedMemory = SavedPersonMemoryEntity(
                    memoryId = survivingMemoryId,
                    name = resolvedMemName,
                    isFavorite = mergedFavorite || allExistingMemories.any { it.isFavorite },
                    isHidden = false,
                    isUserMerged = isUserInitiated || allExistingMemories.any { it.isUserMerged },
                    coverItemId = coverOwner?.coverItemId,
                    coverBboxLeft = coverOwner?.coverBboxLeft,
                    coverBboxTop = coverOwner?.coverBboxTop,
                    coverBboxRight = coverOwner?.coverBboxRight,
                    coverBboxBottom = coverOwner?.coverBboxBottom,
                    updatedAtEpochMs = now,
                    entityKind = target.entityKind
                )
                smartDao.upsertSavedPersonMemory(mergedMemory)

                // Combine saved anchors from surviving + absorbed memories + all active faces
                val existingAnchors = smartDao.getAnchorsForMemories(existingMemoryIds)
                    .map { anchor ->
                        if (anchor.memoryId == survivingMemoryId) anchor
                        else anchor.copy(memoryId = survivingMemoryId, updatedAtEpochMs = now)
                    }
                val newActiveAnchors = buildList {
                    for (face in targetFacesBefore) {
                        add(face.toSavedAnchor(survivingMemoryId, target.personId, isUserAssigned = false, isExcluded = false, now = now))
                    }
                    for ((srcClusterId, srcFaces) in sourceFacesByCluster) {
                        for (face in srcFaces) {
                            add(face.toSavedAnchor(survivingMemoryId, srcClusterId, isUserAssigned = false, isExcluded = false, now = now))
                        }
                    }
                }
                // If user explicitly combined these clusters, drop any stale exclusion that conflicts
                // with a positive face/anchor from the combined clusters.
                val positiveBoxesByItem = (existingAnchors.filterNot { it.isExcluded } + newActiveAnchors)
                    .groupBy { it.itemId }
                val cleanedExisting = if (isUserInitiated) {
                    existingAnchors.filterNot { anc ->
                        if (!anc.isExcluded) return@filterNot false
                        val exclBox = anc.toFaceBox()
                        positiveBoxesByItem[anc.itemId].orEmpty().any { pos ->
                            PersonMemoryEngine.isSameFaceLocation(pos.toFaceBox(), exclBox, singleFaceInPhoto = false)
                        }
                    }
                } else {
                    existingAnchors
                }

                val prunedAnchors = PersonMemoryEngine.pruneAndDeduplicateAnchors(
                    anchors = cleanedExisting + newActiveAnchors,
                    coverItemId = mergedMemory.coverItemId,
                    coverBox = mergedMemory.coverBoxOrNull()
                )
                if (absorbedMemoryIds.isNotEmpty()) {
                    smartDao.deleteAnchorsForMemories(absorbedMemoryIds)
                    smartDao.deleteSavedPersonMemories(absorbedMemoryIds)
                    // Remap any "Not the same" rejections pointing to absorbed memories
                    val absorbedSet = absorbedMemoryIds.toHashSet()
                    val allRejected = smartDao.getAllRejectedMerges()
                    for (rej in allRejected) {
                        if (rej.memoryIdA in absorbedSet || rej.memoryIdB in absorbedSet) {
                            smartDao.deleteRejectedMergeByPairKey(rej.pairKey)
                            val newA = if (rej.memoryIdA in absorbedSet) survivingMemoryId else rej.memoryIdA
                            val newB = if (rej.memoryIdB in absorbedSet) survivingMemoryId else rej.memoryIdB
                            if (newA != newB) {
                                val newKey = FaceClusteringEngine.canonicalPairKey(newA, newB)
                                smartDao.upsertRejectedMerge(
                                    SavedRejectedMergeEntity(
                                        pairKey = newKey,
                                        memoryIdA = minOf(newA, newB),
                                        memoryIdB = maxOf(newA, newB),
                                        createdAtEpochMs = rej.createdAtEpochMs
                                    )
                                )
                            }
                        }
                    }
                }
                smartDao.deleteAnchorsForMemory(survivingMemoryId)
                if (prunedAnchors.isNotEmpty()) {
                    smartDao.upsertSavedPersonAnchors(prunedAnchors)
                }
            }

            smartDao.reassignPersonFaces(sourcesToMerge, targetPersonId)
            smartDao.deletePersons(sourcesToMerge)

            val allFaces = smartDao.getFacesForPerson(targetPersonId)
            val mergedAgeBandEnum = if (target.isPet) {
                FaceClusteringEngine.FaceAgeBand.STANDARD
            } else {
                resolveMajorityAgeBand(allFaces)
            }
            val mergedPrototypes = FaceClusteringEngine.buildPrototypeBankFromFaces(
                allFaces.map { f ->
                    FaceClusteringEngine.FacePrototypeSeed(
                        embedding = FaceClusteringEngine.decodeEmbedding(f.embeddingBlob),
                        ageBand = if (target.isPet) FaceClusteringEngine.FaceAgeBand.STANDARD else FaceClusteringEngine.FaceAgeBand.fromStorageKey(f.ageBand),
                        photoEpochMs = f.photoEpochMs,
                        qualityScore = f.qualityScore
                    )
                }
            )
            // Keep the global centroid sharp on the dominant age band (e.g. adult faces stay crisp
            // when linking old baby photos to an adult), while `prototypesBlob` preserves EVERY age era!
            val primaryBandFaces = if (target.isPet) {
                allFaces
            } else {
                allFaces.filter { FaceClusteringEngine.FaceAgeBand.fromStorageKey(it.ageBand) == mergedAgeBandEnum }
                    .ifEmpty { allFaces }
            }
            val embeddings = primaryBandFaces.map { FaceClusteringEngine.decodeEmbedding(it.embeddingBlob) }
            val mergedCentroid = FaceClusteringEngine.averageNormalizedEmbeddings(embeddings)
            val bestCover = allFaces.firstOrNull { it.faceId == target.coverFaceId }
                ?: primaryBandFaces.maxByOrNull { it.qualityScore }
                ?: allFaces.maxByOrNull { it.qualityScore }
            val (minEpoch, maxEpoch) = resolvePhotoEpochSpan(allFaces, target.minPhotoEpochMs, target.maxPhotoEpochMs)

            smartDao.upsertPerson(
                target.copy(
                    memoryId = survivingMemoryId ?: target.memoryId,
                    name = resolvedName,
                    isFavorite = mergedFavorite,
                    isHidden = false,
                    coverFaceId = bestCover?.faceId ?: target.coverFaceId,
                    coverPhotoId = bestCover?.itemId ?: target.coverPhotoId,
                    coverCropPath = bestCover?.cropPath ?: target.coverCropPath,
                    centroidBlob = if (mergedCentroid.isNotEmpty()) {
                        FaceClusteringEngine.encodeEmbedding(mergedCentroid)
                    } else {
                        target.centroidBlob
                    },
                    sampleCount = allFaces.size.coerceAtLeast(1),
                    updatedAtEpochMs = now,
                    ageBand = mergedAgeBandEnum.storageKey,
                    minPhotoEpochMs = minEpoch,
                    maxPhotoEpochMs = maxEpoch,
                    prototypesBlob = FaceClusteringEngine.encodePrototypes(mergedPrototypes)
                )
            )
        }
        targetPersonId
    }

    data class ReassignPhotosResult(
        val movedFaceCount: Int,
        val destinationPersonId: String?,
        val destinationDisplayName: String,
        val sourceClusterDeleted: Boolean
    )

    /**
     * Removes misclassified photo(s) from [personId] so they never re-attach automatically (even
     * after future AI rebuilds!), recalculating the person's centroid and cover portrait cleanly.
     */
    suspend fun removePhotosFromPerson(personId: String, photoIds: Collection<String>) =
        withContext(Dispatchers.IO) {
            if (photoIds.isEmpty()) return@withContext
            val photoIdSet = photoIds.toSet()
            val now = System.currentTimeMillis()
            database.withTransaction {
                val personBefore = smartDao.getPersonById(personId)
                val removedFaces = smartDao.getFacesForPerson(personId).filter { it.itemId in photoIdSet }
                smartDao.excludePhotosFromPerson(photoIds.toList(), personId)
                recalculateClusterAfterRemoval(personId)

                if (personBefore != null && removedFaces.isNotEmpty()) {
                    val personStillExists = smartDao.getPersonById(personId) != null
                    val memId = personBefore.memoryId?.takeIf { it.isNotBlank() }
                        ?: if (personStillExists) newMemoryId() else null
                    if (memId != null) {
                        val existingMem = smartDao.getSavedPersonMemoryById(memId)
                        val clearCover = existingMem?.coverItemId in photoIdSet
                        val updatedMem = (existingMem ?: SavedPersonMemoryEntity(
                            memoryId = memId,
                            name = personBefore.name.trim(),
                            isFavorite = personBefore.isFavorite,
                            isHidden = personBefore.isHidden,
                            updatedAtEpochMs = now,
                            entityKind = personBefore.entityKind
                        )).copy(
                            coverItemId = if (clearCover) null else existingMem?.coverItemId,
                            coverBboxLeft = if (clearCover) null else existingMem?.coverBboxLeft,
                            coverBboxTop = if (clearCover) null else existingMem?.coverBboxTop,
                            coverBboxRight = if (clearCover) null else existingMem?.coverBboxRight,
                            coverBboxBottom = if (clearCover) null else existingMem?.coverBboxBottom,
                            updatedAtEpochMs = now,
                            entityKind = personBefore.entityKind
                        )
                        smartDao.upsertSavedPersonMemory(updatedMem)
                        if (personStillExists && personBefore.memoryId != memId) {
                            smartDao.updatePersonMemoryId(personId, memId, now)
                        }
                        val remainingAnchors = if (personStillExists) {
                            smartDao.getFacesForPerson(personId).map {
                                it.toSavedAnchor(memId, personId, isUserAssigned = false, isExcluded = false, now = now)
                            }
                        } else {
                            emptyList()
                        }
                        val exclusionAnchors = removedFaces.map {
                            it.toSavedAnchor(memId, personId, isUserAssigned = true, isExcluded = true, now = now)
                        }
                        mergeAnchorsForMemoryLocked(memId, updatedMem, remainingAnchors + exclusionAnchors)
                    }
                }
            }
        }

    /**
     * Moves one or more misclassified photos' faces from [sourcePersonId] directly to an existing
     * [targetPersonId] (or creates a brand-new person/pet cluster if [targetPersonId] is null,
     * optionally named [newPersonName]).
     *
     * Atomically updates both clusters' centroids & covers and durably records both:
     *  - negative exclusion anchors on [sourcePersonId] so these faces never drift back, and
     *  - positive user-assigned anchors on the destination so they stay assigned across AI rebuilds.
     */
    suspend fun reassignPhotosFromPerson(
        sourcePersonId: String,
        photoIds: Collection<String>,
        targetPersonId: String?,
        newPersonName: String = ""
    ): ReassignPhotosResult = withContext(Dispatchers.IO) {
        val photoIdSet = photoIds.toSet()
        if (photoIdSet.isEmpty()) {
            return@withContext ReassignPhotosResult(0, null, "", false)
        }
        val now = System.currentTimeMillis()
        val cleanNewName = newPersonName.trim()
        var movedCount = 0
        var resolvedDestId: String? = null
        var resolvedDestLabel = ""
        var sourceDeleted = false

        database.withTransaction {
            val sourceBefore = smartDao.getPersonById(sourcePersonId) ?: return@withTransaction
            val facesToMove = smartDao.getFacesForPerson(sourcePersonId).filter { it.itemId in photoIdSet }
            if (facesToMove.isEmpty()) return@withTransaction

            // Resolve destination: explicit target, or match existing by typed name, or create new cluster
            val explicitTarget = targetPersonId?.takeIf { it != sourcePersonId }?.let { smartDao.getPersonById(it) }
            val matchedByName = if (explicitTarget == null && cleanNewName.isNotEmpty()) {
                smartDao.getAllPersons().firstOrNull {
                    it.personId != sourcePersonId &&
                        it.entityKind == sourceBefore.entityKind &&
                        it.name.equals(cleanNewName, ignoreCase = true)
                }
            } else null

            val existingDest = explicitTarget ?: matchedByName
            if (existingDest != null && existingDest.entityKind != sourceBefore.entityKind) {
                // Never mix 192-dim human embeddings with 160-dim pet embeddings
                return@withTransaction
            }

            val destId = existingDest?.personId ?: run {
                val createdId = "person_${UUID.randomUUID().toString().take(12)}"
                val leadFace = facesToMove.maxByOrNull { it.qualityScore } ?: facesToMove.first()
                val centroid = FaceClusteringEngine.averageNormalizedEmbeddings(
                    facesToMove.map { FaceClusteringEngine.decodeEmbedding(it.embeddingBlob) }
                )
                smartDao.upsertPerson(
                    PersonClusterEntity(
                        personId = createdId,
                        name = cleanNewName,
                        isHidden = false,
                        isFavorite = false,
                        coverFaceId = leadFace.faceId,
                        coverPhotoId = leadFace.itemId,
                        coverCropPath = leadFace.cropPath,
                        centroidBlob = if (centroid.isNotEmpty()) {
                            FaceClusteringEngine.encodeEmbedding(centroid)
                        } else {
                            leadFace.embeddingBlob
                        },
                        sampleCount = facesToMove.size,
                        updatedAtEpochMs = now,
                        entityKind = sourceBefore.entityKind
                    )
                )
                createdId
            }

            for (face in facesToMove) {
                smartDao.reassignSingleFace(face.faceId, destId)
            }
            movedCount = facesToMove.size
            resolvedDestId = destId

            // Recalculate source cluster and durably record exclusion anchors on source
            recalculateClusterAfterRemoval(sourcePersonId)
            val sourceStillExists = smartDao.getPersonById(sourcePersonId) != null
            sourceDeleted = !sourceStillExists

            val oldMemId = sourceBefore.memoryId?.takeIf { it.isNotBlank() }
                ?: if (sourceStillExists) newMemoryId() else null
            if (oldMemId != null) {
                val existingOldMem = smartDao.getSavedPersonMemoryById(oldMemId)
                val clearOldCover = existingOldMem?.coverItemId in photoIdSet
                val updatedOldMem = (existingOldMem ?: SavedPersonMemoryEntity(
                    memoryId = oldMemId,
                    name = sourceBefore.name.trim(),
                    isFavorite = sourceBefore.isFavorite,
                    isHidden = sourceBefore.isHidden,
                    updatedAtEpochMs = now,
                    entityKind = sourceBefore.entityKind
                )).copy(
                    coverItemId = if (clearOldCover) null else existingOldMem?.coverItemId,
                    coverBboxLeft = if (clearOldCover) null else existingOldMem?.coverBboxLeft,
                    coverBboxTop = if (clearOldCover) null else existingOldMem?.coverBboxTop,
                    coverBboxRight = if (clearOldCover) null else existingOldMem?.coverBboxRight,
                    coverBboxBottom = if (clearOldCover) null else existingOldMem?.coverBboxBottom,
                    updatedAtEpochMs = now,
                    entityKind = sourceBefore.entityKind
                )
                smartDao.upsertSavedPersonMemory(updatedOldMem)
                if (sourceStillExists && sourceBefore.memoryId != oldMemId) {
                    smartDao.updatePersonMemoryId(sourcePersonId, oldMemId, now)
                }
                val remainingOldAnchors = if (sourceStillExists) {
                    smartDao.getFacesForPerson(sourcePersonId).map {
                        it.toSavedAnchor(oldMemId, sourcePersonId, isUserAssigned = false, isExcluded = false, now = now)
                    }
                } else emptyList()
                val exclusionAnchors = facesToMove.map {
                    it.toSavedAnchor(oldMemId, sourcePersonId, isUserAssigned = true, isExcluded = true, now = now)
                }
                mergeAnchorsForMemoryLocked(oldMemId, updatedOldMem, remainingOldAnchors + exclusionAnchors)
            }

            // Recalculate destination cluster and durably record positive user-assigned anchors
            recalculateClusterAfterRemoval(destId)
            val destPerson = smartDao.getPersonById(destId)
            if (destPerson != null) {
                resolvedDestLabel = destPerson.name.trim().ifBlank {
                    if (destPerson.isPet) {
                        PetRecognitionEngine.PetSpecies.labelForEntityKind(destPerson.entityKind).lowercase(Locale.US)
                    } else if (existingDest == null) {
                        "new person"
                    } else {
                        "person"
                    }
                }
                val destMemId = destPerson.memoryId?.takeIf { it.isNotBlank() } ?: newMemoryId()
                val existingDestMem = smartDao.getSavedPersonMemoryById(destMemId)
                val updatedDestMem = SavedPersonMemoryEntity(
                    memoryId = destMemId,
                    name = destPerson.name.trim().ifBlank { existingDestMem?.name.orEmpty() },
                    isFavorite = destPerson.isFavorite || existingDestMem?.isFavorite == true,
                    isHidden = destPerson.isHidden,
                    isUserMerged = true,
                    coverItemId = existingDestMem?.coverItemId,
                    coverBboxLeft = existingDestMem?.coverBboxLeft,
                    coverBboxTop = existingDestMem?.coverBboxTop,
                    coverBboxRight = existingDestMem?.coverBboxRight,
                    coverBboxBottom = existingDestMem?.coverBboxBottom,
                    updatedAtEpochMs = now,
                    entityKind = destPerson.entityKind
                )
                smartDao.upsertSavedPersonMemory(updatedDestMem)
                if (destPerson.memoryId != destMemId) {
                    smartDao.updatePersonMemoryId(destId, destMemId, now)
                }
                val movedFaceIds = facesToMove.mapTo(HashSet(facesToMove.size)) { it.faceId }
                val movedBoxesByItem = facesToMove.groupBy { it.itemId }
                // Drop any stale exclusion on destination for these exact moved faces
                val existingDestAnchors = smartDao.getAnchorsForMemory(destMemId).filterNot { anc ->
                    if (!anc.isExcluded) return@filterNot false
                    val movedForItem = movedBoxesByItem[anc.itemId].orEmpty()
                    movedForItem.any { mf ->
                        PersonMemoryEngine.isSameFaceLocation(
                            PersonMemoryEngine.FaceBox(mf.bboxLeft, mf.bboxTop, mf.bboxRight, mf.bboxBottom),
                            anc.toFaceBox(),
                            singleFaceInPhoto = false
                        )
                    }
                }
                val batchOrigin = "reassigned_${now}"
                val destFaceAnchors = smartDao.getFacesForPerson(destId).map { f ->
                    val wasMoved = f.faceId in movedFaceIds
                    f.toSavedAnchor(
                        memoryId = destMemId,
                        originGroupId = if (wasMoved) batchOrigin else destId,
                        isUserAssigned = wasMoved,
                        isExcluded = false,
                        now = now
                    )
                }
                val prunedDest = PersonMemoryEngine.pruneAndDeduplicateAnchors(
                    anchors = existingDestAnchors + destFaceAnchors,
                    coverItemId = updatedDestMem.coverItemId,
                    coverBox = updatedDestMem.coverBoxOrNull()
                )
                smartDao.deleteAnchorsForMemory(destMemId)
                if (prunedDest.isNotEmpty()) {
                    smartDao.upsertSavedPersonAnchors(prunedDest)
                }
            }
        }

        ReassignPhotosResult(
            movedFaceCount = movedCount,
            destinationPersonId = resolvedDestId,
            destinationDisplayName = resolvedDestLabel,
            sourceClusterDeleted = sourceDeleted
        )
    }

    /**
     * Moves a single detected face to another person cluster (or creates a brand-new person if
     * [targetPersonId] is null), recalculates both clusters' centroids, and durably remembers
     * both the exclusion from the old person and the assignment to the destination person.
     */
    suspend fun reassignFaceToPerson(
        faceId: String,
        targetPersonId: String?,
        newPersonName: String = ""
    ) = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        val cleanNewName = newPersonName.trim()
        database.withTransaction {
            val face = smartDao.getFaceById(faceId) ?: return@withTransaction
            val oldPersonId = face.personId
            val oldPersonBefore = oldPersonId?.let { smartDao.getPersonById(it) }
            val sourceKind = oldPersonBefore?.entityKind ?: PersonClusterEntity.KIND_HUMAN

            val explicitTarget = targetPersonId?.let { smartDao.getPersonById(it) }
            if (explicitTarget != null && explicitTarget.entityKind != sourceKind) {
                return@withTransaction
            }
            val matchedByName = if (explicitTarget == null && cleanNewName.isNotEmpty()) {
                smartDao.getAllPersons().firstOrNull {
                    it.personId != oldPersonId &&
                        it.entityKind == sourceKind &&
                        it.name.equals(cleanNewName, ignoreCase = true)
                }
            } else null

            val destId = explicitTarget?.personId ?: matchedByName?.personId ?: run {
                val createdId = "person_${UUID.randomUUID().toString().take(12)}"
                smartDao.upsertPerson(
                    PersonClusterEntity(
                        personId = createdId,
                        name = cleanNewName,
                        isHidden = false,
                        isFavorite = false,
                        coverFaceId = face.faceId,
                        coverPhotoId = face.itemId,
                        coverCropPath = face.cropPath,
                        centroidBlob = face.embeddingBlob,
                        sampleCount = 1,
                        updatedAtEpochMs = now,
                        entityKind = sourceKind
                    )
                )
                createdId
            }
            smartDao.reassignSingleFace(faceId, destId)
            if (oldPersonId != null && oldPersonId != destId) {
                recalculateClusterAfterRemoval(oldPersonId)
                if (oldPersonBefore != null) {
                    val oldStillExists = smartDao.getPersonById(oldPersonId) != null
                    val oldMemId = oldPersonBefore.memoryId?.takeIf { it.isNotBlank() }
                        ?: if (oldStillExists) newMemoryId() else null
                    if (oldMemId != null) {
                        val existingOldMem = smartDao.getSavedPersonMemoryById(oldMemId)
                        val clearOldCover = existingOldMem?.coverItemId == face.itemId
                        val updatedOldMem = (existingOldMem ?: SavedPersonMemoryEntity(
                            memoryId = oldMemId,
                            name = oldPersonBefore.name.trim(),
                            isFavorite = oldPersonBefore.isFavorite,
                            isHidden = oldPersonBefore.isHidden,
                            updatedAtEpochMs = now,
                            entityKind = sourceKind
                        )).copy(
                            coverItemId = if (clearOldCover) null else existingOldMem?.coverItemId,
                            coverBboxLeft = if (clearOldCover) null else existingOldMem?.coverBboxLeft,
                            coverBboxTop = if (clearOldCover) null else existingOldMem?.coverBboxTop,
                            coverBboxRight = if (clearOldCover) null else existingOldMem?.coverBboxRight,
                            coverBboxBottom = if (clearOldCover) null else existingOldMem?.coverBboxBottom,
                            updatedAtEpochMs = now,
                            entityKind = sourceKind
                        )
                        smartDao.upsertSavedPersonMemory(updatedOldMem)
                        if (oldStillExists && oldPersonBefore.memoryId != oldMemId) {
                            smartDao.updatePersonMemoryId(oldPersonId, oldMemId, now)
                        }
                        val remainingOldAnchors = if (oldStillExists) {
                            smartDao.getFacesForPerson(oldPersonId).map {
                                it.toSavedAnchor(oldMemId, oldPersonId, isUserAssigned = false, isExcluded = false, now = now)
                            }
                        } else emptyList()
                        val excl = face.toSavedAnchor(oldMemId, oldPersonId, isUserAssigned = true, isExcluded = true, now = now)
                        mergeAnchorsForMemoryLocked(oldMemId, updatedOldMem, remainingOldAnchors + excl)
                    }
                }
            }
            recalculateClusterAfterRemoval(destId)

            // Durably remember this face's positive assignment to destId
            val destPerson = smartDao.getPersonById(destId)
            if (destPerson != null) {
                val destMemId = destPerson.memoryId?.takeIf { it.isNotBlank() } ?: newMemoryId()
                val existingDestMem = smartDao.getSavedPersonMemoryById(destMemId)
                val updatedDestMem = SavedPersonMemoryEntity(
                    memoryId = destMemId,
                    name = destPerson.name.trim().ifBlank { existingDestMem?.name.orEmpty() },
                    isFavorite = destPerson.isFavorite || existingDestMem?.isFavorite == true,
                    isHidden = destPerson.isHidden,
                    isUserMerged = true,
                    coverItemId = existingDestMem?.coverItemId,
                    coverBboxLeft = existingDestMem?.coverBboxLeft,
                    coverBboxTop = existingDestMem?.coverBboxTop,
                    coverBboxRight = existingDestMem?.coverBboxRight,
                    coverBboxBottom = existingDestMem?.coverBboxBottom,
                    updatedAtEpochMs = now,
                    entityKind = destPerson.entityKind
                )
                smartDao.upsertSavedPersonMemory(updatedDestMem)
                if (destPerson.memoryId != destMemId) {
                    smartDao.updatePersonMemoryId(destId, destMemId, now)
                }
                // Drop any stale exclusion on destMemId for this exact face
                val existingDestAnchors = smartDao.getAnchorsForMemory(destMemId).filterNot { anc ->
                    anc.isExcluded && anc.itemId == face.itemId && PersonMemoryEngine.isSameFaceLocation(
                        PersonMemoryEngine.FaceBox(face.bboxLeft, face.bboxTop, face.bboxRight, face.bboxBottom),
                        anc.toFaceBox(),
                        singleFaceInPhoto = false
                    )
                }
                val destFaceAnchors = smartDao.getFacesForPerson(destId).map { f ->
                    f.toSavedAnchor(
                        memoryId = destMemId,
                        originGroupId = if (f.faceId == face.faceId) "reassigned_${face.faceId}" else destId,
                        isUserAssigned = f.faceId == face.faceId,
                        isExcluded = false,
                        now = now
                    )
                }
                val prunedDest = PersonMemoryEngine.pruneAndDeduplicateAnchors(
                    anchors = existingDestAnchors + destFaceAnchors,
                    coverItemId = updatedDestMem.coverItemId,
                    coverBox = updatedDestMem.coverBoxOrNull()
                )
                smartDao.deleteAnchorsForMemory(destMemId)
                if (prunedDest.isNotEmpty()) {
                    smartDao.upsertSavedPersonAnchors(prunedDest)
                }
            }
        }
    }

    /**
     * Manually tags a person or pet on any photo/video — ideal for hard shots where no face or pet
     * detector could fire (heavy sunglasses, back of head, pet tucked under a blanket, etc.).
     * Inserts a zero-embedding user-assigned face entry (so facial centroids/prototypes stay 100%
     * unpolluted!) plus a durable `SavedPersonAnchorEntity` that survives future AI index rebuilds.
     */
    suspend fun manuallyTagPersonInPhoto(
        item: MediaItem,
        targetPersonId: String?,
        newName: String? = null,
        entityKind: String = PersonClusterEntity.KIND_HUMAN
    ): String? = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        val cleanName = newName?.trim().orEmpty()
        var resolvedPersonId: String? = null

        database.withTransaction {
            val existingFacesForItem = smartDao.getFacesForPhotos(listOf(item.id))
                .filterNot { it.isExcludedByUser }

            val targetCluster: PersonClusterEntity = if (!targetPersonId.isNullOrBlank()) {
                val found = smartDao.getPersonById(targetPersonId) ?: return@withTransaction
                if (existingFacesForItem.any { it.personId == found.personId }) {
                    resolvedPersonId = found.personId
                    return@withTransaction
                }
                found
            } else {
                val normalizedKind = when (entityKind) {
                    PersonClusterEntity.KIND_PET_DOG,
                    PersonClusterEntity.KIND_PET_CAT,
                    PersonClusterEntity.KIND_PET_RABBIT,
                    PersonClusterEntity.KIND_PET_SMALL,
                    PersonClusterEntity.KIND_PET_BIRD -> entityKind
                    else -> PersonClusterEntity.KIND_HUMAN
                }
                val newId = "person_${UUID.randomUUID().toString().take(12)}"
                val created = PersonClusterEntity(
                    personId = newId,
                    name = cleanName,
                    isHidden = false,
                    isFavorite = false,
                    coverFaceId = null,
                    coverPhotoId = item.id,
                    coverCropPath = null,
                    centroidBlob = ByteArray(0),
                    sampleCount = 1,
                    updatedAtEpochMs = now,
                    memoryId = null,
                    entityKind = normalizedKind,
                    ageBand = PersonClusterEntity.AGE_STANDARD,
                    minPhotoEpochMs = item.createdTimeEpochMs.coerceAtLeast(0L),
                    maxPhotoEpochMs = item.createdTimeEpochMs.coerceAtLeast(0L),
                    prototypesBlob = ByteArray(0)
                )
                smartDao.upsertPerson(created)
                created
            }

            val destId = targetCluster.personId
            val faceId = "${item.id}_manual_${destId.takeLast(8)}"
            val manualFace = DetectedFaceEntity(
                faceId = faceId,
                itemId = item.id,
                personId = destId,
                embeddingBlob = ByteArray(0), // Zero-weight manual tag: never pollutes embeddings!
                bboxLeft = 0.05f,
                bboxTop = 0.05f,
                bboxRight = 0.95f,
                bboxBottom = 0.95f,
                qualityScore = 0.12f,
                cropPath = targetCluster.coverCropPath,
                isExcludedByUser = false,
                detectedAtEpochMs = now,
                ageBand = targetCluster.ageBand,
                photoEpochMs = item.createdTimeEpochMs.coerceAtLeast(0L)
            )
            smartDao.upsertFaces(listOf(manualFace))

            val updatedMin = mergeMinEpoch(targetCluster.minPhotoEpochMs, item.createdTimeEpochMs)
            val updatedMax = mergeMaxEpoch(targetCluster.maxPhotoEpochMs, item.createdTimeEpochMs)
            val allFaces = smartDao.getFacesForPerson(destId)
            val memId = targetCluster.memoryId?.takeIf { it.isNotBlank() } ?: newMemoryId()
            val existingMem = smartDao.getSavedPersonMemoryById(memId)
            val updatedMem = SavedPersonMemoryEntity(
                memoryId = memId,
                name = targetCluster.name.trim().ifBlank { existingMem?.name.orEmpty() },
                isFavorite = targetCluster.isFavorite || existingMem?.isFavorite == true,
                isHidden = false,
                isUserMerged = true,
                coverItemId = existingMem?.coverItemId,
                coverBboxLeft = existingMem?.coverBboxLeft,
                coverBboxTop = existingMem?.coverBboxTop,
                coverBboxRight = existingMem?.coverBboxRight,
                coverBboxBottom = existingMem?.coverBboxBottom,
                updatedAtEpochMs = now,
                entityKind = targetCluster.entityKind
            )
            smartDao.upsertSavedPersonMemory(updatedMem)
            smartDao.upsertPerson(
                targetCluster.copy(
                    memoryId = memId,
                    isHidden = false,
                    sampleCount = allFaces.size.coerceAtLeast(1),
                    minPhotoEpochMs = updatedMin,
                    maxPhotoEpochMs = updatedMax,
                    updatedAtEpochMs = now
                )
            )

            // Persist durable user-assigned anchor (and drop any conflicting exclusion on this item)
            val existingAnchors = smartDao.getAnchorsForMemory(memId)
                .filterNot { it.isExcluded && it.itemId == item.id }
            val newAnchor = manualFace.toSavedAnchor(
                memoryId = memId,
                originGroupId = "manual_tag_$now",
                isUserAssigned = true,
                isExcluded = false,
                now = now
            )
            val pruned = PersonMemoryEngine.pruneAndDeduplicateAnchors(
                anchors = existingAnchors + newAnchor,
                coverItemId = updatedMem.coverItemId,
                coverBox = updatedMem.coverBoxOrNull()
            )
            smartDao.deleteAnchorsForMemory(memId)
            if (pruned.isNotEmpty()) {
                smartDao.upsertSavedPersonAnchors(pruned)
            }
            resolvedPersonId = destId
        }
        resolvedPersonId
    }

    /**
     * Deep single-photo rescan invoked interactively from the Viewer long-press overlay:
     * runs full multi-pass face detection (Pass 1 + padded close-up + shadow-lift + 1920px tiled
     * group pass + foreground salience filter) AND multi-pet detection, replacing stale auto-detected
     * boxes while preserving all manual user tags & durable user anchors.
     */
    suspend fun rescanPhotoDeep(item: MediaItem): Int = withContext(Dispatchers.IO) {
        if (item.isRaw || item.isVideo) return@withContext 0
        if (HiddenLockedFolderManager.isHiddenFileUri(item.localContentUri)) return@withContext 0
        val blockedFolderIds = computeBlockedFolderIdsFromDb()
        if (item.parentId in blockedFolderIds) return@withContext 0

        interactiveScanMutex.lock()
        try {
            ensurePersonMemoryMigrated()
            val bitmap = decodeScanBitmap(item) ?: return@withContext 0
            try {
                val inputImage = InputImage.fromBitmap(bitmap, 0)
                val facesResult = runCatching {
                    Tasks.await(faceDetector.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                }
                val labelsResult = runCatching {
                    Tasks.await(imageLabeler.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                }
                if (facesResult.isFailure) return@withContext 0

                val detectedFaces = facesResult.getOrDefault(emptyList())
                val rawMlLabels = labelsResult.getOrDefault(emptyList()).map { it.text to it.confidence }
                val wholeProbs = objectEngine.classifyProbabilities(bitmap)
                val wholeAnimal = wholeProbs?.let { AnimalTaxonomy.analyze(it) }
                val rawImageNetLabels = if (wholeProbs != null) {
                    objectEngine.topLabels(wholeProbs, topK = 5, minConfidence = 0.22f, excludeAnimals = true)
                } else emptyList()
                val animalSpecificLabel = if (wholeProbs != null && wholeAnimal != null) {
                    wholeAnimal.dominantTopIndex
                        .takeIf { idx -> idx >= 0 && (wholeProbs.getOrNull(idx) ?: 0f) >= 0.25f }
                        ?.let { idx -> objectEngine.labelAt(idx) }
                } else null
                val mergedObjects = SmartObjectVocabulary.mergeSceneAndObjectLabels(
                    mlKitLabels = rawMlLabels,
                    imageNetLabels = rawImageNetLabels,
                    animal = wholeAnimal,
                    animalSpecificLabel = animalSpecificLabel
                )

                val now = System.currentTimeMillis()
                val existingFaces = smartDao.getFacesForPhotos(listOf(item.id))
                val keptManualFaces = existingFaces.filter { !it.isExcludedByUser && it.faceId.contains("_manual_") }
                val oldAutoFaces = existingFaces.filterNot { it.faceId.contains("_manual_") }
                val oldAffectedPersonIds = oldAutoFaces.mapNotNullTo(LinkedHashSet()) { it.personId }
                val alreadyManualPids = keptManualFaces.mapNotNullTo(HashSet()) { it.personId }

                val savedMemoryLookup = loadSavedMemoryLookup()
                val inMemoryClusters = loadInMemoryClustersWithContext()
                val photoCity = loadCityByItemIdMap()[item.id]
                val dirtyClusterIds = LinkedHashSet<String>()
                val skipYoungChildren = preferencesManager.latestPreferences.skipYoungChildrenInPeople

                val groupDetection = detectAllFacesWithGroupPass(
                    baseBitmap = bitmap,
                    item = item,
                    pass1MlFaces = detectedFaces,
                    wholePhotoMlLabels = rawMlLabels,
                    wholePhotoAnimal = wholeAnimal,
                    forceDeepRescue = true
                )
                val freshFaces = ArrayList<DetectedFaceEntity>(groupDetection.candidates.size + 4)
                val processedHumanFaces: List<DetectedFaceEntity>
                try {
                    processedHumanFaces = processPhotoFaces(
                        bitmap = groupDetection.workingBitmap,
                        item = item,
                        candidates = groupDetection.candidates,
                        isGroupScene = groupDetection.isGroupScene,
                        now = now,
                        clusters = inMemoryClusters,
                        dirtyClusterIds = dirtyClusterIds,
                        wholePhotoAnimal = wholeAnimal,
                        wholePhotoMlLabels = rawMlLabels,
                        savedMemoryLookup = savedMemoryLookup,
                        skipYoungChildren = skipYoungChildren,
                        photoCity = photoCity,
                        alreadyAssignedPersonIds = alreadyManualPids
                    )
                    freshFaces.addAll(processedHumanFaces)
                } finally {
                    if (groupDetection.ownsWorkingBitmap) {
                        groupDetection.workingBitmap.recycle()
                    }
                }

                val humanBoxes = processedHumanFaces.map {
                    PersonMemoryEngine.FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                }
                val ownerAdultIds = processedHumanFaces.mapNotNullTo(HashSet()) { f ->
                    val pid = f.personId ?: return@mapNotNullTo null
                    val st = inMemoryClusters[pid]
                    if (st != null && !st.entity.isPet && !st.resolvedAgeBand().isYouth) pid else null
                }
                val processedPets = processDomesticPets(
                    bitmap = bitmap,
                    item = item,
                    wholeProbs = wholeProbs,
                    wholeAnimal = wholeAnimal,
                    rawMlLabels = rawMlLabels,
                    now = now,
                    clusters = inMemoryClusters,
                    dirtyClusterIds = dirtyClusterIds,
                    savedMemoryLookup = savedMemoryLookup,
                    humanFaceBoxes = humanBoxes,
                    coOccurringAdultIds = ownerAdultIds,
                    photoCity = photoCity,
                    alreadyAssignedPersonIds = alreadyManualPids
                )
                freshFaces.addAll(processedPets)

                val clustersToWrite = dirtyClusterIds.mapNotNull { inMemoryClusters[it]?.entity }
                database.withTransaction {
                    if (oldAutoFaces.isNotEmpty()) {
                        smartDao.deleteFacesByIds(oldAutoFaces.map { it.faceId })
                    }
                    if (clustersToWrite.isNotEmpty()) {
                        smartDao.upsertPersons(clustersToWrite)
                    }
                    if (freshFaces.isNotEmpty()) {
                        smartDao.upsertFaces(freshFaces)
                    }
                    smartDao.upsertSmartIndex(
                        listOf(
                            PhotoSmartIndexEntity(
                                itemId = item.id,
                                dateModifiedMs = item.createdTimeEpochMs,
                                faceCount = processedHumanFaces.size + keptManualFaces.size,
                                labelsCsv = mergedObjects.displayLabels.joinToString(","),
                                labelSearchTokens = mergedObjects.searchTokens,
                                isDriveItem = !item.isLocal,
                                indexedAtEpochMs = now
                            )
                        )
                    )
                    // Recalculate any previously touched clusters so removed background passersby disappear cleanly
                    for (pid in oldAffectedPersonIds) {
                        recalculateClusterAfterRemoval(pid)
                    }
                }
                freshFaces.size + keptManualFaces.size
            } finally {
                bitmap.recycle()
            }
        } finally {
            interactiveScanMutex.unlock()
        }
    }

    /**
     * Targeted high-resolution re-detection around either an existing highlighted face/pet box
     * (`existingFaceId != null`) OR an undetected/missed spot the user tapped (`tapNormX, tapNormY`).
     *
     * Runs normal ROI -> shadow-lift ROI -> ±20° rotated ROI face detection + domestic pet
     * verification, extracts a high-accuracy 4-pass TTA embedding, and ranks all existing people/pets
     * by live similarity so the user can link any tricky or missed group-photo face in one tap!
     */
    suspend fun rescanFaceOrPetRegion(
        item: MediaItem,
        existingFaceId: String? = null,
        tapNormX: Float? = null,
        tapNormY: Float? = null
    ): TargetedFaceScanResult? = withContext(Dispatchers.IO) {
        if (item.isRaw || item.isVideo) return@withContext null
        interactiveScanMutex.lock()
        try {
            val existingFace = existingFaceId?.let { smartDao.getFaceById(it) }
            val existingPerson = existingFace?.personId?.let { smartDao.getPersonById(it) }
            val bitmap = decodeGroupHiResBitmap(item, minRequiredWidth = 1000)
                ?: decodeScanBitmap(item)
                ?: return@withContext null
            try {
                val imgW = bitmap.width
                val imgH = bitmap.height
                if (imgW < 64 || imgH < 64) return@withContext null
                val imgWf = imgW.toFloat()
                val imgHf = imgH.toFloat()

                val targetBox = existingFace?.let {
                    PersonMemoryEngine.FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                }
                val centerNormX = when {
                    targetBox != null -> targetBox.centerX
                    tapNormX != null -> tapNormX.coerceIn(0.02f, 0.98f)
                    else -> 0.5f
                }
                val centerNormY = when {
                    targetBox != null -> targetBox.centerY
                    tapNormY != null -> tapNormY.coerceIn(0.02f, 0.98f)
                    else -> 0.5f
                }

                // Compute generous high-res ROI window centered around the tapped face/spot
                val roiHalfW = if (targetBox != null) {
                    (targetBox.width * 1.45f).coerceIn(0.16f, 0.48f)
                } else {
                    0.20f
                }
                val roiHalfH = if (targetBox != null) {
                    (targetBox.height * 1.45f).coerceIn(0.16f, 0.48f)
                } else {
                    0.20f
                }
                val roiLeftPx = ((centerNormX - roiHalfW) * imgWf).toInt().coerceIn(0, (imgW - 48).coerceAtLeast(0))
                val roiTopPx = ((centerNormY - roiHalfH) * imgHf).toInt().coerceIn(0, (imgH - 48).coerceAtLeast(0))
                val roiRightPx = ((centerNormX + roiHalfW) * imgWf).toInt().coerceIn(roiLeftPx + 48, imgW)
                val roiBottomPx = ((centerNormY + roiHalfH) * imgHf).toInt().coerceIn(roiTopPx + 48, imgH)
                val roiW = (roiRightPx - roiLeftPx).coerceAtLeast(48)
                val roiH = (roiBottomPx - roiTopPx).coerceAtLeast(48)

                val roiBitmap = runCatching {
                    Bitmap.createBitmap(bitmap, roiLeftPx, roiTopPx, roiW, roiH)
                }.getOrNull() ?: return@withContext null

                val targetPxX = centerNormX * imgWf
                val targetPxY = centerNormY * imgHf
                val preferPet = existingPerson?.isPet == true

                try {
                    val allPersons = smartDao.getAllPersons().filterNot { it.isHidden }
                    val facesByPersonCount = smartDao.getAllActiveLightFacesSync()
                        .groupingBy { it.personId }
                        .eachCount()

                    fun buildRankedMatches(
                        embedding: FloatArray?,
                        entityKind: String
                    ): List<InteractiveFaceCandidateMatch> {
                        val isPetKind = entityKind != PersonClusterEntity.KIND_HUMAN
                        val pool = allPersons.filter { p ->
                            if (isPetKind) p.isPet else !p.isPet
                        }
                        if (pool.isEmpty()) return emptyList()
                        val rankedSimByPid: Map<String, Float> = if (embedding != null && embedding.isNotEmpty()) {
                            val candidates = pool.mapNotNull { p ->
                                val st = MutableClusterState.fromEntity(p)
                                if (st.centroid.isEmpty() && st.prototypes.isEmpty()) null else st.toClusterCandidate()
                            }
                            FaceClusteringEngine.rankCandidateClustersForFace(
                                embedding = embedding,
                                candidates = candidates,
                                limit = 24
                            ).associate { it.personId to it.similarity }
                        } else {
                            emptyMap()
                        }
                        return pool
                            .map { p ->
                                val sim = rankedSimByPid[p.personId] ?: 0f
                                val sameSpeciesBonus = if (isPetKind && p.entityKind == entityKind) 0.05f else 0f
                                Triple(p, sim, sim + sameSpeciesBonus)
                            }
                            .sortedWith(
                                compareByDescending<Triple<PersonClusterEntity, Float, Float>> { it.third }
                                    .thenByDescending { it.first.isFavorite }
                                    .thenBy { if (it.first.name.isNotBlank()) 0 else 1 }
                                    .thenByDescending { facesByPersonCount[it.first.personId] ?: it.first.sampleCount }
                            )
                            .take(16)
                            .map { (p, sim, _) ->
                                InteractiveFaceCandidateMatch(
                                    personId = p.personId,
                                    name = p.name,
                                    entityKind = p.entityKind,
                                    coverCropPath = p.coverCropPath,
                                    photoCount = (facesByPersonCount[p.personId] ?: p.sampleCount).coerceAtLeast(1),
                                    similarity = sim
                                )
                            }
                    }

                    // 1. Human face multi-strategy targeted detection (Normal -> Shadow-Lift -> ±20° Tilt Rescue)
                    var bestHumanCand: FaceEmbeddingEngine.DetectedFaceCandidate? = null
                    if (!preferPet) {
                        val roiFound = ArrayList<FaceEmbeddingEngine.DetectedFaceCandidate>(6)

                        fun runDetectorOnRoi(src: Bitmap, angleDeg: Float = 0f): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
                            val work = if (angleDeg == 0f) {
                                src
                            } else {
                                val m = Matrix().apply { postRotate(angleDeg) }
                                runCatching { Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true) }.getOrNull()
                                    ?: return emptyList()
                            }
                            return try {
                                val faces = runCatching {
                                    Tasks.await(
                                        faceDetector.process(InputImage.fromBitmap(work, 0)),
                                        ML_TIMEOUT_SEC,
                                        TimeUnit.SECONDS
                                    )
                                }.getOrDefault(emptyList())
                                if (angleDeg == 0f) {
                                    faces.map {
                                        FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(
                                            face = it,
                                            offsetX = roiLeftPx.toFloat(),
                                            offsetY = roiTopPx.toFloat(),
                                            sourceTileScale = 2f
                                        )
                                    }
                                } else {
                                    // Map rotated-crop box & landmarks back to unrotated ROI -> full bitmap coords
                                    val rad = Math.toRadians(-angleDeg.toDouble())
                                    val cosA = kotlin.math.cos(rad).toFloat()
                                    val sinA = kotlin.math.sin(rad).toFloat()
                                    val wCx = work.width * 0.5f
                                    val wCy = work.height * 0.5f
                                    val rCx = src.width * 0.5f + roiLeftPx.toFloat()
                                    val rCy = src.height * 0.5f + roiTopPx.toFloat()
                                    fun unrotate(pt: FaceClusteringEngine.Point2D?): FaceClusteringEngine.Point2D? {
                                        pt ?: return null
                                        val dx = pt.x - wCx
                                        val dy = pt.y - wCy
                                        return FaceClusteringEngine.Point2D(
                                            x = dx * cosA - dy * sinA + rCx,
                                            y = dx * sinA + dy * cosA + rCy
                                        )
                                    }
                                    faces.map { f ->
                                        val raw = FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(f, sourceTileScale = 2f)
                                        val c = unrotate(FaceClusteringEngine.Point2D(raw.centerX, raw.centerY))
                                            ?: FaceClusteringEngine.Point2D(rCx, rCy)
                                        val halfW = raw.width * 0.5f
                                        val halfH = raw.height * 0.5f
                                        raw.copy(
                                            left = (c.x - halfW).coerceIn(0f, imgWf),
                                            top = (c.y - halfH).coerceIn(0f, imgHf),
                                            right = (c.x + halfW).coerceIn(0f, imgWf),
                                            bottom = (c.y + halfH).coerceIn(0f, imgHf),
                                            leftEye = unrotate(raw.leftEye),
                                            rightEye = unrotate(raw.rightEye),
                                            nose = unrotate(raw.nose),
                                            mouthLeft = unrotate(raw.mouthLeft),
                                            mouthRight = unrotate(raw.mouthRight),
                                            mouthBottom = unrotate(raw.mouthBottom)
                                        )
                                    }
                                }
                            } finally {
                                if (work !== src) work.recycle()
                            }
                        }

                        fun pickClosestToTarget(
                            list: List<FaceEmbeddingEngine.DetectedFaceCandidate>
                        ): FaceEmbeddingEngine.DetectedFaceCandidate? {
                            return list
                                .filter { it.width >= 26f && it.height >= 26f }
                                .filter { cand ->
                                    val box = cand.toNormalizedBox(imgWf, imgHf)
                                    if (targetBox != null) {
                                        PersonMemoryEngine.computeIoU(box, targetBox) >= 0.15f ||
                                            PersonMemoryEngine.containsPoint(box, centerNormX, centerNormY) ||
                                            PersonMemoryEngine.containsPoint(targetBox, box.centerX, box.centerY)
                                    } else {
                                        val dx = (cand.centerX - targetPxX) / imgWf
                                        val dy = (cand.centerY - targetPxY) / imgHf
                                        kotlin.math.hypot(dx.toDouble(), dy.toDouble()) <= 0.16
                                    }
                                }
                                .minByOrNull { cand ->
                                    val dx = cand.centerX - targetPxX
                                    val dy = cand.centerY - targetPxY
                                    val dist = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
                                    dist - cand.landmarkCompletenessCount * 6f
                                }
                        }

                        roiFound.addAll(runDetectorOnRoi(roiBitmap, 0f))
                        bestHumanCand = pickClosestToTarget(roiFound)

                        if (bestHumanCand == null) {
                            val shadowRoi = roiBitmap.copy(Bitmap.Config.ARGB_8888, true)
                            try {
                                applyShadowLiftInPlace(shadowRoi)
                                roiFound.addAll(runDetectorOnRoi(shadowRoi, 0f))
                                bestHumanCand = pickClosestToTarget(roiFound)
                            } finally {
                                shadowRoi.recycle()
                            }
                        }
                        if (bestHumanCand == null) {
                            roiFound.addAll(runDetectorOnRoi(roiBitmap, -20f))
                            roiFound.addAll(runDetectorOnRoi(roiBitmap, 20f))
                            bestHumanCand = pickClosestToTarget(roiFound)
                        }
                    }

                    if (bestHumanCand != null) {
                        val detectedBox = bestHumanCand.toNormalizedBox(imgWf, imgHf)
                        val embedding = faceEngine.computeEmbedding(
                            source = bitmap,
                            candidate = bestHumanCand,
                            enhancedMultiScaleTta = true
                        )
                        val avatarBmp = faceEngine.extractAvatarPortraitCrop(bitmap, bestHumanCand)
                        val cropPath = if (avatarBmp != null) {
                            try {
                                faceEngine.saveAvatarBitmap(avatarBmp, "${item.id}_tap_${UUID.randomUUID().toString().take(8)}")
                            } finally {
                                avatarBmp.recycle()
                            }
                        } else null
                        val quality = FaceClusteringEngine.computeFaceQualityScore(
                            faceWidthPx = bestHumanCand.width,
                            faceHeightPx = bestHumanCand.height,
                            imageWidthPx = imgWf,
                            eulerY = bestHumanCand.eulerY,
                            eulerX = bestHumanCand.eulerX,
                            leftEyeOpen = bestHumanCand.leftEyeOpenProb,
                            rightEyeOpen = bestHumanCand.rightEyeOpenProb,
                            smilingProb = bestHumanCand.smilingProb
                        )
                        val ranked = buildRankedMatches(embedding, PersonClusterEntity.KIND_HUMAN)
                        return@withContext TargetedFaceScanResult(
                            box = detectedBox,
                            entityKind = PersonClusterEntity.KIND_HUMAN,
                            existingFaceId = existingFace?.faceId,
                            currentPersonId = existingFace?.personId,
                            embedding = embedding,
                            cropPath = cropPath ?: existingFace?.cropPath,
                            qualityScore = quality,
                            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                            foundByDetector = true,
                            rankedMatches = ranked,
                            statusLabel = if (existingFace != null) {
                                "Face rescanned in HD · Choose who this is"
                            } else {
                                "Face detected! Choose who this is"
                            }
                        )
                    }

                    // 2. Targeted Pet Detection (if user tapped a dog, cat, bunny, hamster/guinea pig, or pet parrot!)
                    val petProbs = objectEngine.classifyProbabilities(roiBitmap)
                    val petAnalysis = petProbs?.let { AnimalTaxonomy.analyze(it) }
                    val detectedPet = if (petProbs != null && petAnalysis != null) {
                        PetRecognitionEngine.detectDomesticPet(
                            probs = petProbs,
                            analysis = petAnalysis,
                            mlKitLabels = emptyList(),
                            isLocalizedCrop = true
                        )
                    } else null

                    if (detectedPet != null || preferPet) {
                        val resolvedSpecies = detectedPet?.species
                            ?: PetRecognitionEngine.PetSpecies.entries.firstOrNull { it.entityKind == existingPerson?.entityKind }
                            ?: PetRecognitionEngine.PetSpecies.DOG
                        val petBox = targetBox ?: PersonMemoryEngine.FaceBox(
                            left = (roiLeftPx.toFloat() / imgWf).coerceIn(0f, 1f),
                            top = (roiTopPx.toFloat() / imgHf).coerceIn(0f, 1f),
                            right = (roiRightPx.toFloat() / imgWf).coerceIn(0f, 1f),
                            bottom = (roiBottomPx.toFloat() / imgHf).coerceIn(0f, 1f)
                        )
                        val avatarSize = FaceEmbeddingEngine.AVATAR_SIZE_PX
                        val petAvatar = Bitmap.createScaledBitmap(roiBitmap, avatarSize, avatarSize, true)
                        val petCropPath: String?
                        val petEmbedding: FloatArray?
                        try {
                            val pixels = IntArray(avatarSize * avatarSize)
                            petAvatar.getPixels(pixels, 0, avatarSize, 0, 0, avatarSize, avatarSize)
                            val coatDesc = PetRecognitionEngine.computeCoatColorDescriptor(pixels, avatarSize, avatarSize)
                            val spatialDesc = PetRecognitionEngine.computeSpatialCoatDescriptor(pixels, avatarSize, avatarSize)
                            petCropPath = faceEngine.saveAvatarBitmap(
                                petAvatar,
                                "${item.id}_tappet_${UUID.randomUUID().toString().take(8)}"
                            )
                            petEmbedding = if (petProbs != null) {
                                PetRecognitionEngine.buildPetEmbedding(
                                    species = resolvedSpecies,
                                    probs = petProbs,
                                    coatDescriptor = coatDesc,
                                    spatialDescriptor = spatialDesc
                                )
                            } else {
                                existingFace?.embeddingBlob?.takeIf { it.isNotEmpty() }?.let {
                                    FaceClusteringEngine.decodeEmbedding(it)
                                }
                            }
                        } finally {
                            if (petAvatar !== roiBitmap) petAvatar.recycle()
                        }
                        val ranked = buildRankedMatches(petEmbedding, resolvedSpecies.entityKind)
                        return@withContext TargetedFaceScanResult(
                            box = petBox,
                            entityKind = resolvedSpecies.entityKind,
                            existingFaceId = existingFace?.faceId,
                            currentPersonId = existingFace?.personId,
                            embedding = petEmbedding,
                            cropPath = petCropPath ?: existingFace?.cropPath,
                            qualityScore = (detectedPet?.confidence ?: existingFace?.qualityScore ?: 0.55f).coerceIn(0.35f, 1f),
                            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                            foundByDetector = detectedPet != null,
                            rankedMatches = ranked,
                            statusLabel = "${resolvedSpecies.displayLabel} scanned · Choose pet"
                        )
                    }

                    // 3. Zero-failure manual fallback: face had extreme occlusion/sunglasses/profile,
                    //    so keep a crisp user-centered crop & let them link directly to anyone!
                    val fallbackBox = targetBox ?: run {
                        val halfSide = 0.08f
                        PersonMemoryEngine.FaceBox(
                            left = (centerNormX - halfSide).coerceIn(0f, 0.88f),
                            top = (centerNormY - halfSide).coerceIn(0f, 0.88f),
                            right = (centerNormX + halfSide).coerceIn(0.12f, 1f),
                            bottom = (centerNormY + halfSide).coerceIn(0.12f, 1f)
                        )
                    }
                    val existingEmb = existingFace?.embeddingBlob?.takeIf { it.isNotEmpty() }?.let {
                        FaceClusteringEngine.decodeEmbedding(it)
                    }
                    val fallbackCrop = faceEngine.extractAvatarPortraitCropFromNormalizedBox(
                        source = bitmap,
                        bboxLeft = fallbackBox.left,
                        bboxTop = fallbackBox.top,
                        bboxRight = fallbackBox.right,
                        bboxBottom = fallbackBox.bottom
                    )
                    val fallbackCropPath = if (fallbackCrop != null) {
                        try {
                            faceEngine.saveAvatarBitmap(
                                fallbackCrop,
                                "${item.id}_tapman_${UUID.randomUUID().toString().take(8)}"
                            )
                        } finally {
                            fallbackCrop.recycle()
                        }
                    } else null
                    val fallbackKind = existingPerson?.entityKind ?: PersonClusterEntity.KIND_HUMAN
                    val ranked = buildRankedMatches(existingEmb, fallbackKind)
                    TargetedFaceScanResult(
                        box = fallbackBox,
                        entityKind = fallbackKind,
                        existingFaceId = existingFace?.faceId,
                        currentPersonId = existingFace?.personId,
                        embedding = existingEmb,
                        cropPath = fallbackCropPath ?: existingFace?.cropPath,
                        qualityScore = existingFace?.qualityScore ?: 0.25f,
                        ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                        foundByDetector = false,
                        rankedMatches = ranked,
                        statusLabel = "Couldn't auto-lock landmarks · Link manually"
                    )
                } finally {
                    roiBitmap.recycle()
                }
            } finally {
                bitmap.recycle()
            }
        } finally {
            interactiveScanMutex.unlock()
        }
    }

    /**
     * Persists a user's interactive face/pet link from [TargetedFaceScanResult] to an existing or
     * brand-new person/pet cluster, updating centroids, multi-age prototypes, and durable anchors!
     */
    suspend fun linkScannedFaceToPerson(
        item: MediaItem,
        scanResult: TargetedFaceScanResult,
        targetPersonId: String?,
        newName: String = "",
        newEntityKind: String = scanResult.entityKind
    ): String? = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        val cleanName = newName.trim()
        var resolvedPersonId: String? = null

        database.withTransaction {
            val existingFace = scanResult.existingFaceId?.let { smartDao.getFaceById(it) }
            val oldPersonId = existingFace?.personId ?: scanResult.currentPersonId
            val oldPersonBefore = oldPersonId?.let { smartDao.getPersonById(it) }

            val normalizedKind = when (newEntityKind) {
                PersonClusterEntity.KIND_PET_DOG,
                PersonClusterEntity.KIND_PET_CAT,
                PersonClusterEntity.KIND_PET_RABBIT,
                PersonClusterEntity.KIND_PET_SMALL,
                PersonClusterEntity.KIND_PET_BIRD -> newEntityKind
                else -> PersonClusterEntity.KIND_HUMAN
            }

            val explicitTarget = targetPersonId?.let { smartDao.getPersonById(it) }
            val matchedByName = if (explicitTarget == null && cleanName.isNotEmpty()) {
                smartDao.getAllPersons().firstOrNull {
                    it.entityKind == normalizedKind && it.name.equals(cleanName, ignoreCase = true)
                }
            } else null

            val embeddingBytes = if (scanResult.foundByDetector && scanResult.embedding != null && scanResult.embedding.isNotEmpty()) {
                FaceClusteringEngine.encodeEmbedding(scanResult.embedding)
            } else if (existingFace != null && existingFace.embeddingBlob.isNotEmpty()) {
                existingFace.embeddingBlob
            } else {
                ByteArray(0)
            }

            val destPerson: PersonClusterEntity = explicitTarget ?: matchedByName ?: run {
                val createdId = "person_${UUID.randomUUID().toString().take(12)}"
                val created = PersonClusterEntity(
                    personId = createdId,
                    name = cleanName,
                    isHidden = false,
                    isFavorite = false,
                    coverFaceId = null,
                    coverPhotoId = item.id,
                    coverCropPath = scanResult.cropPath,
                    centroidBlob = embeddingBytes,
                    sampleCount = 1,
                    updatedAtEpochMs = now,
                    memoryId = null,
                    entityKind = normalizedKind,
                    ageBand = scanResult.ageBand.storageKey,
                    minPhotoEpochMs = item.createdTimeEpochMs.coerceAtLeast(0L),
                    maxPhotoEpochMs = item.createdTimeEpochMs.coerceAtLeast(0L),
                    prototypesBlob = ByteArray(0)
                )
                smartDao.upsertPerson(created)
                created
            }

            val destId = destPerson.personId
            val effectiveFaceId = existingFace?.faceId ?: "${item.id}_tap_${UUID.randomUUID().toString().take(8)}"
            val savedFace = DetectedFaceEntity(
                faceId = effectiveFaceId,
                itemId = item.id,
                personId = destId,
                embeddingBlob = embeddingBytes,
                bboxLeft = scanResult.box.left,
                bboxTop = scanResult.box.top,
                bboxRight = scanResult.box.right,
                bboxBottom = scanResult.box.bottom,
                qualityScore = scanResult.qualityScore,
                cropPath = scanResult.cropPath ?: existingFace?.cropPath ?: destPerson.coverCropPath,
                isExcludedByUser = false,
                detectedAtEpochMs = now,
                ageBand = if (destPerson.isPet) PersonClusterEntity.AGE_STANDARD else scanResult.ageBand.storageKey,
                photoEpochMs = item.createdTimeEpochMs.coerceAtLeast(0L)
            )
            smartDao.upsertFaces(listOf(savedFace))

            // If reassigned away from an old person, recalculate old cluster & persist exclusion anchor
            if (oldPersonId != null && oldPersonId != destId) {
                recalculateClusterAfterRemoval(oldPersonId)
                if (oldPersonBefore != null) {
                    val oldStillExists = smartDao.getPersonById(oldPersonId) != null
                    val oldMemId = oldPersonBefore.memoryId?.takeIf { it.isNotBlank() }
                        ?: if (oldStillExists) newMemoryId() else null
                    if (oldMemId != null) {
                        val existingOldMem = smartDao.getSavedPersonMemoryById(oldMemId)
                        val updatedOldMem = existingOldMem ?: SavedPersonMemoryEntity(
                            memoryId = oldMemId,
                            name = oldPersonBefore.name.trim(),
                            isFavorite = oldPersonBefore.isFavorite,
                            isHidden = oldPersonBefore.isHidden,
                            updatedAtEpochMs = now,
                            entityKind = oldPersonBefore.entityKind
                        )
                        smartDao.upsertSavedPersonMemory(updatedOldMem)
                        if (oldStillExists && oldPersonBefore.memoryId != oldMemId) {
                            smartDao.updatePersonMemoryId(oldPersonId, oldMemId, now)
                        }
                        val excl = savedFace.toSavedAnchor(oldMemId, oldPersonId, isUserAssigned = true, isExcluded = true, now = now)
                        mergeAnchorsForMemoryLocked(oldMemId, updatedOldMem, listOf(excl))
                    }
                }
            }

            recalculateClusterAfterRemoval(destId)

            // Persist durable user-assigned memory & anchor on destination cluster so rebuilds remember it
            val refreshedDest = smartDao.getPersonById(destId)
            if (refreshedDest != null) {
                val memId = refreshedDest.memoryId?.takeIf { it.isNotBlank() } ?: newMemoryId()
                val existingMem = smartDao.getSavedPersonMemoryById(memId)
                val updatedMem = SavedPersonMemoryEntity(
                    memoryId = memId,
                    name = refreshedDest.name.trim().ifBlank { existingMem?.name.orEmpty() },
                    isFavorite = refreshedDest.isFavorite || existingMem?.isFavorite == true,
                    isHidden = false,
                    isUserMerged = true,
                    coverItemId = existingMem?.coverItemId,
                    coverBboxLeft = existingMem?.coverBboxLeft,
                    coverBboxTop = existingMem?.coverBboxTop,
                    coverBboxRight = existingMem?.coverBboxRight,
                    coverBboxBottom = existingMem?.coverBboxBottom,
                    updatedAtEpochMs = now,
                    entityKind = refreshedDest.entityKind
                )
                smartDao.upsertSavedPersonMemory(updatedMem)
                if (refreshedDest.memoryId != memId || refreshedDest.isHidden) {
                    smartDao.upsertPerson(refreshedDest.copy(memoryId = memId, isHidden = false, updatedAtEpochMs = now))
                }
                val existingAnchors = smartDao.getAnchorsForMemory(memId).filterNot { anc ->
                    anc.isExcluded && anc.itemId == item.id && PersonMemoryEngine.isSameFaceLocation(
                        scanResult.box,
                        anc.toFaceBox(),
                        singleFaceInPhoto = false
                    )
                }
                val userAnchor = savedFace.toSavedAnchor(
                    memoryId = memId,
                    originGroupId = "interactive_tap_$effectiveFaceId",
                    isUserAssigned = true,
                    isExcluded = false,
                    now = now
                )
                val pruned = PersonMemoryEngine.pruneAndDeduplicateAnchors(
                    anchors = existingAnchors + userAnchor,
                    coverItemId = updatedMem.coverItemId,
                    coverBox = updatedMem.coverBoxOrNull()
                )
                smartDao.deleteAnchorsForMemory(memId)
                if (pruned.isNotEmpty()) {
                    smartDao.upsertSavedPersonAnchors(pruned)
                }
            }

            // Ensure photo_smart_index reflects at least this detection
            val existingIdx = smartDao.getSmartIndexForPhoto(item.id)
            val activeCount = smartDao.getFacesForPhotos(listOf(item.id)).count { !it.isExcludedByUser }
            smartDao.upsertSmartIndex(
                listOf(
                    (existingIdx ?: PhotoSmartIndexEntity(
                        itemId = item.id,
                        dateModifiedMs = item.createdTimeEpochMs,
                        faceCount = activeCount,
                        labelsCsv = "",
                        labelSearchTokens = "",
                        isDriveItem = !item.isLocal,
                        indexedAtEpochMs = now
                    )).copy(faceCount = activeCount, indexedAtEpochMs = now)
                )
            )
            resolvedPersonId = destId
        }
        resolvedPersonId
    }

    /**
     * Cleanly removes/excludes a single false-positive face/pet detection box from a photo,
     * recalculating its cluster and persisting a durable exclusion anchor.
     */
    suspend fun excludeSingleFaceDetection(faceId: String) = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        database.withTransaction {
            val face = smartDao.getFaceById(faceId) ?: return@withTransaction
            val oldPersonId = face.personId
            val oldPerson = oldPersonId?.let { smartDao.getPersonById(it) }
            smartDao.excludeFaceFromPerson(faceId)
            if (oldPersonId != null) {
                recalculateClusterAfterRemoval(oldPersonId)
                if (oldPerson != null) {
                    val stillExists = smartDao.getPersonById(oldPersonId) != null
                    val memId = oldPerson.memoryId?.takeIf { it.isNotBlank() }
                        ?: if (stillExists) newMemoryId() else null
                    if (memId != null) {
                        val existingMem = smartDao.getSavedPersonMemoryById(memId)
                        val updatedMem = existingMem ?: SavedPersonMemoryEntity(
                            memoryId = memId,
                            name = oldPerson.name.trim(),
                            isFavorite = oldPerson.isFavorite,
                            isHidden = oldPerson.isHidden,
                            updatedAtEpochMs = now,
                            entityKind = oldPerson.entityKind
                        )
                        smartDao.upsertSavedPersonMemory(updatedMem)
                        if (stillExists && oldPerson.memoryId != memId) {
                            smartDao.updatePersonMemoryId(oldPersonId, memId, now)
                        }
                        val excl = face.toSavedAnchor(memId, oldPersonId, isUserAssigned = true, isExcluded = true, now = now)
                        mergeAnchorsForMemoryLocked(memId, updatedMem, listOf(excl))
                    }
                }
            }
        }
    }

    private suspend fun recalculateClusterAfterRemoval(personId: String) {
        val person = smartDao.getPersonById(personId) ?: return
        val remaining = smartDao.getFacesForPerson(personId)
        if (remaining.isEmpty()) {
            smartDao.deletePersons(listOf(personId))
            return
        }
        val resolvedAgeEnum = if (person.isPet) {
            FaceClusteringEngine.FaceAgeBand.STANDARD
        } else {
            resolveMajorityAgeBand(remaining)
        }
        val rebuiltPrototypes = FaceClusteringEngine.buildPrototypeBankFromFaces(
            remaining.map { f ->
                FaceClusteringEngine.FacePrototypeSeed(
                    embedding = FaceClusteringEngine.decodeEmbedding(f.embeddingBlob),
                    ageBand = if (person.isPet) FaceClusteringEngine.FaceAgeBand.STANDARD else FaceClusteringEngine.FaceAgeBand.fromStorageKey(f.ageBand),
                    photoEpochMs = f.photoEpochMs,
                    qualityScore = f.qualityScore
                )
            }
        )
        val primaryBandRemaining = if (person.isPet) {
            remaining
        } else {
            remaining.filter { FaceClusteringEngine.FaceAgeBand.fromStorageKey(it.ageBand) == resolvedAgeEnum }
                .ifEmpty { remaining }
        }
        val centroid = FaceClusteringEngine.averageNormalizedEmbeddings(
            primaryBandRemaining.map { FaceClusteringEngine.decodeEmbedding(it.embeddingBlob) }
        )
        val cover = remaining.firstOrNull { it.faceId == person.coverFaceId }
            ?: primaryBandRemaining.maxByOrNull { it.qualityScore }
            ?: remaining.maxByOrNull { it.qualityScore }
        val (minEpoch, maxEpoch) = resolvePhotoEpochSpan(remaining, 0L, 0L)
        smartDao.upsertPerson(
            person.copy(
                coverFaceId = cover?.faceId,
                coverPhotoId = cover?.itemId,
                coverCropPath = cover?.cropPath,
                centroidBlob = if (centroid.isNotEmpty()) {
                    FaceClusteringEngine.encodeEmbedding(centroid)
                } else {
                    person.centroidBlob
                },
                sampleCount = remaining.size,
                updatedAtEpochMs = System.currentTimeMillis(),
                ageBand = resolvedAgeEnum.storageKey,
                minPhotoEpochMs = minEpoch,
                maxPhotoEpochMs = maxEpoch,
                prototypesBlob = FaceClusteringEngine.encodePrototypes(rebuiltPrototypes)
            )
        )
    }

    /**
     * Immediately purges any cached faces, avatar crop JPEGs, and object labels belonging to
     * locked or hidden folders so private vault albums leave zero trace in the AI index.
     */
    suspend fun purgeBlockedItemsFromCache(precomputedBlockedIds: Set<String>? = null) =
        withContext(Dispatchers.IO) {
            val blocked = precomputedBlockedIds ?: computeBlockedFolderIdsFromDb()
            if (blocked.isEmpty()) return@withContext

            val blockedItemIds = HashSet<String>()
            // 1. Blocked Drive media items
            for (entity in driveItemDao.getAllNonTrashedMediaSync()) {
                if (entity.parentId in blocked) {
                    blockedItemIds.add(entity.id)
                }
            }
            // 2. Blocked local media items
            if (localMediaRepository.hasMediaPermission()) {
                for (local in localMediaRepository.getCachedAllMedia()) {
                    if (local.parentId in blocked || HiddenLockedFolderManager.isHiddenFileUri(local.localContentUri)) {
                        blockedItemIds.add(local.id)
                    }
                }
            }
            if (blockedItemIds.isEmpty()) return@withContext

            val affectedPersonIds = HashSet<String>()
            val now = System.currentTimeMillis()
            for (chunk in blockedItemIds.chunked(400)) {
                val faces = smartDao.getFacesForPhotos(chunk)
                for (f in faces) {
                    faceEngine.deleteCropFile(f.cropPath)
                    f.personId?.let { affectedPersonIds.add(it) }
                }
                database.withTransaction {
                    smartDao.deleteFacesForPhotos(chunk)
                    smartDao.deleteSmartIndexForPhotos(chunk)
                    smartDao.deleteAnchorsForItems(chunk)
                    smartDao.clearSavedCoverForItems(chunk, now)
                }
            }
            if (affectedPersonIds.isNotEmpty()) {
                database.withTransaction {
                    for (pid in affectedPersonIds) {
                        recalculateClusterAfterRemoval(pid)
                    }
                }
            }
        }

    /**
     * Computes locked + hidden folder IDs directly from Room AND expands all nested Google Drive
     * descendant folders, guaranteeing locked subtrees are skipped even in background WorkManager runs.
     */
    private suspend fun computeBlockedFolderIdsFromDb(): Set<String> {
        val baseBlocked = (extrasDao.getAllLockedAlbumIds() + extrasDao.getAllHiddenAlbumIds()).toSet()
        if (baseBlocked.isEmpty()) return emptySet()

        val allDriveFolders = driveItemDao.getAllFoldersLightSync()
        if (allDriveFolders.isEmpty()) return baseBlocked

        val parentById = HashMap<String, String?>(allDriveFolders.size)
        for (f in allDriveFolders) parentById[f.id] = f.parentId

        val expanded = HashSet<String>(baseBlocked)
        for (folderId in parentById.keys) {
            if (folderId in expanded) continue
            var cursor = parentById[folderId]
            var depth = 0
            while (cursor != null && depth < 32) {
                if (cursor in baseBlocked) {
                    expanded.add(folderId)
                    break
                }
                cursor = parentById[cursor]
                depth++
            }
        }
        return expanded
    }

    // ── Image Decoding (Local MediaStore + Google Drive Thumbnail) ──

    private suspend fun decodeScanBitmap(item: MediaItem): Bitmap? {
        if (item.isLocal) {
            val uriStr = item.localContentUri ?: return null
            val uri = Uri.parse(uriStr)
            return if (item.isVideo) {
                decodeLocalVideoKeyframe(uri)
            } else {
                decodeLocalBitmapScaled(uri, MAX_SCAN_DIMENSION_PX)
            }
        }
        // Google Drive item: prefer offline pinned photo, otherwise fetch crisp =s1024 Wi-Fi / =s768 metered
        // scan thumbnail so smaller faces in group photos stay sharp and detect cleanly!
        if (!item.isVideo) {
            val offlinePath = offlineMediaManager.getOfflineFilePath(item.id)
            if (!offlinePath.isNullOrBlank()) {
                val f = File(offlinePath)
                if (f.exists()) return decodeFileScaled(f, MAX_SCAN_DIMENSION_PX)
            }
        }
        if (!networkMonitor.isOnline()) return null
        val isUnmeteredWifi = networkMonitor.networkState.value.isUnmeteredWifi
        val initialThumbUrl = DriveConstants.buildScanThumbnailUrl(
            thumbnailLink = item.thumbnailLink,
            fileId = item.id,
            isUnmeteredWifi = isUnmeteredWifi,
            isVideo = item.isVideo,
            sizeBytes = item.sizeBytes
        )

        if (initialThumbUrl != null) {
            fetchDriveScanBitmap(initialThumbUrl, skipAuth = false)?.let { return it }
            if (DriveThumbnailFetcher.isGoogleUserContentUrl(initialThumbUrl)) {
                fetchDriveScanBitmap(initialThumbUrl, skipAuth = true)?.let { return it }
            }
        }

        // Self-heal expired Drive thumbnailLink during multi-hour background scans
        val refreshedLink = runCatching {
            driveApi.getFile(fileId = item.id, fields = "id,thumbnailLink")
                .thumbnailLink?.takeIf { it.isNotBlank() }
        }.getOrNull()
        if (!refreshedLink.isNullOrBlank()) {
            runCatching { driveItemDao.updateThumbnailLink(item.id, refreshedLink) }
            val freshUrl = DriveConstants.buildScanThumbnailUrl(
                thumbnailLink = refreshedLink,
                fileId = item.id,
                isUnmeteredWifi = isUnmeteredWifi,
                isVideo = item.isVideo,
                sizeBytes = item.sizeBytes
            )
            if (freshUrl != null) {
                fetchDriveScanBitmap(freshUrl, skipAuth = false)?.let { return it }
                if (DriveThumbnailFetcher.isGoogleUserContentUrl(freshUrl)) {
                    fetchDriveScanBitmap(freshUrl, skipAuth = true)?.let { return it }
                }
            }
        }
        return null
    }

    /**
     * Decodes a higher-resolution (`1920px`) working bitmap ONLY for local/offline still group
     * photos whose Pass 1 faces are tiny/crowded, returning null if the source photo is already at
     * or below [minRequiredWidth] or unavailable locally.
     */
    private fun decodeGroupHiResBitmap(item: MediaItem, minRequiredWidth: Int): Bitmap? {
        val candidate = if (item.isLocal) {
            val uriStr = item.localContentUri ?: return null
            decodeLocalBitmapScaled(Uri.parse(uriStr), GROUP_HI_RES_SCAN_DIMENSION_PX)
        } else {
            val offlinePath = offlineMediaManager.getOfflineFilePath(item.id) ?: return null
            val f = File(offlinePath)
            if (!f.exists()) return null
            decodeFileScaled(f, GROUP_HI_RES_SCAN_DIMENSION_PX)
        } ?: return null
        if (candidate.width < minRequiredWidth) {
            candidate.recycle()
            return null
        }
        return candidate
    }

    private fun fetchDriveScanBitmap(url: String, skipAuth: Boolean): Bitmap? = runCatching {
        val reqBuilder = Request.Builder().url(url).get()
        if (skipAuth) {
            reqBuilder.header(DriveAuthInterceptor.HEADER_SKIP_AUTH, "1")
        }
        okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
            if (!resp.isSuccessful) return@use null
            val body = resp.body ?: return@use null
            val contentType = body.contentType()?.toString()?.lowercase(Locale.US).orEmpty()
            if (DriveThumbnailFetcher.isNonImageContentType(contentType)) return@use null
            val bytes = body.bytes()
            if (bytes.size < 32 || DriveThumbnailFetcher.looksLikeHtml(bytes)) return@use null
            decodeBytesScaled(bytes)
        }
    }.getOrNull()

    private suspend fun purgeItemIdsFromCache(itemIds: List<String>) {
        if (itemIds.isEmpty()) return
        val existingFaces = itemIds.chunked(400).flatMap { chunk -> smartDao.getFacesForPhotos(chunk) }
        val affectedPersonIds = existingFaces.mapNotNullTo(HashSet()) { it.personId }
        database.withTransaction {
            itemIds.chunked(400).forEach { chunk ->
                smartDao.deleteFacesForPhotos(chunk)
                smartDao.deleteSmartIndexForPhotos(chunk)
            }
        }
        existingFaces.forEach { faceEngine.deleteCropFile(it.cropPath) }
        val now = System.currentTimeMillis()
        for (pid in affectedPersonIds) {
            val remaining = smartDao.getFacesForPerson(pid)
            if (remaining.isEmpty()) {
                smartDao.deletePersons(listOf(pid))
            } else {
                val person = smartDao.getPersonById(pid) ?: continue
                val cover = remaining.firstOrNull { it.faceId == person.coverFaceId }
                    ?: remaining.maxByOrNull { it.qualityScore }
                smartDao.upsertPerson(
                    person.copy(
                        sampleCount = remaining.size,
                        coverFaceId = cover?.faceId,
                        coverPhotoId = cover?.itemId,
                        coverCropPath = cover?.cropPath,
                        updatedAtEpochMs = now
                    )
                )
            }
        }
    }

    private fun buildActiveScanStatusText(
        isLocalItem: Boolean,
        runningInBackground: Boolean,
        requireWifi: Boolean
    ): String = when {
        runningInBackground && requireWifi -> "Scanning on Wi-Fi · safe to lock screen"
        runningInBackground -> "Scanning in background · safe to lock screen"
        isLocalItem -> "Scanning local photos…"
        else -> "Scanning Google Drive photos…"
    }

    /**
     * Scans additional evenly-spaced keyframes (frames 1..3) of a local video so people & pets who
     * enter mid-video or turn toward the camera after the opening thumbnail are still recognized!
     * Deduplicates against [alreadyAssignedPersonIds] so each person/pet is linked once per video.
     */
    private fun scanAdditionalVideoFrames(
        item: MediaItem,
        now: Long,
        clusters: LinkedHashMap<String, MutableClusterState>,
        dirtyClusterIds: LinkedHashSet<String>,
        savedMemoryLookup: SavedMemoryLookup,
        skipYoungChildren: Boolean,
        photoCity: String?,
        alreadyAssignedPersonIds: Set<String>
    ): List<DetectedFaceEntity> {
        val uriStr = item.localContentUri ?: return emptyList()
        val extraFrames = decodeLocalVideoExtraKeyframes(Uri.parse(uriStr))
        if (extraFrames.isEmpty()) return emptyList()

        val seenIds = HashSet<String>(alreadyAssignedPersonIds)
        val collected = ArrayList<DetectedFaceEntity>()
        try {
            for ((frameIdx, frameBmp) in extraFrames.withIndex()) {
                val frameSuffix = "_v${frameIdx + 1}"
                val inputImage = InputImage.fromBitmap(frameBmp, 0)
                val mlFaces = runCatching {
                    Tasks.await(faceDetector.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                }.getOrDefault(emptyList())
                val rawMlLabels = runCatching {
                    Tasks.await(imageLabeler.process(inputImage), ML_TIMEOUT_SEC, TimeUnit.SECONDS)
                        .map { it.text to it.confidence }
                }.getOrDefault(emptyList())
                val wholeProbs = objectEngine.classifyProbabilities(frameBmp)
                val wholeAnimal = wholeProbs?.let { AnimalTaxonomy.analyze(it) }

                val frameHumans = if (mlFaces.isNotEmpty()) {
                    val cands = mlFaces.map { FaceEmbeddingEngine.DetectedFaceCandidate.fromMlKitFace(it) }
                    processPhotoFaces(
                        bitmap = frameBmp,
                        item = item,
                        candidates = cands,
                        isGroupScene = cands.size >= 2,
                        now = now,
                        clusters = clusters,
                        dirtyClusterIds = dirtyClusterIds,
                        wholePhotoAnimal = wholeAnimal,
                        wholePhotoMlLabels = rawMlLabels,
                        savedMemoryLookup = savedMemoryLookup,
                        skipYoungChildren = skipYoungChildren,
                        photoCity = photoCity,
                        frameSuffix = frameSuffix,
                        alreadyAssignedPersonIds = seenIds
                    )
                } else {
                    emptyList()
                }
                for (f in frameHumans) {
                    f.personId?.let { seenIds.add(it) }
                    collected.add(f)
                }

                val humanBoxes = frameHumans.map {
                    PersonMemoryEngine.FaceBox(it.bboxLeft, it.bboxTop, it.bboxRight, it.bboxBottom)
                }
                val ownerAdults = seenIds.filterTo(HashSet()) { pid ->
                    val st = clusters[pid]
                    st != null && !st.entity.isPet && !st.resolvedAgeBand().isYouth
                }
                val framePets = processDomesticPets(
                    bitmap = frameBmp,
                    item = item,
                    wholeProbs = wholeProbs,
                    wholeAnimal = wholeAnimal,
                    rawMlLabels = rawMlLabels,
                    now = now,
                    clusters = clusters,
                    dirtyClusterIds = dirtyClusterIds,
                    savedMemoryLookup = savedMemoryLookup,
                    humanFaceBoxes = humanBoxes,
                    coOccurringAdultIds = ownerAdults,
                    photoCity = photoCity,
                    frameSuffix = frameSuffix,
                    alreadyAssignedPersonIds = seenIds
                )
                for (p in framePets) {
                    p.personId?.let { seenIds.add(it) }
                    collected.add(p)
                }
            }
        } finally {
            for (bmp in extraFrames) {
                runCatching { bmp.recycle() }
            }
        }
        return collected
    }

    /**
     * Extracts up to 3 additional mid/late keyframes from a local video using a single
     * [MediaMetadataRetriever] session (skipping the opening frame already decoded as frame 0).
     */
    private fun decodeLocalVideoExtraKeyframes(uri: Uri): List<Bitmap> = runCatching {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            val allTimesUs = FaceClusteringEngine.computeVideoSampleTimesUs(durationMs)
            if (allTimesUs.size <= 1) return@runCatching emptyList()
            val out = ArrayList<Bitmap>(allTimesUs.size - 1)
            for (timeUs in allTimesUs.drop(1)) {
                val frame = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                    retriever.getScaledFrameAtTime(
                        timeUs,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                        720,
                        720
                    )
                } else {
                    retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                }
                if (frame != null) out.add(frame)
            }
            out
        } finally {
            runCatching { retriever.release() }
        }
    }.getOrDefault(emptyList())

    private fun decodeLocalVideoKeyframe(uri: Uri): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                context.contentResolver.loadThumbnail(uri, Size(960, 960), null)
            }.getOrNull()?.let { return@runCatching it }
        }
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                retriever.getScaledFrameAtTime(
                    500_000L,
                    MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                    960,
                    960
                ) ?: retriever.getScaledFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC, 960, 960)
            } else {
                retriever.getFrameAtTime(500_000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    ?: retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
            }
        } finally {
            runCatching { retriever.release() }
        }
    }.getOrNull()

    private fun decodeLocalBitmapScaled(uri: Uri, maxDimPx: Int = MAX_SCAN_DIMENSION_PX): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val src = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.memorySizePolicy = ImageDecoder.MEMORY_POLICY_DEFAULT
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val maxDim = maxOf(info.size.width, info.size.height)
                if (maxDim > maxDimPx) {
                    val scale = maxDimPx.toFloat() / maxDim
                    decoder.setTargetSize(
                        (info.size.width * scale).toInt().coerceAtLeast(1),
                        (info.size.height * scale).toInt().coerceAtLeast(1)
                    )
                }
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxDimPx)
            val raw = context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
            } ?: return@runCatching null
            val degrees = runCatching {
                context.contentResolver.openInputStream(uri)?.use { ExifInterface(it).rotationDegrees } ?: 0
            }.getOrDefault(0)
            if (degrees != 0) {
                val m = Matrix().apply { postRotate(degrees.toFloat()) }
                val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
                if (rotated !== raw) raw.recycle()
                rotated
            } else {
                raw
            }
        }
    }.getOrNull()

    private fun decodeFileScaled(file: File, maxDimPx: Int = MAX_SCAN_DIMENSION_PX): Bitmap? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val src = ImageDecoder.createSource(file)
            ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.memorySizePolicy = ImageDecoder.MEMORY_POLICY_DEFAULT
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val maxDim = maxOf(info.size.width, info.size.height)
                if (maxDim > maxDimPx) {
                    val scale = maxDimPx.toFloat() / maxDim
                    decoder.setTargetSize(
                        (info.size.width * scale).toInt().coerceAtLeast(1),
                        (info.size.height * scale).toInt().coerceAtLeast(1)
                    )
                }
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.absolutePath, bounds)
            val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxDimPx)
            BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
        }
    }.getOrNull()

    private fun decodeBytesScaled(bytes: ByteArray, maxDimPx: Int = MAX_SCAN_DIMENSION_PX): Bitmap? = runCatching {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxDimPx)
        BitmapFactory.decodeByteArray(
            bytes,
            0,
            bytes.size,
            BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
        )
    }.getOrNull()

    private fun computeInSampleSize(w: Int, h: Int, maxDim: Int): Int {
        var sample = 1
        var curMax = maxOf(w, h)
        while (curMax / 2 >= maxDim) {
            sample *= 2
            curMax /= 2
        }
        return sample
    }

    private fun scanPriority(item: MediaItem): Int {
        val path = (item.storagePath ?: item.relativePath).orEmpty()
        return when {
            !item.isVideo && path.contains("camera", ignoreCase = true) -> 0
            !item.isVideo && !item.isLocal -> 1 // Connected Google Drive photos right up front!
            !item.isVideo && path.contains("screenshot", ignoreCase = true) -> 3
            !item.isVideo -> 2
            else -> 4 // Scan video keyframes cleanly right after still photos
        }
    }

    private fun isModelDownloadingException(err: Throwable?): Boolean {
        var cur: Throwable? = err
        while (cur != null) {
            if (cur is MlKitException && cur.errorCode == MlKitException.UNAVAILABLE) return true
            val msg = cur.message.orEmpty()
            if (msg.contains("Waiting for the", ignoreCase = true) ||
                msg.contains("model to be downloaded", ignoreCase = true) ||
                msg.contains("module to be downloaded", ignoreCase = true) ||
                msg.contains("optional module", ignoreCase = true)
            ) return true
            cur = cur.cause
        }
        return false
    }

    /**
     * One-time lightweight upgrade replacing legacy rotated face avatars (which could show black
     * corner wedges) with clean unrotated, strictly in-bounds face-centered circular crops using
     * the normalized face boxes already saved in Room. Preserves all person names, favorites,
     * hidden states, merges, and MobileFaceNet embeddings.
     */
    private suspend fun migrateLegacyRotatedAvatarsIfNeeded(allEligible: List<MediaItem>) {
        if (metaPrefs.getInt(KEY_AVATAR_CROP_VERSION, 1) >= CURRENT_AVATAR_CROP_VERSION) return
        val persons = smartDao.getAllPersons()
        val allFaces = smartDao.getAllActiveFacesSync()
        if (persons.isEmpty() && allFaces.isEmpty()) {
            metaPrefs.edit().putInt(KEY_AVATAR_CROP_VERSION, CURRENT_AVATAR_CROP_VERSION).apply()
            return
        }

        val itemsById = allEligible.associateBy { it.id }
        val coverFaceIds = persons.mapNotNull { it.coverFaceId }.toSet()
        val personsByCoverFaceId = persons.groupBy { it.coverFaceId }
        val personsByCoverPath = persons.groupBy { it.coverCropPath }

        val legacyFaces = allFaces.filter { face ->
            val path = face.cropPath
            path.isNullOrBlank() || !path.endsWith("_v2.jpg")
        }
        if (legacyFaces.isEmpty()) {
            metaPrefs.edit().putInt(KEY_AVATAR_CROP_VERSION, CURRENT_AVATAR_CROP_VERSION).apply()
            return
        }

        // Group by photo so multi-person photos only decode once; process person covers first!
        val groupedByPhoto = legacyFaces.groupBy { it.itemId }
        val orderedPhotoIds = groupedByPhoto.keys.sortedBy { itemId ->
            val hasCover = groupedByPhoto[itemId].orEmpty().any { it.faceId in coverFaceIds }
            if (hasCover) 0 else 1
        }

        var anyCoverDeferred = false
        val now = System.currentTimeMillis()
        for (itemId in orderedPhotoIds) {
            val facesInPhoto = groupedByPhoto[itemId].orEmpty()
            val item = itemsById[itemId] ?: continue
            val bitmap = decodeScanBitmap(item)
            if (bitmap == null) {
                if (facesInPhoto.any { it.faceId in coverFaceIds }) {
                    anyCoverDeferred = true
                }
                continue
            }
            try {
                for (face in facesInPhoto) {
                    val crop = faceEngine.extractAvatarPortraitCropFromNormalizedBox(
                        source = bitmap,
                        bboxLeft = face.bboxLeft,
                        bboxTop = face.bboxTop,
                        bboxRight = face.bboxRight,
                        bboxBottom = face.bboxBottom
                    ) ?: continue
                    val newPath = try {
                        faceEngine.saveAvatarBitmap(crop, "${face.faceId}_v2")
                    } finally {
                        crop.recycle()
                    } ?: continue

                    smartDao.updateFaceCropPath(face.faceId, newPath)
                    val matchingPersons = buildSet {
                        personsByCoverFaceId[face.faceId]?.forEach { add(it.personId) }
                        if (!face.cropPath.isNullOrBlank()) {
                            personsByCoverPath[face.cropPath]?.forEach { add(it.personId) }
                        }
                    }
                    for (pid in matchingPersons) {
                        smartDao.updatePersonCoverCropPath(pid, newPath, now)
                    }
                    if (!face.cropPath.isNullOrBlank() && face.cropPath != newPath) {
                        faceEngine.deleteCropFile(face.cropPath)
                    }
                }
            } finally {
                bitmap.recycle()
            }
        }

        if (!anyCoverDeferred) {
            metaPrefs.edit().putInt(KEY_AVATAR_CROP_VERSION, CURRENT_AVATAR_CROP_VERSION).apply()
        }
    }

    private data class SavedMemoryLookup(
        val memoriesById: Map<String, SavedPersonMemoryEntity>,
        val anchorsByItemId: Map<String, List<SavedPersonAnchorEntity>>
    ) {
        companion object {
            val EMPTY = SavedMemoryLookup(emptyMap(), emptyMap())
        }
    }

    private suspend fun loadCityByItemIdMap(): Map<String, String> = runCatching {
        val rows = extrasDao.getAllCachedLocations()
        if (rows.isEmpty()) return@runCatching emptyMap()
        val map = HashMap<String, String>(rows.size)
        for (loc in rows) {
            if (loc.hasLocation && loc.city.isNotBlank()) {
                map[loc.itemId] = loc.city
            }
        }
        map
    }.getOrDefault(emptyMap())

    private suspend fun loadInMemoryClustersWithContext(): LinkedHashMap<String, MutableClusterState> {
        val persons = smartDao.getAllPersons()
        val clusters = LinkedHashMap<String, MutableClusterState>(persons.size * 2)
        for (entity in persons) {
            clusters[entity.personId] = MutableClusterState.fromEntity(entity)
        }
        if (clusters.size >= 2) {
            val lightFaces = smartDao.getAllActiveLightFacesSync()
            val companionsByPerson = computeCompanionAdultCountsByPersonId(persons, lightFaces)
            for ((pid, companions) in companionsByPerson) {
                clusters[pid]?.companionAdultCounts?.putAll(companions)
            }
        }
        return clusters
    }

    private data class MutableClusterState(
        var entity: PersonClusterEntity,
        var centroid: FloatArray,
        var prototypes: List<FaceClusteringEngine.FacePrototype> = emptyList(),
        var bestCoverQuality: Float = 0.5f,
        var standardCount: Int = 0,
        var childCount: Int = 0,
        var infantCount: Int = 0,
        val companionAdultCounts: HashMap<String, Int> = HashMap(),
        val recentMoments: ArrayDeque<FaceClusteringEngine.RecentPhotoMoment> = ArrayDeque(16)
    ) {
        fun recordAgeBand(band: FaceClusteringEngine.FaceAgeBand) {
            when (band) {
                FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER -> infantCount++
                FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD -> childCount++
                FaceClusteringEngine.FaceAgeBand.STANDARD -> standardCount++
            }
        }

        fun recordCompanionAdult(adultPersonId: String) {
            companionAdultCounts[adultPersonId] = (companionAdultCounts[adultPersonId] ?: 0) + 1
        }

        fun recordMoment(moment: FaceClusteringEngine.RecentPhotoMoment) {
            if (moment.epochMs <= 0L) return
            if (recentMoments.size >= 16) recentMoments.removeFirst()
            recentMoments.addLast(moment)
        }

        fun resolvedAgeBand(): FaceClusteringEngine.FaceAgeBand {
            val total = standardCount + childCount + infantCount
            if (total <= 0) return FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand)
            return when {
                infantCount * 2 > total -> FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER
                (infantCount + childCount) * 2 > total -> FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
                else -> FaceClusteringEngine.FaceAgeBand.STANDARD
            }
        }

        fun toClusterCandidate(): FaceClusteringEngine.ClusterCandidate =
            FaceClusteringEngine.ClusterCandidate(
                personId = entity.personId,
                centroid = centroid,
                sampleCount = entity.sampleCount,
                isNamed = entity.name.isNotBlank(),
                memoryId = entity.memoryId,
                entityKind = entity.entityKind,
                ageBand = resolvedAgeBand(),
                minPhotoEpochMs = entity.minPhotoEpochMs,
                maxPhotoEpochMs = entity.maxPhotoEpochMs,
                prototypes = prototypes,
                companionAdultCounts = companionAdultCounts,
                recentMoments = recentMoments.toList()
            )

        companion object {
            fun fromEntity(
                entity: PersonClusterEntity,
                bestCoverQuality: Float = 0.5f
            ): MutableClusterState {
                val count = entity.sampleCount.coerceAtLeast(1)
                val band = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand)
                val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
                val decodedProtos = if (entity.prototypesBlob.isNotEmpty()) {
                    FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
                } else {
                    emptyList()
                }
                val effectiveProtos = if (decodedProtos.isNotEmpty() || centroid.isEmpty()) {
                    decodedProtos
                } else {
                    listOf(
                        FaceClusteringEngine.FacePrototype(
                            embedding = centroid,
                            ageBand = band,
                            minEpochMs = entity.minPhotoEpochMs,
                            maxEpochMs = entity.maxPhotoEpochMs,
                            sampleCount = count
                        )
                    )
                }
                return MutableClusterState(
                    entity = entity,
                    centroid = centroid,
                    prototypes = effectiveProtos,
                    bestCoverQuality = bestCoverQuality,
                    standardCount = if (band == FaceClusteringEngine.FaceAgeBand.STANDARD) count else 0,
                    childCount = if (band == FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD) count else 0,
                    infantCount = if (band == FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER) count else 0
                )
            }
        }
    }

    private fun mergeMinEpoch(existingMin: Long, photoEpochMs: Long): Long = when {
        photoEpochMs <= 0L -> existingMin
        existingMin <= 0L -> photoEpochMs
        else -> minOf(existingMin, photoEpochMs)
    }

    private fun mergeMaxEpoch(existingMax: Long, photoEpochMs: Long): Long = when {
        photoEpochMs <= 0L -> existingMax
        existingMax <= 0L -> photoEpochMs
        else -> maxOf(existingMax, photoEpochMs)
    }

    private fun resolveMajorityAgeBand(faces: List<DetectedFaceEntity>): FaceClusteringEngine.FaceAgeBand {
        if (faces.isEmpty()) return FaceClusteringEngine.FaceAgeBand.STANDARD
        var infant = 0
        var child = 0
        var standard = 0
        for (f in faces) {
            when (FaceClusteringEngine.FaceAgeBand.fromStorageKey(f.ageBand)) {
                FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER -> infant++
                FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD -> child++
                FaceClusteringEngine.FaceAgeBand.STANDARD -> standard++
            }
        }
        val total = infant + child + standard
        return when {
            infant * 2 > total -> FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER
            (infant + child) * 2 > total -> FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD
            else -> FaceClusteringEngine.FaceAgeBand.STANDARD
        }
    }

    private fun resolvePhotoEpochSpan(
        faces: List<DetectedFaceEntity>,
        fallbackMin: Long,
        fallbackMax: Long
    ): Pair<Long, Long> {
        var minE = Long.MAX_VALUE
        var maxE = Long.MIN_VALUE
        for (f in faces) {
            if (f.photoEpochMs > 0L) {
                if (f.photoEpochMs < minE) minE = f.photoEpochMs
                if (f.photoEpochMs > maxE) maxE = f.photoEpochMs
            }
        }
        return if (minE != Long.MAX_VALUE && maxE != Long.MIN_VALUE) {
            minE to maxE
        } else {
            fallbackMin to fallbackMax
        }
    }

    companion object {
        private const val PREFS_NAME = "lumina_smart_ai_meta"
        private const val KEY_AI_INDEX_VERSION = "smart_ai_index_version"
        private const val KEY_AVATAR_CROP_VERSION = "smart_avatar_crop_version"
        private const val KEY_PERSON_MEMORY_MIGRATED = "smart_person_memory_migrated_v"
        private const val KEY_PET_GROUPING_VERSION = "smart_pet_grouping_version"
        private const val KEY_INANIMATE_PRUNE_VERSION = "smart_inanimate_prune_version"
        private const val KEY_REJECTED_MERGE_PAIRS = "rejected_merge_pairs"
        private const val KEY_PRESERVED_PROFILES = "preserved_person_profiles_json"
        private const val CURRENT_AI_INDEX_VERSION = 5
        private const val CURRENT_AVATAR_CROP_VERSION = 2
        private const val CURRENT_PERSON_MEMORY_VERSION = 1
        private const val CURRENT_PET_GROUPING_VERSION = 2
        private const val CURRENT_INANIMATE_PRUNE_VERSION = 1

        private fun isPetFaceId(faceId: String): Boolean = faceId.contains("_pet")

        /** High-precision ML Kit portrait cues specific to humans (excludes eye/nose/mouth shared with animals). */
        private val MLKIT_STRONG_HUMAN_PORTRAIT_LABELS: Set<String> = setOf(
            "person", "human", "face", "head", "skin", "flesh", "neck", "jaw", "lip", "ear",
            "smile", "forehead", "cheek", "chin", "beard", "mustache",
            "eyebrow", "eyelash", "hair", "hairstyle", "selfie", "portrait",
            "man", "woman", "boy", "girl", "child", "baby", "adult", "youth", "people",
            "glasses", "sunglasses", "eyewear"
        )
        private val SHADOW_LIFT_GAMMA_LUT: IntArray = IntArray(256) { v ->
            (Math.pow(v / 255.0, 0.56) * 255.0).toInt().coerceIn(0, 255)
        }
        private val WHOLE_PHOTO_GROUP_SCENE_LABELS: Set<String> = setOf(
            "people", "crowd", "team", "group", "family", "wedding", "party",
            "graduation", "audience", "community", "gathering", "reunion"
        )
        private val WHOLE_PHOTO_HUMAN_OR_GROUP_LABELS: Set<String> = WHOLE_PHOTO_GROUP_SCENE_LABELS + setOf(
            "person", "human", "smile", "selfie", "portrait", "child", "baby", "toddler", "man", "woman"
        )
        private const val MAX_SCAN_DIMENSION_PX = 1280
        private const val GROUP_HI_RES_SCAN_DIMENSION_PX = 1920
        private const val ML_TIMEOUT_SEC = 10L
        private const val BATCH_WRITE_SIZE = 20
        private const val BLOCKED_REFRESH_INTERVAL = 30
        private const val PERIODIC_CONSOLIDATE_INTERVAL = 400
        private const val ORPHAN_PRUNE_THRESHOLD = 100

        /**
         * Returns ONLY newly added or modified items compared to the persisted `(itemId -> stamp)`
         * map in Room, so 30,000+ already-scanned photos are skipped in milliseconds.
         */
        internal fun filterUnindexedItems(
            eligible: List<MediaItem>,
            existingStamps: Map<String, Long>
        ): List<MediaItem> = eligible.filter { item ->
            val prev = existingStamps[item.id]
            prev == null || prev != item.createdTimeEpochMs
        }

        internal fun shouldStopScanForWifi(
            requireWifiThroughout: Boolean,
            isUnmeteredWifi: Boolean
        ): Boolean = requireWifiThroughout && !isUnmeteredWifi

        /**
         * Builds a map `personId -> (adultCompanionPersonId -> sharedPhotoCount)` from active face
         * rows so youth clustering, age-bridge suggestions, and the "Link baby / earlier photos"
         * sheet know which parents / family members regularly appear with each child!
         */
        fun computeCompanionAdultCountsByPersonId(
            persons: List<PersonClusterEntity>,
            faces: List<LightFaceRow>
        ): Map<String, Map<String, Int>> {
            if (persons.size < 2 || faces.isEmpty()) return emptyMap()
            val adultHumanIds = HashSet<String>(persons.size)
            for (p in persons) {
                if (!p.isPet && !p.isInfantOrToddler && !p.isYoungChild) {
                    adultHumanIds.add(p.personId)
                }
            }
            if (adultHumanIds.isEmpty()) return emptyMap()

            val personsByPhoto = HashMap<String, MutableSet<String>>(faces.size / 2 + 1)
            for (f in faces) {
                val pid = f.personId ?: continue
                personsByPhoto.getOrPut(f.itemId) { HashSet(4) }.add(pid)
            }

            val result = HashMap<String, HashMap<String, Int>>(persons.size)
            for ((_, photoPids) in personsByPhoto) {
                if (photoPids.size < 2) continue
                val adultsInPhoto = photoPids.filter { it in adultHumanIds }
                if (adultsInPhoto.isEmpty()) continue
                for (pid in photoPids) {
                    val counts = result.getOrPut(pid) { HashMap() }
                    for (adultId in adultsInPhoto) {
                        if (adultId != pid) {
                            counts[adultId] = (counts[adultId] ?: 0) + 1
                        }
                    }
                }
            }
            return result
        }
    }
}
