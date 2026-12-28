package com.luminagallery.drive.ui.screens.search

import android.content.Context
import android.net.Uri
import androidx.compose.runtime.Immutable
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.luminagallery.drive.AppContainer
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.local.dao.LightFaceRow
import com.luminagallery.drive.data.local.entity.MediaAnnotationEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoLocationEntity
import com.luminagallery.drive.data.local.entity.PhotoOcrEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.repository.GalleryExtrasRepository
import com.luminagallery.drive.data.repository.GalleryRepository
import com.luminagallery.drive.data.repository.OcrIndexProgress
import com.luminagallery.drive.data.repository.OcrIndexerManager
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary.SearchTerm
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SmartIndexProgress
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartObjectChip
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartSceneCategoryChip
import com.luminagallery.drive.data.repository.sync.SmartScanScheduler
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.usecase.ExportMediaUseCase
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

enum class DateFilterPreset(val label: String) {
    ANY("Any time"),
    LAST_7_DAYS("7 days"),
    LAST_30_DAYS("30 days"),
    THIS_YEAR("This year"),
    CUSTOM("Date range")
}

@Immutable
data class SearchUiState(
    val query: String = "",
    val selectedMediaType: MediaType? = null,
    val datePreset: DateFilterPreset = DateFilterPreset.ANY,
    val customFromEpochMs: Long? = null,
    val customToEpochMs: Long? = null,
    val pickerStartUtcMs: Long? = null,
    val pickerEndUtcMs: Long? = null,
    val customRangeLabel: String? = null,
    val resolvedFromEpochMs: Long? = null,
    val resolvedToEpochMs: Long? = null,
    val results: List<MediaItem> = emptyList(),
    val recentSearches: List<String> = emptyList(),
    val suggestedCities: List<String> = emptyList(),
    val suggestedTags: List<String> = emptyList(),
    val suggestedPeople: List<PersonSummary> = emptyList(),
    val selectedPeople: List<PersonSummary> = emptyList(),
    val companionPeople: List<PersonSummary> = emptyList(),
    val suggestedObjects: List<SmartObjectChip> = emptyList(),
    val smartScenes: List<SmartSceneCategoryChip> = emptyList(),
    val similarAnchorItem: MediaItem? = null,
    val isComputingSimilar: Boolean = false,
    val onlyWithText: Boolean = false,
    val ocrProgress: OcrIndexProgress = OcrIndexProgress(),
    val smartProgress: SmartIndexProgress = SmartIndexProgress(),
    val isSemanticSearchReady: Boolean = false,
    val semanticMatchCount: Int = 0,
    val gridColumns: Int = 3,
    val isUnmeteredWifi: Boolean = true,
    val selectedIds: Set<String> = emptySet(),
    val isExporting: Boolean = false,
    val exportProgressText: String? = null,
    val infoItem: MediaItem? = null,
    val infoFolderPath: String = "Google Drive",
    val pendingShareUris: List<Uri>? = null,
    val snackbarMessage: String? = null
) {
    val isSelectionMode: Boolean get() = selectedIds.isNotEmpty()
    val hasActiveFilters: Boolean
        get() = selectedMediaType != null || datePreset != DateFilterPreset.ANY || onlyWithText
    val activeFilterCount: Int
        get() = (if (selectedMediaType != null) 1 else 0) +
            (if (datePreset != DateFilterPreset.ANY) 1 else 0) +
            (if (onlyWithText) 1 else 0)
    val hasActiveSearch: Boolean
        get() = query.isNotBlank() || selectedPeople.isNotEmpty() || similarAnchorItem != null || hasActiveFilters
}

private data class SearchQueryParams(
    val query: String,
    val mediaType: MediaType?,
    val fromEpochMs: Long?,
    val toEpochMs: Long?,
    val onlyWithText: Boolean = false,
    val selectedPersonIds: Set<String> = emptySet(),
    val similarAnchorId: String? = null
)

class SearchViewModel(
    private val appContext: Context,
    private val repository: GalleryRepository,
    private val localMediaRepository: LocalMediaRepository,
    private val extrasRepository: GalleryExtrasRepository,
    private val ocrIndexerManager: OcrIndexerManager,
    private val smartRecognitionManager: SmartRecognitionManager,
    private val preferencesManager: PreferencesManager,
    private val exportMediaUseCase: ExportMediaUseCase,
    private val networkMonitor: NetworkMonitor,
    initialQuery: String = "",
    initialSimilarToItemId: String? = null
) : ViewModel() {

    private val queryFlow = MutableStateFlow(initialQuery)
    private val mediaTypeFlow = MutableStateFlow<MediaType?>(null)
    private val onlyWithTextFlow = MutableStateFlow(false)
    private val selectedPersonIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val similarAnchorIdFlow = MutableStateFlow(initialSimilarToItemId?.takeIf { it.isNotBlank() })
    private val similarAnchorBlobFlow = MutableStateFlow<Pair<String, ByteArray>?>(null)
    private val isComputingSimilarFlow = MutableStateFlow(false)
    private val datePresetFlow = MutableStateFlow(DateFilterPreset.ANY)
    private val customRangeFlow = MutableStateFlow(CustomRangeState())
    private val localCameraVersionFlow = MutableStateFlow(0)

    init {
        if (!initialSimilarToItemId.isNullOrBlank()) {
            resolveSimilarAnchorEmbedding(initialSimilarToItemId)
        }
        viewModelScope.launch(Dispatchers.IO) {
            // Defer background scanning briefly so opening Search renders at 120fps on Frame 0
            delay(650L)
            if (!smartRecognitionManager.isScanPausedByUser) {
                launch {
                    smartRecognitionManager.syncSmartIndex(maxNewItemsPerRun = 100, includeDrive = true)
                }
            }
            val cachedLocal = localMediaRepository.getCachedAllMedia()
            if (cachedLocal.isNotEmpty()) {
                ocrIndexerManager.syncOcrIndex(cachedLocal, maxNewItemsPerRun = 120)
                // Lazily populate in-memory EXIF camera/lens index for local photos so camera search works
                var newlyIndexed = 0
                for (item in cachedLocal) {
                    if (item.isVideo || localCameraMetaCache.containsKey(item.id)) continue
                    if (newlyIndexed >= 400) break
                    val (exif, _) = localMediaRepository.readLocalExifAndPath(item)
                    val summary = listOfNotNull(
                        exif.cameraMake,
                        exif.cameraModel,
                        exif.lens
                    ).joinToString(" ").trim()
                    localCameraMetaCache[item.id] = summary
                    newlyIndexed++
                    if (newlyIndexed % 60 == 0) {
                        localCameraVersionFlow.update { it + 1 }
                    }
                }
                if (newlyIndexed > 0) {
                    localCameraVersionFlow.update { it + 1 }
                }
            }
        }
    }

    private val selectedIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val isExportingFlow = MutableStateFlow(false)
    private val exportProgressFlow = MutableStateFlow<String?>(null)
    private val infoSheetFlow = MutableStateFlow<Pair<MediaItem, String>?>(null)
    private val pendingShareFlow = MutableStateFlow<List<Uri>?>(null)
    private val snackbarFlow = MutableStateFlow<String?>(null)

    private val filterParamsFlow = combine(
        queryFlow.debounce { q -> if (q.isBlank()) 0L else 60L },
        mediaTypeFlow,
        datePresetFlow,
        customRangeFlow,
        combine(onlyWithTextFlow, selectedPersonIdsFlow, similarAnchorIdFlow) { onlyText, personIds, simId ->
            Triple(onlyText, personIds, simId)
        }
    ) { query, type, preset, custom, (onlyText, personIds, simId) ->
        val (from, to) = resolveDateRange(preset, custom.localFromMs, custom.localToMs)
        SearchQueryParams(query, type, from, to, onlyText, personIds, simId)
    }

    // Combined offline index excluding locked & hidden albums (and Drive descendants)
    // O(N) two-pointer merge of already-sorted local + Drive lists instead of O(N log N) full sort!
    private val allSearchableMediaFlow = combine(
        localMediaRepository.observeAllLocalMedia(),
        repository.searchMedia("", null, null, null),
        extrasRepository.excludedAlbumIdsFlow
    ) { local, drive, excludedIds ->
        val blockedIds = repository.expandBlockedFolderIds(excludedIds)
        GalleryRepository.mergeSortedMediaDesc(local, drive, blockedIds)
    }.flowOn(Dispatchers.Default)

    private val peopleFilterPrefsFlow = preferencesManager.preferencesFlow
        .map { it.skipYoungChildrenInPeople to it.enabledPetSpecies }
        .distinctUntilChanged()

    private val smartAiEnrichmentFlow = combine(
        smartRecognitionManager.allPersonsFlow,
        smartRecognitionManager.allActiveLightFacesFlow,
        smartRecognitionManager.smartIndexMapFlow,
        peopleFilterPrefsFlow
    ) { persons, faces, smartMap, (skipYoungChildren, enabledPetSpecies) ->
        val validBlobs = HashMap<String, ByteArray>(smartMap.size)
        for ((itemId, entry) in smartMap) {
            val blob = entry.semanticEmbeddingBlob
            if (SemanticEmbeddingCodec.isValidEmbeddingDim(blob.size)) {
                validBlobs[itemId] = blob
            }
        }
        SmartAiEnrichment(
            persons = persons,
            faces = faces,
            smartIndexByItem = smartMap,
            semanticBlobsByItem = validBlobs,
            skipYoungChildren = skipYoungChildren,
            enabledPetSpecies = enabledPetSpecies
        )
    }.flowOn(Dispatchers.Default)

    private val enrichmentFlow = combine(
        extrasRepository.cachedLocationsMapFlow,
        extrasRepository.mediaAnnotationsFlow,
        extrasRepository.ocrTextMapFlow,
        preferencesManager.recentSearchesFlow,
        smartAiEnrichmentFlow
    ) { locs, annotations, ocrMap, recents, smartAi ->
        SearchEnrichment(
            locationsByItem = locs,
            annotationsByItem = annotations,
            ocrByItem = ocrMap,
            recentSearches = recents,
            persons = smartAi.persons,
            faces = smartAi.faces,
            smartIndexByItem = smartAi.smartIndexByItem,
            semanticBlobsByItem = smartAi.semanticBlobsByItem,
            skipYoungChildren = smartAi.skipYoungChildren,
            enabledPetSpecies = smartAi.enabledPetSpecies
        )
    }.flowOn(Dispatchers.Default)

    private val searchResultsFlow = combine(
        filterParamsFlow,
        allSearchableMediaFlow,
        enrichmentFlow,
        localCameraVersionFlow,
        combine(similarAnchorBlobFlow, isComputingSimilarFlow) { blob, busy -> blob to busy }
    ) { params, allMedia, enrich, _, (similarBlobPair, isComputingSimilar) ->
        val visibleIds = allMedia.mapTo(HashSet(allMedia.size)) { it.id }
        val nonRawVisibleIds = allMedia.asSequence()
            .filterNot { it.isRaw }
            .mapTo(HashSet(allMedia.size)) { it.id }

        // Build privacy-filtered People summaries & photo -> person names map from ONLY visible non-RAW photos
        val facesByPerson = HashMap<String, MutableList<LightFaceRow>>()
        val personNamesByPhoto = HashMap<String, MutableList<String>>()
        val personById = enrich.persons.associateBy { it.personId }

        for (face in enrich.faces) {
            if (face.itemId !in nonRawVisibleIds) continue
            val pid = face.personId ?: continue
            val person = personById[pid] ?: continue
            if (person.isHidden) continue
            facesByPerson.getOrPut(pid) { mutableListOf() }.add(face)
            if (person.name.isNotBlank()) {
                personNamesByPhoto.getOrPut(face.itemId) { mutableListOf() }.add(person.name)
            }
            if (person.isPet) {
                val speciesLabel = PetRecognitionEngine.PetSpecies.labelForEntityKind(person.entityKind)
                if (speciesLabel.isNotBlank()) {
                    personNamesByPhoto.getOrPut(face.itemId) { mutableListOf() }.add(speciesLabel)
                }
            }
        }

        val visiblePeople = enrich.persons.mapNotNull { person ->
            if (person.isHidden) return@mapNotNull null
            val isNamed = person.name.isNotBlank()
            if (enrich.skipYoungChildren && person.isInfantOrToddler && !isNamed && !person.isFavorite) {
                return@mapNotNull null
            }
            if (person.isPet && person.entityKind !in enrich.enabledPetSpecies && !isNamed && !person.isFavorite) {
                return@mapNotNull null
            }
            val pFaces = facesByPerson[person.personId] ?: return@mapNotNull null
            if (pFaces.isEmpty()) return@mapNotNull null
            val photoIds = pFaces.mapTo(LinkedHashSet(pFaces.size)) { it.itemId }
            if (!PetRecognitionEngine.shouldDisplayCluster(
                    entityKind = person.entityKind,
                    photoCount = photoIds.size,
                    isNamed = isNamed,
                    isFavorite = person.isFavorite
                )
            ) {
                return@mapNotNull null
            }
            val safeCover = pFaces.firstOrNull {
                it.faceId == person.coverFaceId && !it.cropPath.isNullOrBlank()
            } ?: pFaces.maxByOrNull { it.qualityScore }
            PersonSummary(
                personId = person.personId,
                name = person.name,
                isHidden = person.isHidden,
                isFavorite = person.isFavorite,
                coverCropPath = safeCover?.cropPath ?: person.coverCropPath?.takeIf { person.coverPhotoId in visibleIds },
                coverPhotoId = safeCover?.itemId ?: person.coverPhotoId?.takeIf { it in visibleIds },
                photoCount = photoIds.size,
                photoIds = photoIds,
                entityKind = person.entityKind
            )
        }.sortedWith(
            compareByDescending<PersonSummary> { it.isFavorite }
                .thenBy { if (it.isNamed) 0 else 1 }
                .thenByDescending { it.photoCount }
                .thenBy { it.name.lowercase(Locale.US) }
        )

        val selectedPeopleList = params.selectedPersonIds.mapNotNull { selId ->
            visiblePeople.firstOrNull { it.personId == selId }
        }
        // If any selected person was merged/deleted/hidden, do NOT silently widen to the whole gallery!
        val selectedIntersectionPhotoIds: Set<String>? = when {
            params.selectedPersonIds.isEmpty() -> null
            selectedPeopleList.size < params.selectedPersonIds.size -> emptySet()
            else -> {
                var acc: Set<String> = selectedPeopleList.first().photoIds
                for (idx in 1 until selectedPeopleList.size) {
                    acc = acc.intersect(selectedPeopleList[idx].photoIds)
                }
                acc
            }
        }
        val companionPeople = if (selectedIntersectionPhotoIds != null && selectedIntersectionPhotoIds.isNotEmpty()) {
            visiblePeople.mapNotNull { candidate ->
                if (candidate.personId in params.selectedPersonIds) return@mapNotNull null
                val shared = candidate.photoIds.intersect(selectedIntersectionPhotoIds)
                if (shared.isEmpty()) null else candidate.copy(photoCount = shared.size, photoIds = shared)
            }.sortedByDescending { it.photoCount }.take(10)
        } else {
            emptyList()
        }

        // Top detected Objects & Scenes chips across unlocked local + Google Drive photos
        val objectCounts = HashMap<String, Int>()
        for ((itemId, entry) in enrich.smartIndexByItem) {
            if (itemId !in visibleIds || entry.labelsCsv.isBlank()) continue
            for (rawLabel in entry.labelsCsv.split(",")) {
                val label = rawLabel.trim()
                if (label.isNotEmpty()) {
                    objectCounts[label] = (objectCounts[label] ?: 0) + 1
                }
            }
        }
        val topObjects = objectCounts.entries
            .sortedByDescending { it.value }
            .take(12)
            .map { (label, count) ->
                SmartObjectChip(
                    label = label,
                    count = count,
                    category = SmartObjectVocabulary.categoryForLabel(label)
                )
            }

        // Only suggest cities and tags belonging to visible (unlocked, non-hidden) media!
        val topCities = enrich.locationsByItem.entries
            .asSequence()
            .filter { it.key in visibleIds }
            .map { it.value.city }
            .filter { it.isNotBlank() && !it.contains("°") && !it.startsWith("Location") }
            .groupingBy { it }
            .eachCount()
            .entries
            .sortedByDescending { it.value }
            .take(8)
            .map { it.key }

        val topTags = enrich.annotationsByItem.entries
            .asSequence()
            .filter { it.key in visibleIds }
            .flatMap { it.value.tagsCsv.split(",").asSequence() }
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .groupingBy { it }
            .eachCount()
            .entries
            .sortedByDescending { it.value }
            .take(10)
            .map { it.key }

        val tokens = params.query.trim()
            .split(Regex("\\s+"))
            .map { it.removePrefix("#").trim() }
            .filter { it.isNotEmpty() }

        val structuralCandidates = allMedia.filter { item ->
            if (selectedIntersectionPhotoIds != null && item.id !in selectedIntersectionPhotoIds) return@filter false
            if (params.mediaType != null && item.mediaType != params.mediaType) return@filter false
            if (params.fromEpochMs != null && item.createdTimeEpochMs < params.fromEpochMs) return@filter false
            if (params.toEpochMs != null && item.createdTimeEpochMs > params.toEpochMs) return@filter false
            val ocr = enrich.ocrByItem[item.id]
            if (params.onlyWithText && (ocr == null || !ocr.hasText)) return@filter false
            true
        }

        val visibleSemanticBlobs = if (visibleIds.size == enrich.semanticBlobsByItem.size &&
            enrich.semanticBlobsByItem.keys.all { it in visibleIds }
        ) {
            enrich.semanticBlobsByItem
        } else {
            HashMap<String, ByteArray>(enrich.semanticBlobsByItem.size).apply {
                for ((itemId, blob) in enrich.semanticBlobsByItem) {
                    if (itemId in visibleIds) put(itemId, blob)
                }
            }
        }
        val hasSemanticEmbeddings = smartRecognitionManager.isSemanticSearchAvailable &&
            visibleSemanticBlobs.isNotEmpty()
        val smartScenes = if (hasSemanticEmbeddings && params.query.isBlank() && params.similarAnchorId == null) {
            smartRecognitionManager.computeSmartSceneCategories(
                photoBlobs = visibleSemanticBlobs,
                minCount = 2,
                maxCategories = 8
            )
        } else {
            emptyList()
        }
        val similarAnchorItem = params.similarAnchorId?.let { anchorId ->
            allMedia.firstOrNull { it.id == anchorId }
        }
        var semanticMatchCount = 0

        val filtered = if (params.similarAnchorId != null) {
            val anchorBlob = enrich.smartIndexByItem[params.similarAnchorId]?.semanticEmbeddingBlob
                ?.takeIf { SemanticEmbeddingCodec.isValidEmbeddingDim(it.size) }
                ?: similarBlobPair?.takeIf { it.first == params.similarAnchorId }?.second
            if (anchorBlob != null && visibleSemanticBlobs.isNotEmpty()) {
                val allowedBlobs = HashMap<String, ByteArray>(structuralCandidates.size)
                val itemById = HashMap<String, MediaItem>(structuralCandidates.size)
                for (item in structuralCandidates) {
                    itemById[item.id] = item
                    visibleSemanticBlobs[item.id]?.let { allowedBlobs[item.id] = it }
                }
                val ranked = SemanticEmbeddingCodec.rankSimilarPhotos(
                    anchorBlob = anchorBlob,
                    photoBlobs = allowedBlobs,
                    excludeItemId = params.similarAnchorId,
                    minScore = 0.66f,
                    maxResults = 90
                )
                semanticMatchCount = ranked.size
                ranked.keys.mapNotNull { itemById[it] }
            } else {
                emptyList()
            }
        } else if (tokens.isEmpty()) {
            structuralCandidates
        } else {
            val rawQuery = params.query.trim()
            val namedTargets = visiblePeople.mapNotNull { p ->
                val cleanName = p.name.trim()
                if (cleanName.length >= 2) SemanticEmbeddingCodec.NamedSearchTarget(p.personId, cleanName) else null
            }
            val parsed = SemanticEmbeddingCodec.parsePersonAndSceneQuery(rawQuery, namedTargets)
            val hasParsedScope = parsed.matchedPersonIds.isNotEmpty() ||
                parsed.excludedPersonIds.isNotEmpty() ||
                parsed.excludePeople ||
                parsed.yearFilter != null ||
                parsed.negatedSceneTerms.isNotEmpty()

            val scopedCandidates = if (hasParsedScope) {
                val parsedPersonPhotoIds: Set<String>? = if (parsed.matchedPersonIdGroups.isNotEmpty()) {
                    var acc: Set<String>? = null
                    for (group in parsed.matchedPersonIdGroups) {
                        val groupPhotos = HashSet<String>()
                        for (pid in group) {
                            visiblePeople.firstOrNull { it.personId == pid }?.photoIds?.let(groupPhotos::addAll)
                        }
                        acc = if (acc == null) groupPhotos else acc.intersect(groupPhotos)
                    }
                    acc.orEmpty()
                } else null
                val excludedPersonPhotoIds: Set<String> = if (parsed.excludedPersonIds.isNotEmpty()) {
                    val acc = HashSet<String>()
                    for (pid in parsed.excludedPersonIds) {
                        visiblePeople.firstOrNull { it.personId == pid }?.photoIds?.let(acc::addAll)
                    }
                    acc
                } else emptySet()
                val cal = if (parsed.yearFilter != null) java.util.Calendar.getInstance() else null
                structuralCandidates.filter { item ->
                    if (parsedPersonPhotoIds != null && item.id !in parsedPersonPhotoIds) return@filter false
                    if (excludedPersonPhotoIds.isNotEmpty() && item.id in excludedPersonPhotoIds) return@filter false
                    if (parsed.excludePeople) {
                        val fc = enrich.smartIndexByItem[item.id]?.faceCount ?: 0
                        if (fc > 0) return@filter false
                    }
                    if (parsed.yearFilter != null && cal != null) {
                        if (item.createdTimeEpochMs <= 0L) return@filter false
                        cal.timeInMillis = item.createdTimeEpochMs
                        if (cal.get(java.util.Calendar.YEAR) != parsed.yearFilter) return@filter false
                    }
                    true
                }
            } else {
                structuralCandidates
            }

            val negTermVecs: List<Pair<String, FloatArray>> = if (hasSemanticEmbeddings && parsed.negatedSceneTerms.isNotEmpty()) {
                parsed.negatedSceneTerms.mapNotNull { term ->
                    smartRecognitionManager.encodeSemanticQuery(term)?.let { term to it }
                }
            } else {
                emptyList()
            }
            val excludedTerms = parsed.negatedSceneTerms.map { SearchTerm(it) }
            val negationFilteredCandidates = if (parsed.negatedSceneTerms.isNotEmpty()) {
                scopedCandidates.filter { item ->
                    val loc = enrich.locationsByItem[item.id]
                    val ann = enrich.annotationsByItem[item.id]
                    val ocr = enrich.ocrByItem[item.id]
                    val smart = enrich.smartIndexByItem[item.id]
                    val peopleNames = personNamesByPhoto[item.id]
                    val localCameraSummary = localCameraMetaCache[item.id]
                    for (negTerm in excludedTerms) {
                        if (scoreTokenLexical(
                                item, loc, ann, ocr, smart, peopleNames, localCameraSummary, negTerm
                            ).first > 0f
                        ) {
                            return@filter false
                        }
                    }
                    val blob = smart?.semanticEmbeddingBlob
                    if (blob != null && negTermVecs.isNotEmpty()) {
                        for ((negTerm, nv) in negTermVecs) {
                            if (blob.size == nv.size) {
                                val visThresh = SemanticEmbeddingCodec.minimumMatchScore(negTerm, embeddingDim = nv.size)
                                if (SemanticEmbeddingCodec.scoreQueryAgainstInt8(nv, blob) >= visThresh) {
                                    return@filter false
                                }
                            }
                        }
                    }
                    true
                }
            } else {
                scopedCandidates
            }

            val sceneQuery = parsed.remainingSceneQuery
            val effectiveTokens = if (hasParsedScope) {
                sceneQuery.split(Regex("\\s+")).map { it.removePrefix("#").trim() }.filter { it.isNotEmpty() }
            } else {
                tokens
            }

            if (hasParsedScope && effectiveTokens.isEmpty()) {
                // Pure "Alex", "Alex and Lisa", "Alex 2024", or "Alex without beach" -> exact scoped results!
                negationFilteredCandidates
            } else {
                val terms = effectiveTokens.map { SearchTerm(it) }
                val lexicalScored = ArrayList<Pair<MediaItem, Float>>(64)
                val exactStructuralIds = HashSet<String>(64)
                val allTokenMatches = ArrayList<MediaItem>(64)
                for (item in negationFilteredCandidates) {
                    val loc = enrich.locationsByItem[item.id]
                    val ann = enrich.annotationsByItem[item.id]
                    val ocr = enrich.ocrByItem[item.id]
                    val smart = enrich.smartIndexByItem[item.id]
                    val peopleNames = personNamesByPhoto[item.id]
                    val localCameraSummary = localCameraMetaCache[item.id]
                    if (effectiveTokens.isEmpty()) continue
                    var matchedCount = 0
                    var structuralCount = 0
                    var scoreSum = 0f
                    for (token in terms) {
                        val (w, isStructural) = scoreTokenLexical(
                            item, loc, ann, ocr, smart, peopleNames, localCameraSummary, token
                        )
                        if (w > 0f) {
                            matchedCount++
                            if (isStructural) structuralCount++
                            scoreSum += w
                        }
                    }
                    if (matchedCount == effectiveTokens.size) {
                        allTokenMatches.add(item)
                        lexicalScored.add(item to (scoreSum * 1.5f))
                        if (structuralCount == effectiveTokens.size) {
                            exactStructuralIds.add(item.id)
                        }
                    } else if (matchedCount > 0 && hasSemanticEmbeddings && effectiveTokens.size >= 2) {
                        // Partial-token lexical signal for multi-word hybrid queries ("red car paris")!
                        lexicalScored.add(item to scoreSum)
                    }
                }
                val semanticQueryText = if (hasParsedScope) sceneQuery else rawQuery
                if (hasSemanticEmbeddings && semanticQueryText.length >= 2 && negationFilteredCandidates.isNotEmpty()) {
                    val queryVec = smartRecognitionManager.encodeSemanticQuery(semanticQueryText)
                    if (queryVec != null) {
                        val blobsById = HashMap<String, ByteArray>(negationFilteredCandidates.size)
                        for (item in negationFilteredCandidates) {
                            val blob = enrich.smartIndexByItem[item.id]?.semanticEmbeddingBlob
                            if (blob != null && blob.size == queryVec.size) {
                                blobsById[item.id] = blob
                            }
                        }
                        val negVecs = negTermVecs.map { it.second }
                        val conjParts = SemanticEmbeddingCodec.splitConjunctionQuery(semanticQueryText)
                        val conjVecs = if (conjParts.size >= 2) {
                            conjParts.mapNotNull { part -> smartRecognitionManager.encodeSemanticQuery(part) }
                        } else {
                            emptyList()
                        }
                        // Compute hubness against full library embeddings so person-scoped queries never thrash cache!
                        val hubness = smartRecognitionManager.getSemanticHubnessBaselines(visibleSemanticBlobs)
                        val semanticRanked = SemanticEmbeddingCodec.rankMatches(
                            queryNorm = queryVec,
                            photoBlobs = blobsById,
                            rawQuery = semanticQueryText,
                            hubnessBaselines = hubness,
                            negativeQueryVecs = negVecs,
                            conjunctionQueryVecs = conjVecs
                        )
                        if (semanticRanked.isNotEmpty()) {
                            val visualIds = semanticRanked.keys.toList()
                            val itemById = negationFilteredCandidates.associateBy { it.id }
                            // Only include partial-token lexical hits if they also qualified visually!
                            val visualSet = semanticRanked.keys
                            val allTokenSet = allTokenMatches.mapTo(HashSet(allTokenMatches.size * 2)) { it.id }
                            val qualifiedLexicalIds = lexicalScored
                                .filter { (it.first.id in allTokenSet) || (it.first.id in visualSet) }
                                .sortedByDescending { it.second }
                                .map { it.first.id }
                            val fusedIds = SemanticEmbeddingCodec.fuseWeightedRrf(
                                lexicalRankedIds = qualifiedLexicalIds,
                                visualRankedIds = visualIds,
                                exactStructuralIds = exactStructuralIds
                            )
                            semanticMatchCount = visualIds.count { it !in allTokenSet }
                            fusedIds.mapNotNull { itemById[it] }
                        } else {
                            allTokenMatches
                        }
                    } else {
                        allTokenMatches
                    }
                } else {
                    allTokenMatches
                }
            }
        }
        val searchStripPeople = visiblePeople
            .filter { it.isNamed || it.isFavorite || it.photoCount >= 2 }
            .ifEmpty { visiblePeople }
            .take(14)

        SearchComputedResult(
            results = filtered,
            recentSearches = enrich.recentSearches,
            topCities = topCities,
            topTags = topTags,
            suggestedPeople = searchStripPeople,
            selectedPeople = selectedPeopleList,
            companionPeople = companionPeople,
            suggestedObjects = topObjects,
            smartScenes = smartScenes,
            similarAnchorItem = similarAnchorItem,
            isComputingSimilar = isComputingSimilar,
            isSemanticSearchReady = hasSemanticEmbeddings,
            semanticMatchCount = semanticMatchCount
        )
    }.flowOn(Dispatchers.Default)

    private val queryControlsFlow = combine(
        queryFlow,
        mediaTypeFlow,
        datePresetFlow,
        customRangeFlow,
        onlyWithTextFlow
    ) { query, type, preset, custom, onlyText ->
        SearchControls(query, type, preset, custom, onlyText)
    }

    private val interactionFlow = combine(
        selectedIdsFlow,
        isExportingFlow,
        exportProgressFlow,
        infoSheetFlow,
        combine(pendingShareFlow, snackbarFlow) { share, snack -> share to snack }
    ) { selected, exporting, progress, info, (share, snack) ->
        SearchInteraction(selected, exporting, progress, info, share, snack)
    }

    // Emit only on indexing start/stop transitions rather than every single scanned photo tick so
    // background library scans never force full-screen Search recompositions on every photo.
    private val liveProgressFlow = combine(
        ocrIndexerManager.progress.map { it.isIndexing }.distinctUntilChanged(),
        smartRecognitionManager.progress.map { it.isIndexing }.distinctUntilChanged()
    ) { ocrIndexing, smartIndexing ->
        OcrIndexProgress(isIndexing = ocrIndexing) to SmartIndexProgress(isIndexing = smartIndexing)
    }

    val uiState: StateFlow<SearchUiState> = combine(
        queryControlsFlow,
        searchResultsFlow,
        combine(preferencesManager.preferencesFlow, networkMonitor.networkState) { p, n -> p to n },
        liveProgressFlow,
        interactionFlow
    ) { controls, computed, (prefs, net), (ocrProg, smartProg), interaction ->
        val (resolvedFrom, resolvedTo) = resolveDateRange(
            controls.preset,
            controls.custom.localFromMs,
            controls.custom.localToMs
        )
        SearchUiState(
            query = controls.query,
            selectedMediaType = controls.mediaType,
            datePreset = controls.preset,
            customFromEpochMs = controls.custom.localFromMs,
            customToEpochMs = controls.custom.localToMs,
            pickerStartUtcMs = controls.custom.pickerStartUtcMs,
            pickerEndUtcMs = controls.custom.pickerEndUtcMs,
            customRangeLabel = controls.custom.label,
            resolvedFromEpochMs = resolvedFrom,
            resolvedToEpochMs = resolvedTo,
            results = computed.results,
            recentSearches = computed.recentSearches,
            suggestedCities = computed.topCities,
            suggestedTags = computed.topTags,
            suggestedPeople = computed.suggestedPeople,
            selectedPeople = computed.selectedPeople,
            companionPeople = computed.companionPeople,
            suggestedObjects = computed.suggestedObjects,
            smartScenes = computed.smartScenes,
            similarAnchorItem = computed.similarAnchorItem,
            isComputingSimilar = computed.isComputingSimilar,
            onlyWithText = controls.onlyWithText,
            ocrProgress = ocrProg,
            smartProgress = smartProg,
            isSemanticSearchReady = computed.isSemanticSearchReady,
            semanticMatchCount = computed.semanticMatchCount,
            gridColumns = prefs.gridColumns,
            isUnmeteredWifi = net.isUnmeteredWifi || !prefs.wifiOnlyHighRes,
            selectedIds = interaction.selectedIds,
            isExporting = interaction.isExporting,
            exportProgressText = interaction.exportProgressText,
            infoItem = interaction.info?.first,
            infoFolderPath = interaction.info?.second ?: "Google Drive",
            pendingShareUris = interaction.pendingShareUris,
            snackbarMessage = interaction.snackbarMessage
        )
    }.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = buildInstantInitialState(initialQuery)
    )

    private fun buildInstantInitialState(initialQuery: String): SearchUiState {
        val prefs = preferencesManager.latestPreferences
        val net = networkMonitor.networkState.value
        val blockedIds = repository.expandBlockedFolderIds(
            extrasRepository.latestLockedAlbumIds + extrasRepository.latestHiddenAlbumIds
        )
        val local = localMediaRepository.getCachedAllMedia()
        val drive = repository.getCachedAllMedia()
        val allVisible = GalleryRepository.mergeSortedMediaDesc(local, drive, blockedIds)
        val visibleIds = allVisible.mapTo(HashSet(allVisible.size)) { it.id }
        val nonRawVisibleIds = allVisible.asSequence()
            .filterNot { it.isRaw }
            .mapTo(HashSet(allVisible.size)) { it.id }

        val visiblePeople = smartRecognitionManager.computeVisiblePersonsSync(nonRawVisibleIds, includeHidden = false)
        val searchStripPeople = visiblePeople
            .filter { it.isNamed || it.isFavorite || it.photoCount >= 2 }
            .ifEmpty { visiblePeople }
            .take(14)

        val smartMap = smartRecognitionManager.getCachedSmartIndexMap()
        val objectCounts = HashMap<String, Int>()
        for ((itemId, entry) in smartMap) {
            if (itemId !in visibleIds || entry.labelsCsv.isBlank()) continue
            for (rawLabel in entry.labelsCsv.split(",")) {
                val label = rawLabel.trim()
                if (label.isNotEmpty()) objectCounts[label] = (objectCounts[label] ?: 0) + 1
            }
        }
        val topObjects = objectCounts.entries
            .sortedByDescending { it.value }
            .take(12)
            .map { (label, count) ->
                SmartObjectChip(label, count, SmartObjectVocabulary.categoryForLabel(label))
            }

        val locs = extrasRepository.cachedLocationsMapFlow.value
        val anns = extrasRepository.mediaAnnotationsFlow.value
        val ocrs = extrasRepository.ocrTextMapFlow.value
        val topCities = locs.entries.asSequence()
            .filter { it.key in visibleIds }
            .map { it.value.city }
            .filter { it.isNotBlank() && !it.contains("°") && !it.startsWith("Location") }
            .groupingBy { it }.eachCount().entries
            .sortedByDescending { it.value }.take(8).map { it.key }
        val topTags = anns.entries.asSequence()
            .filter { it.key in visibleIds }
            .flatMap { it.value.tagsCsv.split(",").asSequence() }
            .map { it.trim() }.filter { it.isNotEmpty() }
            .groupingBy { it }.eachCount().entries
            .sortedByDescending { it.value }.take(10).map { it.key }

        val tokens = initialQuery.trim()
            .split(Regex("\\s+"))
            .map { it.removePrefix("#").trim() }
            .filter { it.isNotEmpty() }
        val personNamesByPhoto = if (tokens.isNotEmpty()) {
            val map = HashMap<String, MutableList<String>>()
            for (p in visiblePeople) {
                if (p.name.isNotBlank()) {
                    for (pid in p.photoIds) map.getOrPut(pid) { mutableListOf() }.add(p.name)
                }
            }
            map
        } else emptyMap()
        val terms = tokens.map { SearchTerm(it) }
        val initialResults = if (tokens.isEmpty()) {
            allVisible
        } else {
            allVisible.filter { item ->
                val loc = locs[item.id]
                val ann = anns[item.id]
                val ocr = ocrs[item.id]
                val smart = smartMap[item.id]
                val pNames = personNamesByPhoto[item.id]
                val cam = localCameraMetaCache[item.id]
                terms.all { scoreTokenLexical(item, loc, ann, ocr, smart, pNames, cam, it).first > 0f }
            }
        }
        return SearchUiState(
            query = initialQuery,
            results = initialResults,
            suggestedCities = topCities,
            suggestedTags = topTags,
            suggestedPeople = searchStripPeople,
            suggestedObjects = topObjects,
            ocrProgress = ocrIndexerManager.progress.value,
            smartProgress = smartRecognitionManager.progress.value,
            gridColumns = prefs.gridColumns,
            isUnmeteredWifi = net.isUnmeteredWifi || !prefs.wifiOnlyHighRes
        )
    }

    /**
     * Field-weighted lexical scorer returning `(weight, isDeterministicStructural)`:
     * Named people, user tags, cities, camera EXIF, dates, and exact filenames outrank incidental
     * OCR word mentions so receipts mentioning "beach" never hijack visual beach searches!
     */
    private fun scoreTokenLexical(
        item: MediaItem,
        location: PhotoLocationEntity?,
        annotation: MediaAnnotationEntity?,
        ocr: PhotoOcrEntity?,
        smart: PhotoSmartIndexEntity?,
        personNames: List<String>?,
        localCameraSummary: String?,
        term: SearchTerm
    ): Pair<Float, Boolean> {
        val token = term.token
        var best = 0f
        var structural = false
        if (personNames != null && personNames.any { term.matchesText(it) }) {
            best = maxOf(best, 4.0f); structural = true
        }
        if (annotation != null && term.matchesText(annotation.tagsCsv)) {
            best = maxOf(best, 4.0f); structural = true
        }
        if (location != null && (term.matchesText(location.city) || term.matchesText(location.country))) {
            best = maxOf(best, 3.5f); structural = true
        }
        if (term.matchesText(item.exif.cameraMake) ||
            term.matchesText(item.exif.cameraModel) ||
            term.matchesText(item.exif.lens) ||
            (!localCameraSummary.isNullOrBlank() && term.matchesText(localCameraSummary))
        ) {
            best = maxOf(best, 3.0f); structural = true
        }
        if (term.matchesText(item.monthYearLabel) || term.matchesText(item.fullDateLabel)) {
            best = maxOf(best, 2.8f); structural = true
        }
        if (smart != null) {
            if (term.matchesLabels(smart.labelsCsv, smart.labelSearchTokens) ||
                (smart.faceCount > 0 && (
                    token.equals("people", ignoreCase = true) ||
                        token.equals("person", ignoreCase = true) ||
                        token.equals("personen", ignoreCase = true) ||
                        token.equals("mensen", ignoreCase = true) ||
                        token.equals("face", ignoreCase = true) ||
                        token.equals("gezicht", ignoreCase = true)
                    ))
            ) {
                best = maxOf(best, 2.5f)
            }
        }
        if (term.matchesText(item.name)) {
            best = maxOf(best, 2.2f); structural = true
        }
        if (term.matchesText(item.relativePath) || term.matchesText(item.storagePath)) {
            best = maxOf(best, 1.8f); structural = true
        }
        if (annotation != null && term.matchesText(annotation.note)) {
            best = maxOf(best, 2.4f)
        }
        if (ocr != null && ocr.hasText && term.matchesText(ocr.extractedText)) {
            best = maxOf(best, 1.6f)
        }
        if ((token.equals("video", ignoreCase = true) && item.isVideo) ||
            (token.equals("raw", ignoreCase = true) && item.isRaw) ||
            (token.equals("drive", ignoreCase = true) && !item.isLocal)
        ) {
            best = maxOf(best, 3.0f); structural = true
        }
        return best to structural
    }

    fun togglePersonFilter(personId: String) {
        selectedPersonIdsFlow.update { cur ->
            if (personId in cur) cur - personId else cur + personId
        }
    }

    fun clearPersonFilters() {
        selectedPersonIdsFlow.value = emptySet()
    }

    fun clearAllFilters() {
        mediaTypeFlow.value = null
        datePresetFlow.value = DateFilterPreset.ANY
        customRangeFlow.value = CustomRangeState()
        onlyWithTextFlow.value = false
        selectedPersonIdsFlow.value = emptySet()
    }

    fun scanEntireLibrary() {
        val wasPaused = smartRecognitionManager.isScanPausedByUser
        smartRecognitionManager.resumeLibraryScan()
        SmartScanScheduler.startBackgroundLibraryScan(appContext)
        snackbarFlow.value = if (wasPaused) "Library scan resumed" else "Scanning library in background"
    }

    fun pauseSmartScan() {
        smartRecognitionManager.pauseLibraryScan()
        SmartScanScheduler.cancelActiveScan(appContext)
        snackbarFlow.value = "Library scan paused · stays paused until you resume"
    }

    fun toggleOnlyWithText() {
        onlyWithTextFlow.update { !it }
    }

    fun setItemSelected(itemId: String, selected: Boolean) {
        selectedIdsFlow.update { current ->
            if (selected) current + itemId else current - itemId
        }
    }

    fun setItemsSelectedRange(ids: Set<String>, selected: Boolean) {
        if (ids.isEmpty()) return
        selectedIdsFlow.update { current ->
            if (selected) current + ids else current - ids
        }
    }

    fun onQueryChanged(value: String) {
        if (value.isNotBlank() && similarAnchorIdFlow.value != null) {
            similarAnchorIdFlow.value = null
            similarAnchorBlobFlow.value = null
            isComputingSimilarFlow.value = false
        }
        queryFlow.value = value
    }

    fun commitSearchHistory(query: String = queryFlow.value) {
        val clean = query.trim()
        if (clean.length >= 2) {
            viewModelScope.launch { preferencesManager.addRecentSearch(clean) }
        }
    }

    fun removeRecentSearch(query: String) {
        viewModelScope.launch { preferencesManager.removeRecentSearch(query) }
    }

    fun clearRecentSearches() {
        viewModelScope.launch { preferencesManager.clearRecentSearches() }
    }

    fun onMediaTypeSelected(type: MediaType?) {
        mediaTypeFlow.value = type
    }

    fun onDatePresetSelected(preset: DateFilterPreset) {
        datePresetFlow.value = preset
        if (preset != DateFilterPreset.CUSTOM) {
            customRangeFlow.value = CustomRangeState()
        }
    }

    fun onCustomDateRangeSelected(fromUtcMs: Long?, toUtcMs: Long?) {
        if (fromUtcMs == null && toUtcMs == null) {
            datePresetFlow.value = DateFilterPreset.ANY
            customRangeFlow.value = CustomRangeState()
            return
        }
        val zone = ZoneId.systemDefault()
        val startUtc = fromUtcMs ?: toUtcMs!!
        val endUtc = toUtcMs ?: startUtc
        val startDate = Instant.ofEpochMilli(startUtc).atZone(ZoneOffset.UTC).toLocalDate()
        val endDate = Instant.ofEpochMilli(endUtc).atZone(ZoneOffset.UTC).toLocalDate()
        val orderedStart = minOf(startDate, endDate)
        val orderedEnd = maxOf(startDate, endDate)
        val localFromMs = orderedStart.atStartOfDay(zone).toInstant().toEpochMilli()
        val localToMs = orderedEnd.plusDays(1).atStartOfDay(zone).toInstant().toEpochMilli() - 1L
        val fmt = DateTimeFormatter.ofPattern("MMM d", Locale.US)
        val label = if (orderedStart == orderedEnd) {
            orderedStart.format(fmt)
        } else {
            "${orderedStart.format(fmt)} – ${orderedEnd.format(fmt)}"
        }
        datePresetFlow.value = DateFilterPreset.CUSTOM
        customRangeFlow.value = CustomRangeState(
            localFromMs = localFromMs,
            localToMs = localToMs,
            pickerStartUtcMs = startUtc,
            pickerEndUtcMs = toUtcMs,
            label = label
        )
    }

    fun setGridColumns(columns: Int) {
        viewModelScope.launch { preferencesManager.setGridColumns(columns) }
    }

    fun toggleSelection(itemId: String) {
        selectedIdsFlow.update { current ->
            if (itemId in current) current - itemId else current + itemId
        }
    }

    fun clearSelection() {
        selectedIdsFlow.value = emptySet()
    }

    fun shareSelected() {
        val selected = uiState.value.results.filter { it.id in selectedIdsFlow.value }
        if (selected.isEmpty() || isExportingFlow.value) return
        viewModelScope.launch {
            isExportingFlow.value = true
            exportProgressFlow.value = "Preparing ${selected.size} file(s)…"
            exportMediaUseCase.prepareShareUris(selected) { done, total ->
                exportProgressFlow.value = "Downloading $done / $total"
            }.onSuccess { uris ->
                pendingShareFlow.value = uris
                selectedIdsFlow.value = emptySet()
            }.onFailure { err ->
                snackbarFlow.value = err.message ?: "Failed to prepare share files"
            }
            isExportingFlow.value = false
            exportProgressFlow.value = null
        }
    }

    fun saveSelectedToDevice() {
        val selected = uiState.value.results.filter { it.id in selectedIdsFlow.value }
        if (selected.isEmpty() || isExportingFlow.value) return
        viewModelScope.launch {
            isExportingFlow.value = true
            exportProgressFlow.value = "Saving 0 / ${selected.size}"
            exportMediaUseCase.saveToDevice(selected) { done, total ->
                exportProgressFlow.value = "Saving $done / $total"
            }.onSuccess { count ->
                snackbarFlow.value = "Saved $count item(s) to device gallery"
                selectedIdsFlow.value = emptySet()
            }.onFailure { err ->
                snackbarFlow.value = err.message ?: "Failed to save to device"
            }
            isExportingFlow.value = false
            exportProgressFlow.value = null
        }
    }

    fun openSelectedInfo() {
        val singleId = selectedIdsFlow.value.singleOrNull() ?: return
        val item = uiState.value.results.firstOrNull { it.id == singleId } ?: return
        viewModelScope.launch {
            if (item.isLocal) {
                val (exif, path) = localMediaRepository.readLocalExifAndPath(item)
                infoSheetFlow.value = item.copy(exif = exif) to path
            } else {
                val path = repository.getFolderPathString(item.parentId)
                infoSheetFlow.value = item to path
            }
        }
    }

    fun closeInfoSheet() {
        infoSheetFlow.value = null
    }

    fun consumePendingShare() {
        pendingShareFlow.value = null
    }

    fun clearSnackbar() {
        snackbarFlow.value = null
    }

    fun showMessage(message: String) {
        snackbarFlow.value = message
    }

    private fun resolveDateRange(
        preset: DateFilterPreset,
        customFrom: Long?,
        customTo: Long?
    ): Pair<Long?, Long?> {
        val zone = ZoneId.systemDefault()
        val now = Instant.now().toEpochMilli()
        return when (preset) {
            DateFilterPreset.ANY -> null to null
            DateFilterPreset.LAST_7_DAYS -> (now - 7L * 86_400_000L) to now
            DateFilterPreset.LAST_30_DAYS -> (now - 30L * 86_400_000L) to now
            DateFilterPreset.THIS_YEAR -> {
                val startOfYear = LocalDate.now(zone).withDayOfYear(1)
                    .atStartOfDay(zone).toInstant().toEpochMilli()
                startOfYear to now
            }
            DateFilterPreset.CUSTOM -> customFrom to customTo
        }
    }

    private data class CustomRangeState(
        val localFromMs: Long? = null,
        val localToMs: Long? = null,
        val pickerStartUtcMs: Long? = null,
        val pickerEndUtcMs: Long? = null,
        val label: String? = null
    )

    private data class SmartAiEnrichment(
        val persons: List<PersonClusterEntity>,
        val faces: List<LightFaceRow>,
        val smartIndexByItem: Map<String, PhotoSmartIndexEntity>,
        val semanticBlobsByItem: Map<String, ByteArray>,
        val skipYoungChildren: Boolean = false,
        val enabledPetSpecies: Set<String> = PersonClusterEntity.DEFAULT_ENABLED_PET_KINDS
    )

    private data class SearchEnrichment(
        val locationsByItem: Map<String, PhotoLocationEntity>,
        val annotationsByItem: Map<String, MediaAnnotationEntity>,
        val ocrByItem: Map<String, PhotoOcrEntity>,
        val recentSearches: List<String>,
        val persons: List<PersonClusterEntity>,
        val faces: List<LightFaceRow>,
        val smartIndexByItem: Map<String, PhotoSmartIndexEntity>,
        val semanticBlobsByItem: Map<String, ByteArray>,
        val skipYoungChildren: Boolean = false,
        val enabledPetSpecies: Set<String> = PersonClusterEntity.DEFAULT_ENABLED_PET_KINDS
    )

    fun snapshotResultsForViewer() {
        val state = uiState.value
        val personIds = state.selectedPeople.map { it.personId }
        val key = buildSearchViewerHandoffKey(
            query = state.query,
            mediaType = state.selectedMediaType,
            fromEpochMs = state.resolvedFromEpochMs,
            toEpochMs = state.resolvedToEpochMs,
            onlyWithText = state.onlyWithText,
            personIds = personIds
        )
        SearchViewerHandoff.publish(key, state.results.map { it.id })
    }

    fun setSimilarToItem(itemId: String?) {
        val clean = itemId?.takeIf { it.isNotBlank() }
        similarAnchorIdFlow.value = clean
        if (clean != null) {
            queryFlow.value = ""
            resolveSimilarAnchorEmbedding(clean)
        } else {
            similarAnchorBlobFlow.value = null
            isComputingSimilarFlow.value = false
        }
    }

    private fun resolveSimilarAnchorEmbedding(itemId: String) {
        viewModelScope.launch(Dispatchers.IO) {
            isComputingSimilarFlow.value = true
            try {
                val cached = smartRecognitionManager.getCachedSmartIndexMap()[itemId]?.semanticEmbeddingBlob
                if (cached != null && SemanticEmbeddingCodec.isValidEmbeddingDim(cached.size)) {
                    similarAnchorBlobFlow.value = itemId to cached
                    return@launch
                }
                val item = localMediaRepository.getCachedAllMedia().firstOrNull { it.id == itemId }
                    ?: repository.getCachedAllMedia().firstOrNull { it.id == itemId }
                if (item != null) {
                    val computed = smartRecognitionManager.ensureSemanticEmbeddingForItem(item)
                    if (computed != null) {
                        similarAnchorBlobFlow.value = itemId to computed
                    }
                }
            } finally {
                isComputingSimilarFlow.value = false
            }
        }
    }

    private data class SearchComputedResult(
        val results: List<MediaItem>,
        val recentSearches: List<String>,
        val topCities: List<String>,
        val topTags: List<String>,
        val suggestedPeople: List<PersonSummary>,
        val selectedPeople: List<PersonSummary>,
        val companionPeople: List<PersonSummary>,
        val suggestedObjects: List<SmartObjectChip>,
        val smartScenes: List<SmartSceneCategoryChip> = emptyList(),
        val similarAnchorItem: MediaItem? = null,
        val isComputingSimilar: Boolean = false,
        val isSemanticSearchReady: Boolean = false,
        val semanticMatchCount: Int = 0
    )

    private data class SearchControls(
        val query: String,
        val mediaType: MediaType?,
        val preset: DateFilterPreset,
        val custom: CustomRangeState,
        val onlyWithText: Boolean
    )

    private data class SearchInteraction(
        val selectedIds: Set<String>,
        val isExporting: Boolean,
        val exportProgressText: String?,
        val info: Pair<MediaItem, String>?,
        val pendingShareUris: List<Uri>?,
        val snackbarMessage: String?
    )

    companion object {
        private val localCameraMetaCache = ConcurrentHashMap<String, String>()

        fun buildSearchViewerHandoffKey(
            query: String,
            mediaType: MediaType?,
            fromEpochMs: Long?,
            toEpochMs: Long?,
            onlyWithText: Boolean,
            personIds: List<String>
        ): String = listOf(
            query.trim().lowercase(Locale.ROOT),
            mediaType?.name.orEmpty(),
            fromEpochMs?.toString().orEmpty(),
            toEpochMs?.toString().orEmpty(),
            onlyWithText.toString(),
            personIds.joinToString(",")
        ).joinToString("|")
    }

    /**
     * Thread-safe handoff of the exact ordered search results (including SigLIP 2 semantic
     * ranking, `parsePersonAndSceneQuery`, and `"Find similar"`) from SearchScreen to ViewerViewModel.
     */
    object SearchViewerHandoff {
        @Volatile
        private var lastKey: String? = null
        @Volatile
        private var lastOrderedItemIds: List<String>? = null

        fun publish(key: String, orderedItemIds: List<String>) {
            lastKey = key
            lastOrderedItemIds = orderedItemIds
        }

        fun peekMatchingItemIds(key: String): List<String>? =
            if (lastKey == key) lastOrderedItemIds else null
    }

    class Factory(
        private val container: AppContainer,
        private val initialQuery: String = "",
        private val initialSimilarToItemId: String? = null
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T = SearchViewModel(
            appContext = container.appContext,
            repository = container.galleryRepository,
            localMediaRepository = container.localMediaRepository,
            extrasRepository = container.galleryExtrasRepository,
            ocrIndexerManager = container.ocrIndexerManager,
            smartRecognitionManager = container.smartRecognitionManager,
            preferencesManager = container.preferencesManager,
            exportMediaUseCase = container.exportMediaUseCase,
            networkMonitor = container.networkMonitor,
            initialQuery = initialQuery,
            initialSimilarToItemId = initialSimilarToItemId
        ) as T
    }
}
