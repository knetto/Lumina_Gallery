package com.luminagallery.drive.data.repository

import androidx.room.withTransaction
import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.local.dao.LightFolderRow
import com.luminagallery.drive.data.local.dao.ParentCoverSummaryRow
import com.luminagallery.drive.data.local.entity.DriveItemEntity
import com.luminagallery.drive.data.local.entity.PinnedRootEntity
import com.luminagallery.drive.data.local.entity.SyncStateEntity
import com.luminagallery.drive.data.remote.DriveApiService
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.remote.dto.DriveFileDto
import com.luminagallery.drive.domain.model.AlbumCoverPreview
import com.luminagallery.drive.domain.model.BreadcrumbItem
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.model.SyncStatus
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.filter
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.shareIn
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import retrofit2.HttpException
import java.io.IOException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger

/**
 * Single source of truth implementing Stale-While-Revalidate:
 *  - Every UI screen reads reactively from Room (<50ms cold/warm render).
 *  - Network syncs run silently on Dispatchers.IO using full `nextPageToken` pagination
 *    and Google Drive's `changes.list` delta API (`startPageToken`) for minimal radio wakeup.
 */
class GalleryRepository(
    private val database: GalleryDatabase,
    private val driveApi: DriveApiService,
    private val networkMonitor: NetworkMonitor,
    private val albumGridColumnsFlow: Flow<Int> = kotlinx.coroutines.flow.flowOf(3)
) {
    private val itemDao = database.driveItemDao()
    private val pinnedRootDao = database.pinnedRootDao()
    private val syncStateDao = database.syncStateDao()

    private val syncMutex = Mutex()
    private val isSyncingFlow = MutableStateFlow(false)
    private val lastSyncErrorFlow = MutableStateFlow<String?>(null)

    val syncStatusFlow: Flow<SyncStatus> = combine(
        isSyncingFlow,
        syncStateDao.observeSyncState(),
        lastSyncErrorFlow
    ) { syncing, state, error ->
        SyncStatus(
            isSyncing = syncing,
            lastSyncEpochMs = state?.lastDeltaSyncEpochMs ?: state?.lastFullSyncEpochMs,
            initialScanComplete = state?.initialScanComplete == true,
            errorMessage = error
        )
    }

    internal data class FolderRollup(
        val directSubfolderCount: Int,
        val totalMediaCount: Int,
        val coverItemId: String?,
        val coverThumbnailLink: String?,
        val coverIsVideo: Boolean,
        val coverSizeBytes: Long,
        val coverScore: Long,
        val previewCovers: List<AlbumCoverPreview>
    )

    private data class DriveMediaSnapshot(
        val isLoaded: Boolean = false,
        val allMedia: List<MediaItem> = emptyList(),
        val byParentId: Map<String, List<MediaItem>> = emptyMap(),
        val byId: Map<String, MediaItem> = emptyMap(),
        val videos: List<MediaItem> = emptyList()
    )

    private val repoScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val folderMediaCache = ConcurrentHashMap<String, List<MediaItem>>()
    private val subfoldersCache = ConcurrentHashMap<String, List<DriveFolder>>()
    private val lastFolderSyncEpochMs = ConcurrentHashMap<String, Long>()
    private val confirmedEmptyFolderSyncEpochMs = ConcurrentHashMap<String, Long>()
    private val inflightSubtreeSyncJobs = ConcurrentHashMap<String, Job>()
    private val driveRichExifCache = ConcurrentHashMap<String, ExifMetadata>()

    /**
     * Single shared, hot in-memory index of all cached Google Drive media.
     * Eliminates repeated full-table SQLite scans when opening Drive albums, Favorites,
     * Videos, Recent, People, PersonDetail, Search, Stories, or Viewer — every screen gets
     * instant O(1) Frame-0 data!
     */
    private val sharedDriveMediaSnapshot: StateFlow<DriveMediaSnapshot> =
        itemDao.observeAllNonTrashedMedia()
            .conflate()
            .map { entities ->
                val mapped = DriveMapper.mapEntitiesToMediaItems(entities)
                val byParent = HashMap<String, MutableList<MediaItem>>(128)
                val byId = HashMap<String, MediaItem>(mapped.size)
                val videos = ArrayList<MediaItem>(64)
                for (item in mapped) {
                    byId[item.id] = item
                    val pid = item.parentId
                    if (pid != null) {
                        byParent.getOrPut(pid) { mutableListOf() }.add(item)
                    }
                    if (item.isVideo) {
                        videos.add(item)
                    }
                }
                DriveMediaSnapshot(
                    isLoaded = true,
                    allMedia = mapped,
                    byParentId = byParent,
                    byId = byId,
                    videos = videos
                )
            }
            .flowOn(Dispatchers.Default)
            .stateIn(
                scope = repoScope,
                started = SharingStarted.Lazily,
                initialValue = DriveMediaSnapshot()
            )

    @Volatile
    private var latestPinnedRoots: List<DriveFolder> = emptyList()

    @Volatile
    private var latestFolderParentById: Map<String, String?> = emptyMap()

    /**
     * Expands a set of locked/hidden folder IDs to include all nested Drive descendant folders
     * so locking a parent Drive album also hides its subfolders across Search, Stories, Special
     * screens, and Flattened view.
     */
    fun expandBlockedFolderIds(blockedIds: Set<String>): Set<String> {
        if (blockedIds.isEmpty()) return emptySet()
        val parentMap = latestFolderParentById
        if (parentMap.isEmpty()) return blockedIds
        val expanded = HashSet<String>(blockedIds)
        for (folderId in parentMap.keys) {
            if (folderId in expanded) continue
            var cursor = parentMap[folderId]
            var depth = 0
            while (cursor != null && depth < 32) {
                if (cursor in blockedIds) {
                    expanded.add(folderId)
                    break
                }
                cursor = parentMap[cursor]
                depth++
            }
        }
        return expanded
    }

    fun getCachedAllMedia(): List<MediaItem> = sharedDriveMediaSnapshot.value.allMedia

    fun getCachedAllVideos(): List<MediaItem> = sharedDriveMediaSnapshot.value.videos

    fun getCachedMediaById(): Map<String, MediaItem> = sharedDriveMediaSnapshot.value.byId

    /**
     * Never blocks local-first combine flows (Favorites, Videos, Recent, Search, People, Stories)
     * while the initial Drive table snapshot is loading — emits empty immediately and seamlessly
     * merges Drive items the instant Room finishes mapping!
     */
    fun observeDriveMediaById(): Flow<Map<String, MediaItem>> =
        sharedDriveMediaSnapshot
            .map { it.byId }
            .distinctUntilChanged()

    fun getCachedPinnedRoots(): List<DriveFolder> = latestPinnedRoots

    fun getCachedFolderMedia(parentId: String): List<MediaItem>? {
        val snap = sharedDriveMediaSnapshot.value
        if (snap.isLoaded) return snap.byParentId[parentId].orEmpty()
        return folderMediaCache[parentId]
    }

    fun getCachedSubfolders(parentId: String): List<DriveFolder>? {
        val warm = sharedDriveSubfoldersByParent.value[parentId]
        if (warm != null) return warm
        return subfoldersCache[parentId]
    }

    /** Instant in-memory recursive flattened media lookup for Frame-0 Drive flattened views & Viewer. */
    fun getCachedFlattenedMedia(rootFolderId: String): List<MediaItem> {
        val snap = sharedDriveMediaSnapshot.value
        if (!snap.isLoaded) return emptyList()
        val parentMap = latestFolderParentById
        val childrenByParent = HashMap<String, MutableList<String>>()
        for ((id, parent) in parentMap) {
            if (parent != null) childrenByParent.getOrPut(parent) { mutableListOf() }.add(id)
        }
        val descendants = LinkedHashSet<String>()
        val queue = ArrayDeque<String>()
        descendants.add(rootFolderId)
        queue.add(rootFolderId)
        while (queue.isNotEmpty()) {
            val cur = queue.removeFirst()
            for (child in childrenByParent[cur].orEmpty()) {
                if (descendants.add(child)) queue.add(child)
            }
        }
        val out = ArrayList<MediaItem>()
        for (folderId in descendants) {
            snap.byParentId[folderId]?.let { out.addAll(it) }
        }
        out.sortByDescending { it.createdTimeEpochMs }
        return out
    }

    /** Pre-warms Drive media snapshot, folder rollups, and subfolder tree on a background thread at launch. */
    fun warmCaches() {
        repoScope.launch {
            launch { sharedDriveMediaSnapshot.collect {} }
            launch { sharedDriveSubfoldersByParent.collect {} }
            launch { sharedPinnedRoots.collect {} }
        }
    }

    suspend fun fetchRichDriveExif(item: MediaItem): ExifMetadata? = withContext(Dispatchers.IO) {
        if (item.isLocal) return@withContext null
        driveRichExifCache[item.id]?.let { return@withContext it }
        if (!networkMonitor.networkState.value.isOnline) return@withContext null
        val dto = runCatching {
            driveApi.getFile(fileId = item.id, fields = DriveConstants.DETAIL_FILE_FIELDS)
        }.getOrNull() ?: return@withContext null
        val img = dto.imageMediaMetadata ?: return@withContext null
        val loc = img.location
        val lat = loc?.latitude?.takeIf { it.isFinite() && it in -90.0..90.0 }
        val lon = loc?.longitude?.takeIf { it.isFinite() && it in -180.0..180.0 }
        val hasCoords = lat != null && lon != null && (lat != 0.0 || lon != 0.0)
        val alt = if (hasCoords && loc != null) loc.altitude?.takeIf { it.isFinite() && it in -500.0..15_000.0 } else null
        val flashDesc = img.flashUsed?.let { if (it) "Fired" else "Off" }
        val wb = img.whiteBalance?.trim()?.takeIf { it.isNotEmpty() }
            ?.replaceFirstChar { it.uppercase() }
        val metering = img.meteringMode?.trim()?.takeIf { it.isNotEmpty() }
            ?.let { raw ->
                if (raw.equals("Pattern", ignoreCase = true)) "Multi"
                else raw.replaceFirstChar { it.uppercase() }
            }
        val exposureMode = img.exposureMode?.trim()?.takeIf { it.isNotEmpty() }
            ?.takeUnless { it.equals("Auto", ignoreCase = true) }
            ?.replaceFirstChar { it.uppercase() }
        val colorSpace = img.colorSpace?.trim()?.takeIf { it.isNotEmpty() }
        val ew = item.effectiveWidth
        val eh = item.effectiveHeight
        val orientation = if (ew != null && eh != null) {
            when {
                ew > eh -> "Landscape"
                eh > ew -> "Portrait"
                else -> "Square"
            }
        } else null
        val enriched = item.exif.copy(
            cameraMake = img.cameraMake?.trim()?.takeIf { it.isNotEmpty() } ?: item.exif.cameraMake,
            cameraModel = img.cameraModel?.trim()?.takeIf { it.isNotEmpty() } ?: item.exif.cameraModel,
            lens = img.lens?.trim()?.takeIf { it.isNotEmpty() } ?: item.exif.lens,
            aperture = img.aperture ?: item.exif.aperture,
            exposureTime = img.exposureTime ?: item.exif.exposureTime,
            isoSpeed = img.isoSpeed ?: item.exif.isoSpeed,
            focalLength = img.focalLength ?: item.exif.focalLength,
            exposureBiasEv = img.exposureBias ?: item.exif.exposureBiasEv,
            flashDescription = flashDesc ?: item.exif.flashDescription,
            whiteBalance = wb ?: item.exif.whiteBalance,
            meteringMode = metering ?: item.exif.meteringMode,
            exposureMode = exposureMode ?: item.exif.exposureMode,
            colorSpace = colorSpace ?: item.exif.colorSpace,
            orientationLabel = orientation ?: item.exif.orientationLabel,
            exifDateOriginal = img.time?.trim()?.takeIf { it.isNotEmpty() } ?: item.exif.exifDateOriginal,
            latitude = if (hasCoords) lat else item.exif.latitude,
            longitude = if (hasCoords) lon else item.exif.longitude,
            altitudeMeters = alt ?: item.exif.altitudeMeters
        )
        if (driveRichExifCache.size > 400) driveRichExifCache.clear()
        driveRichExifCache[item.id] = enriched
        enriched
    }

    private val folderRollupsFlow: Flow<Map<String, FolderRollup>> = combine(
        itemDao.observeAllFoldersLight(),
        itemDao.observeParentCoverSummaries(),
        albumGridColumnsFlow
    ) { allFolders, mediaSummaries, gridColumns ->
        val pMap = HashMap<String, String?>(allFolders.size)
        for (f in allFolders) pMap[f.id] = f.parentId
        latestFolderParentById = pMap
        computeRecursiveRollups(allFolders, mediaSummaries, gridColumns)
    }.flowOn(Dispatchers.Default).shareIn(
        scope = repoScope,
        started = SharingStarted.Lazily,
        replay = 1
    )

    private val sharedPinnedRoots: StateFlow<List<DriveFolder>> = combine(
        pinnedRootDao.observePinnedRootsWithStats(),
        folderRollupsFlow
    ) { rows, rollups ->
        rows.map { row ->
            val rollup = rollups[row.folderId]
            DriveFolder(
                id = row.folderId,
                parentId = null,
                name = row.displayName,
                subfolderCount = rollup?.directSubfolderCount ?: row.subfolderCount,
                mediaCount = rollup?.totalMediaCount ?: row.mediaCount,
                coverThumbnailLink = rollup?.coverThumbnailLink ?: row.coverThumbnailLink,
                coverItemId = rollup?.coverItemId ?: row.coverItemId,
                modifiedTimeEpochMs = row.modifiedTimeEpochMs,
                isPinned = true,
                isLocal = false,
                coverIsVideo = rollup?.coverIsVideo ?: false,
                coverSizeBytes = rollup?.coverSizeBytes ?: 0L,
                previewCovers = rollup?.previewCovers.orEmpty()
            )
        }.also { latestPinnedRoots = it }
    }.flowOn(Dispatchers.Default).stateIn(
        scope = repoScope,
        started = SharingStarted.Lazily,
        initialValue = emptyList()
    )

    fun observePinnedRoots(): Flow<List<DriveFolder>> = sharedPinnedRoots

    fun observePinnedRootIds(): Flow<Set<String>> =
        pinnedRootDao.observePinnedIds().map { it.toSet() }

    /**
     * Full parentId -> direct child DriveFolders map with recursive rollups & collage covers,
     * powering Samsung-style expandable Drive folders in the left album sidebar AND instant
     * O(1) subfolder navigation without re-querying SQLite on every folder tap!
     */
    private val sharedDriveSubfoldersByParent: StateFlow<Map<String, List<DriveFolder>>> = combine(
        itemDao.observeAllFoldersLight(),
        folderRollupsFlow,
        pinnedRootDao.observePinnedIds()
    ) { allFolders, rollups, pinnedIds ->
        val pinnedSet = pinnedIds.toHashSet()
        val byParent = HashMap<String, MutableList<DriveFolder>>()
        for (row in allFolders) {
            val parent = row.parentId ?: continue
            val rollup = rollups[row.id]
            val folder = DriveFolder(
                id = row.id,
                parentId = parent,
                name = row.name,
                subfolderCount = rollup?.directSubfolderCount ?: 0,
                mediaCount = rollup?.totalMediaCount ?: 0,
                coverThumbnailLink = rollup?.coverThumbnailLink,
                coverItemId = rollup?.coverItemId,
                modifiedTimeEpochMs = row.modifiedTimeEpochMs,
                isPinned = row.id in pinnedSet,
                isLocal = false,
                coverIsVideo = rollup?.coverIsVideo ?: false,
                coverSizeBytes = rollup?.coverSizeBytes ?: 0L,
                previewCovers = rollup?.previewCovers.orEmpty()
            )
            byParent.getOrPut(parent) { mutableListOf() }.add(folder)
        }
        byParent.values.forEach { list -> list.sortBy { it.name.lowercase() } }
        byParent.forEach { (parentId, list) -> subfoldersCache[parentId] = list }
        byParent
    }.flowOn(Dispatchers.Default).stateIn(
        scope = repoScope,
        started = SharingStarted.Lazily,
        initialValue = emptyMap()
    )

    fun observeAllDriveSubfoldersByParent(): Flow<Map<String, List<DriveFolder>>> =
        sharedDriveSubfoldersByParent

    fun observeSubfolders(parentId: String): Flow<List<DriveFolder>> =
        sharedDriveSubfoldersByParent
            .map { byParent -> byParent[parentId].orEmpty() }
            .distinctUntilChanged()

    /**
     * Computes deep recursive cover thumbnails, up-to-4 Samsung collage covers, & total media counts
     * across arbitrary nested Drive folder depths (folder -> folder -> folder -> ... -> photos) in O(V+E) time.
     * Prioritizes real image thumbnails over videos/huge files so covers always render crisply.
     */
    private fun computeRecursiveRollups(
        folders: List<LightFolderRow>,
        mediaSummaries: List<ParentCoverSummaryRow>,
        gridColumns: Int = 3
    ): Map<String, FolderRollup> = computeFolderRollups(folders, mediaSummaries, gridColumns)

    fun observeMediaInFolder(parentId: String): Flow<List<MediaItem>> =
        sharedDriveMediaSnapshot
            .filter { it.isLoaded }
            .map { snap -> snap.byParentId[parentId].orEmpty() }
            .distinctUntilChanged()

    fun observeFlattenedMedia(rootFolderId: String): Flow<List<MediaItem>> =
        itemDao.observeFlattenedMediaRecursive(rootFolderId).map { entities ->
            DriveMapper.mapEntitiesToMediaItems(entities)
        }.flowOn(Dispatchers.Default)

    fun searchMedia(
        query: String,
        mediaType: MediaType?,
        fromEpochMs: Long?,
        toEpochMs: Long?
    ): Flow<List<MediaItem>> {
        val cleanQuery = query.trim()
        if (cleanQuery.isEmpty() && fromEpochMs == null && toEpochMs == null) {
            return sharedDriveMediaSnapshot
                .map { snap ->
                    when (mediaType) {
                        null -> snap.allMedia
                        MediaType.VIDEO -> snap.videos
                        else -> snap.allMedia.filter { it.mediaType == mediaType }
                    }
                }
                .distinctUntilChanged()
        }
        return itemDao.searchMedia(
            query = cleanQuery,
            mediaType = mediaType?.name,
            fromEpochMs = fromEpochMs,
            toEpochMs = toEpochMs
        ).map { entities ->
            DriveMapper.mapEntitiesToMediaItems(entities)
        }.flowOn(Dispatchers.Default)
    }

    fun observeCachedMediaCount(): Flow<Int> = itemDao.observeCachedMediaCount()

    fun observeCachedFolderCount(): Flow<Int> = itemDao.observeCachedFolderCount()

    suspend fun getBreadcrumbChain(folderId: String): List<BreadcrumbItem> =
        withContext(Dispatchers.IO) {
            itemDao.getAncestorChain(folderId).map { row ->
                BreadcrumbItem(id = row.id, name = row.name)
            }
        }

    suspend fun getFolderPathString(folderId: String?): String =
        withContext(Dispatchers.IO) {
            if (folderId.isNullOrBlank()) return@withContext "Google Drive"
            val chain = itemDao.getAncestorChain(folderId)
            if (chain.isEmpty()) "Google Drive" else chain.joinToString(" / ") { it.name }
        }

    suspend fun getItemById(id: String): MediaItem? = withContext(Dispatchers.IO) {
        itemDao.getById(id)?.takeUnless { it.isFolder }?.let(DriveMapper::entityToMediaItem)
    }

    /**
     * Performs fast delta sync via `changes.list` once an initial scan has recorded a `startPageToken`,
     * or executes a parallel initial tree scan of all pinned roots if none has completed yet.
     * Expired Google Drive `thumbnailLink` URLs are self-healed on demand by `DriveThumbnailFetcher`,
     * so we no longer force slow full-tree rescans every few hours.
     */
    suspend fun performSmartSync(
        forceFullRescan: Boolean = false,
        waitIfBusy: Boolean = false
    ): Result<Unit> =
        withContext(Dispatchers.IO) {
            if (!networkMonitor.isOnline()) {
                return@withContext Result.success(Unit)
            }
            if (waitIfBusy) {
                syncMutex.lock()
            } else if (!syncMutex.tryLock()) {
                return@withContext Result.success(Unit)
            }
            isSyncingFlow.value = true
            lastSyncErrorFlow.value = null
            try {
                val state = syncStateDao.getSyncState()
                val startToken = state?.changesStartPageToken
                val shouldRunDelta = shouldUseDeltaSync(
                    forceFullRescan = forceFullRescan,
                    initialScanComplete = state?.initialScanComplete == true,
                    changesStartPageToken = startToken
                )

                if (shouldRunDelta && !startToken.isNullOrBlank()) {
                    var deltaSucceeded = true
                    try {
                        runDeltaSyncLocked(startToken)
                    } catch (http: HttpException) {
                        if (http.code() == 400 || http.code() == 410) {
                            // Google Drive occasionally invalidates very old startPageTokens; recover cleanly.
                            deltaSucceeded = false
                            runInitialScanLocked()
                        } else {
                            throw http
                        }
                    }

                    if (deltaSucceeded) {
                        // Ensure any newly restored pinned root has its folder node & initial subtree indexed
                        val pinnedRoots = pinnedRootDao.getAll()
                        val missingNodes = supervisorScope {
                            pinnedRoots.map { root ->
                                async(Dispatchers.IO) {
                                    if (itemDao.getById(root.folderId) == null) {
                                        runCatching {
                                            executeDriveApiWithRetry { driveApi.getFile(root.folderId) }
                                        }.getOrNull()?.let { DriveMapper.dtoToEntity(it) }
                                    } else {
                                        null
                                    }
                                }
                            }.awaitAll().filterNotNull()
                        }
                        if (missingNodes.isNotEmpty()) {
                            itemDao.upsertAll(missingNodes)
                        }

                        // Sync any pinned root whose full recursive tree never finished (`lastSyncedEpochMs == null`)
                        // OR currently has 0 cached children in Room (never block on `getChildCount == 0` when
                        // a previous partial scan only populated top-level subfolder shells!).
                        val rootsNeedingTree = pinnedRoots.filter { root ->
                            root.lastSyncedEpochMs == null || itemDao.getChildCount(root.folderId) == 0
                        }.map { it.folderId }
                        if (rootsNeedingTree.isNotEmpty()) {
                            syncFolderTreesParallel(rootsNeedingTree, markPinnedRootsSynced = true)
                        }

                        // Self-healing sweep: detect any nested subfolders across all pinned trees that
                        // currently look empty in Room (e.g., from an earlier interrupted scan or 429)
                        // so their covers & media counts populate automatically without opening each one!
                        val allFolders = itemDao.getAllFoldersLightSync()
                        val nonEmptyParents = itemDao.getNonEmptyParentIds().toHashSet()
                        val now = System.currentTimeMillis()
                        val alreadyScannedRootSet = rootsNeedingTree.toHashSet()
                        val unscannedLeaves = findEmptyLeafFolderIdsInSubtrees(
                            rootIds = pinnedRoots.map { it.folderId },
                            allFolders = allFolders,
                            nonEmptyParentIds = nonEmptyParents
                        ).filterNot { folderId ->
                            folderId in alreadyScannedRootSet ||
                                isRecentlyConfirmedEmpty(folderId, now)
                        }
                        if (unscannedLeaves.isNotEmpty()) {
                            syncFolderTreesParallel(unscannedLeaves, markPinnedRootsSynced = false)
                        }
                    }
                } else {
                    runInitialScanLocked()
                }
                Result.success(Unit)
            } catch (e: Exception) {
                lastSyncErrorFlow.value = e.message ?: "Sync failed"
                Result.failure(e)
            } finally {
                isSyncingFlow.value = false
                syncMutex.unlock()
            }
        }

    /**
     * Syncs a single folder's direct children with complete `nextPageToken` pagination,
     * reconciling additions, updates, and removals atomically inside a Room transaction.
     * Note: NEVER marks `pinned_roots.lastSyncedEpochMs` here because single-level sync does
     * not scan nested subfolders!
     */
    suspend fun syncFolderChildren(
        folderId: String,
        force: Boolean = true
    ): Result<List<String>> =
        withContext(Dispatchers.IO) {
            if (!networkMonitor.isOnline()) {
                return@withContext Result.success(emptyList())
            }
            if (!force) {
                val lastSynced = lastFolderSyncEpochMs[folderId] ?: 0L
                if (lastSynced > 0L && (System.currentTimeMillis() - lastSynced) < SILENT_FOLDER_SYNC_COOLDOWN_MS) {
                    return@withContext Result.success(emptyList())
                }
            }
            runCatching {
                val remote = fetchFolderChildrenRemote(folderId)
                persistFolderBatches(listOf(remote.batch))
                if (remote.batch.entities.isEmpty()) {
                    confirmedEmptyFolderSyncEpochMs[folderId] = System.currentTimeMillis()
                } else {
                    confirmedEmptyFolderSyncEpochMs.remove(folderId)
                }
                remote.childSubfolderIds
            }.onFailure { e ->
                lastSyncErrorFlow.value = e.message
            }
        }

    /**
     * Syncs [folderId]'s direct children immediately AND ensures its nested subfolders also have
     * their photos & cover thumbnails loaded automatically (on app-scoped [repoScope] so navigating
     * away never leaves half-loaded gray subfolder cards!).
     *
     *  - On normal folder open (`force = false`): heals any child/descendant subfolders under
     *    [folderId] that currently have 0 cached items in Room.
     *  - On explicit pull-to-refresh (`force = true`): refreshes the full subtree under [folderId].
     */
    suspend fun syncFolderAndEnsureSubfolders(
        folderId: String,
        force: Boolean = false
    ): Result<Unit> = withContext(Dispatchers.IO) {
        if (!networkMonitor.isOnline()) {
            return@withContext Result.success(Unit)
        }
        val directResult = syncFolderChildren(folderId, force = force)
        if (directResult.isFailure) {
            return@withContext Result.failure(directResult.exceptionOrNull() ?: IOException("Sync failed"))
        }

        val allFolders = itemDao.getAllFoldersLightSync()
        val nonEmptyParents = itemDao.getNonEmptyParentIds().toHashSet()
        val now = System.currentTimeMillis()
        val targets = if (force) {
            // Pull-to-refresh: refresh all direct subfolders recursively so every cover & count is fresh
            confirmedEmptyFolderSyncEpochMs.remove(folderId)
            val directSubfolders = allFolders.filter { it.parentId == folderId }.map { it.id }
            directSubfolders.forEach { confirmedEmptyFolderSyncEpochMs.remove(it) }
            directSubfolders
        } else {
            findEmptyLeafFolderIdsInSubtrees(
                rootIds = listOf(folderId),
                allFolders = allFolders,
                nonEmptyParentIds = nonEmptyParents
            ).filterNot { it == folderId || isRecentlyConfirmedEmpty(it, now) }
        }

        if (targets.isNotEmpty()) {
            if (force) {
                runCatching {
                    syncFolderTreesParallel(targets, markPinnedRootsSynced = false)
                }
            } else {
                launchSubfolderHealingInBackground(scopeKey = "sub_$folderId", folderIds = targets)
            }
        }
        Result.success(Unit)
    }

    /**
     * Launches a full recursive tree scan on [repoScope] (surviving ViewModel/screen navigation)
     * so pinning a Drive folder always finishes populating every nested subfolder and cover!
     */
    fun launchFolderTreeSync(rootFolderId: String) {
        if (!networkMonitor.isOnline()) return
        val existing = inflightSubtreeSyncJobs[rootFolderId]
        if (existing?.isActive == true) return
        val job = repoScope.launch(Dispatchers.IO) {
            try {
                syncFolderTreesParallel(listOf(rootFolderId), markPinnedRootsSynced = true)
            } catch (ce: CancellationException) {
                throw ce
            } catch (e: Exception) {
                lastSyncErrorFlow.value = e.message
            } finally {
                inflightSubtreeSyncJobs.remove(rootFolderId)
            }
        }
        inflightSubtreeSyncJobs[rootFolderId] = job
    }

    private fun launchSubfolderHealingInBackground(scopeKey: String, folderIds: List<String>) {
        if (folderIds.isEmpty() || !networkMonitor.isOnline()) return
        val existing = inflightSubtreeSyncJobs[scopeKey]
        if (existing?.isActive == true) return
        val job = repoScope.launch(Dispatchers.IO) {
            try {
                syncFolderTreesParallel(folderIds, markPinnedRootsSynced = false)
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Exception) {
                // Silent background cover healing; next sync will retry any transient errors
            } finally {
                inflightSubtreeSyncJobs.remove(scopeKey)
            }
        }
        inflightSubtreeSyncJobs[scopeKey] = job
    }

    /**
     * Recursively indexes an entire nested Drive folder hierarchy (folder-inside-folder)
     * with dynamic HTTP/2 work-stealing concurrency and batched Room commits.
     */
    suspend fun syncFolderTree(rootFolderId: String): Result<Unit> =
        withContext(Dispatchers.IO) {
            if (!networkMonitor.isOnline()) {
                return@withContext Result.success(Unit)
            }
            runCatching {
                val isPinnedRoot = pinnedRootDao.getAll().any { it.folderId == rootFolderId }
                syncFolderTreesParallel(listOf(rootFolderId), markPinnedRootsSynced = isPinnedRoot)
            }.onFailure { e ->
                lastSyncErrorFlow.value = e.message
            }
        }

    /**
     * Fetches the authenticated Google user's email & display name via `drive/v3/about`.
     */
    suspend fun fetchSignedInUserProfile(): Result<Pair<String, String?>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val about = driveApi.getAbout()
                val email = about.user?.emailAddress?.takeIf { it.isNotBlank() } ?: "Google Account"
                val name = about.user?.displayName?.takeIf { it.isNotBlank() }
                email to name
            }
        }

    /**
     * Queries Google Drive for top-level folders accessible to the active account:
     *  - For Google Sign-In: fast-queries My Drive root folders + folders shared with you.
     *  - For Service Account: discovers top-level shared folders.
     */
    suspend fun discoverSharedRootFolders(): Result<List<DriveFolder>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val rootChildren = runCatching {
                    fetchAllPages(
                        query = "'root' in parents and mimeType = '${DriveConstants.FOLDER_MIME_TYPE}' and trashed = false",
                        orderBy = "name"
                    )
                }.getOrDefault(emptyList())

                val sharedWithMe = runCatching {
                    fetchAllPages(
                        query = "sharedWithMe = true and mimeType = '${DriveConstants.FOLDER_MIME_TYPE}' and trashed = false",
                        orderBy = "name"
                    )
                }.getOrDefault(emptyList())

                val combined = (rootChildren + sharedWithMe).distinctBy { it.id }

                val topLevel = if (combined.isNotEmpty()) {
                    combined
                } else {
                    val allFolders = fetchAllPages(
                        query = "mimeType = '${DriveConstants.FOLDER_MIME_TYPE}' and trashed = false",
                        orderBy = "name"
                    )
                    val folderIdSet = allFolders.mapTo(HashSet(allFolders.size)) { it.id }
                    allFolders.filter { dto ->
                        dto.parents.isEmpty() || dto.parents.none { it in folderIdSet }
                    }.ifEmpty { allFolders }
                }

                persistPickerFolders(topLevel)
            }
        }

    suspend fun browseComputerFolders(parentId: String?): Result<List<DriveFolder>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val foldersOnly = "mimeType = '${DriveConstants.FOLDER_MIME_TYPE}' and trashed = false"
                val folders = if (parentId == null) {
                    val myDriveRootId = driveApi.getFile(fileId = "root", fields = "id").id
                    fetchAllPages(
                        query = "'me' in owners and $foldersOnly",
                        orderBy = "name",
                        fields = "nextPageToken,files(id,name,mimeType,parents,createdTime,modifiedTime," +
                            "thumbnailLink,trashed,capabilities(canShare))"
                    ).filter { DriveMapper.isComputerRoot(it, myDriveRootId) }
                } else {
                    val escapedId = parentId.replace("\\", "\\\\").replace("'", "\\'")
                    fetchAllPages(
                        query = "'$escapedId' in parents and $foldersOnly",
                        orderBy = "name"
                    )
                }
                persistPickerFolders(folders, fallbackParentId = parentId)
            }
        }

    private suspend fun persistPickerFolders(
        folders: List<DriveFileDto>,
        fallbackParentId: String? = null
    ): List<DriveFolder> {
        if (folders.isEmpty()) return emptyList()
        val pinnedIds = pinnedRootDao.getAll().mapTo(HashSet()) { it.folderId }
        val entities = folders.distinctBy { it.id }.map {
            DriveMapper.dtoToEntity(it, fallbackParentId)
        }
        itemDao.upsertAll(entities)
        return entities.map { entity ->
            DriveFolder(
                id = entity.id,
                parentId = entity.parentId,
                name = entity.name,
                subfolderCount = 0,
                mediaCount = 0,
                coverThumbnailLink = entity.thumbnailLink,
                coverItemId = null,
                modifiedTimeEpochMs = entity.modifiedTimeEpochMs,
                isPinned = entity.id in pinnedIds
            )
        }.sortedBy { it.name.lowercase() }
    }

    /**
     * Validates a pasted Google Drive Folder URL or raw ID via `files.get`,
     * pins it as a main Album, persists its node, and kicks off its recursive metadata scan.
     */
    suspend fun pinRootFolderByUrlOrId(
        rawUrlOrId: String,
        customDisplayName: String? = null
    ): Result<DriveFolder> = withContext(Dispatchers.IO) {
        runCatching {
            val folderId = DriveConstants.extractFolderId(rawUrlOrId)
                ?: throw IllegalArgumentException(
                    "Invalid Google Drive folder URL or ID. Paste a link like https://drive.google.com/drive/folders/..."
                )

            val dto = driveApi.getFile(fileId = folderId)
            require(dto.mimeType == DriveConstants.FOLDER_MIME_TYPE) {
                "The provided Drive ID points to a file ('${dto.name}'), not a folder."
            }
            require(!dto.trashed) {
                "This Google Drive folder is in the Trash."
            }

            val displayName = customDisplayName?.trim()?.takeIf { it.isNotEmpty() } ?: dto.name
            val entity = DriveMapper.dtoToEntity(dto)

            database.withTransaction {
                itemDao.upsert(entity)
                pinnedRootDao.upsert(
                    PinnedRootEntity(
                        folderId = dto.id,
                        displayName = displayName,
                        pinnedAtEpochMs = System.currentTimeMillis()
                    )
                )
            }

            // Ensure a delta startPageToken exists if this is the user's first pinned root
            if (syncStateDao.getSyncState()?.changesStartPageToken == null) {
                val token = driveApi.getStartPageToken().startPageToken
                syncStateDao.upsert(
                    SyncStateEntity(
                        id = SyncStateEntity.SINGLETON_ID,
                        changesStartPageToken = token,
                        lastFullSyncEpochMs = System.currentTimeMillis(),
                        lastDeltaSyncEpochMs = System.currentTimeMillis(),
                        initialScanComplete = true
                    )
                )
            }

            DriveFolder(
                id = dto.id,
                parentId = entity.parentId,
                name = displayName,
                subfolderCount = 0,
                mediaCount = 0,
                coverThumbnailLink = null,
                coverItemId = null,
                modifiedTimeEpochMs = entity.modifiedTimeEpochMs,
                isPinned = true
            )
        }
    }

    suspend fun togglePinFolder(folder: DriveFolder): Boolean = withContext(Dispatchers.IO) {
        val currentlyPinned = pinnedRootDao.getAll().any { it.folderId == folder.id }
        if (currentlyPinned) {
            unpinRootFolder(folder.id)
            false
        } else {
            database.withTransaction {
                if (itemDao.getById(folder.id) == null) {
                    itemDao.upsert(
                        DriveItemEntity(
                            id = folder.id,
                            parentId = folder.parentId,
                            name = folder.name,
                            mimeType = DriveConstants.FOLDER_MIME_TYPE,
                            isFolder = true,
                            mediaType = "FOLDER",
                            sizeBytes = 0L,
                            createdTimeIso = null,
                            createdTimeEpochMs = folder.modifiedTimeEpochMs,
                            modifiedTimeIso = null,
                            modifiedTimeEpochMs = folder.modifiedTimeEpochMs,
                            thumbnailLink = folder.coverThumbnailLink,
                            width = null,
                            height = null,
                            rotation = null,
                            durationMillis = null,
                            cameraMake = null,
                            cameraModel = null,
                            lens = null,
                            aperture = null,
                            exposureTime = null,
                            isoSpeed = null,
                            focalLength = null,
                            dateTakenIso = null,
                            trashed = false
                        )
                    )
                }
                pinnedRootDao.upsert(
                    PinnedRootEntity(
                        folderId = folder.id,
                        displayName = folder.name,
                        pinnedAtEpochMs = System.currentTimeMillis(),
                        lastSyncedEpochMs = null
                    )
                )
            }
            confirmedEmptyFolderSyncEpochMs.remove(folder.id)
            true
        }
    }

    @Volatile
    var onDriveItemsRemoved: ((Collection<String>) -> Unit)? = null

    suspend fun unpinRootFolder(folderId: String) = withContext(Dispatchers.IO) {
        inflightSubtreeSyncJobs.remove(folderId)?.cancel()
        val removedIds = database.withTransaction {
            val beforeIds = itemDao.getAllItemIds().toHashSet()
            pinnedRootDao.deleteById(folderId)
            pruneUnreferencedDriveItemsLocked()
            val afterIds = itemDao.getAllItemIds().toHashSet()
            beforeIds.filter { it !in afterIds }
        }
        if (removedIds.isNotEmpty()) {
            onDriveItemsRemoved?.invoke(removedIds)
        }
        folderMediaCache.clear()
        subfoldersCache.clear()
        lastFolderSyncEpochMs.clear()
        confirmedEmptyFolderSyncEpochMs.clear()
    }

    suspend fun resetMetadataCache() = withContext(Dispatchers.IO) {
        inflightSubtreeSyncJobs.values.forEach { it.cancel() }
        inflightSubtreeSyncJobs.clear()
        database.withTransaction {
            itemDao.clearAll()
            syncStateDao.clear()
        }
        folderMediaCache.clear()
        subfoldersCache.clear()
        lastFolderSyncEpochMs.clear()
        confirmedEmptyFolderSyncEpochMs.clear()
        latestFolderParentById = emptyMap()
    }

    /** Clears all Google Drive metadata, pinned roots, Drive favorites, and caches on sign-out. */
    suspend fun clearDriveAccountData() = withContext(Dispatchers.IO) {
        inflightSubtreeSyncJobs.values.forEach { it.cancel() }
        inflightSubtreeSyncJobs.clear()
        database.withTransaction {
            itemDao.clearAll()
            pinnedRootDao.clearAll()
            syncStateDao.clear()
            database.galleryExtrasDao().clearDriveFavoriteItems()
        }
        folderMediaCache.clear()
        subfoldersCache.clear()
        lastFolderSyncEpochMs.clear()
        confirmedEmptyFolderSyncEpochMs.clear()
        latestFolderParentById = emptyMap()
        lastSyncErrorFlow.value = null
    }

    private suspend fun pruneUnreferencedDriveItemsLocked() {
        val remainingRoots = pinnedRootDao.getAll()
        if (remainingRoots.isEmpty()) {
            itemDao.clearAll()
            return
        }
        val reachable = HashSet<String>()
        for (root in remainingRoots) {
            reachable.addAll(itemDao.getSubtreeItemIds(root.folderId))
        }
        val allIds = itemDao.getAllItemIds()
        val orphanIds = allIds.filterNot { it in reachable }
        if (orphanIds.isNotEmpty()) {
            orphanIds.chunked(SQLITE_MAX_BIND_PARAMS).forEach { chunk ->
                itemDao.deleteByIds(chunk)
            }
        }
    }

    private suspend fun runInitialScanLocked() {
        val startToken = driveApi.getStartPageToken().startPageToken
        val pinnedRoots = pinnedRootDao.getAll()

        if (pinnedRoots.isNotEmpty()) {
            // Fetch all pinned root folder nodes in parallel for recursive breadcrumbs
            val rootEntities = supervisorScope {
                pinnedRoots.map { root ->
                    async(Dispatchers.IO) {
                        runCatching {
                            executeDriveApiWithRetry { driveApi.getFile(root.folderId) }
                        }.getOrNull()?.let { DriveMapper.dtoToEntity(it) }
                    }
                }.awaitAll().filterNotNull()
            }
            if (rootEntities.isNotEmpty()) {
                itemDao.upsertAll(rootEntities)
            }

            // Scan all pinned roots and nested subfolders concurrently with fault-isolated commits
            syncFolderTreesParallel(pinnedRoots.map { it.folderId }, markPinnedRootsSynced = true)

            database.withTransaction {
                pruneUnreferencedDriveItemsLocked()
            }
        }

        val now = System.currentTimeMillis()
        syncStateDao.upsert(
            SyncStateEntity(
                id = SyncStateEntity.SINGLETON_ID,
                changesStartPageToken = startToken,
                lastFullSyncEpochMs = now,
                lastDeltaSyncEpochMs = now,
                initialScanComplete = true
            )
        )
    }

    private suspend fun runDeltaSyncLocked(startPageToken: String) {
        val pinnedRootIds = pinnedRootDao.getAll().mapTo(HashSet()) { it.folderId }
        val knownFolderIds = itemDao.getAllFolderIds().toHashSet().apply { addAll(pinnedRootIds) }
        val knownItemIds = itemDao.getAllItemIds().toHashSet()

        var pageToken: String? = startPageToken
        var newStartPageToken: String? = null
        val pendingUpserts = mutableListOf<DriveItemEntity>()
        val removals = mutableListOf<String>()

        while (!pageToken.isNullOrBlank()) {
            val response = driveApi.listChanges(pageToken = pageToken)
            for (change in response.changes) {
                val fileDto = change.file
                if (change.removed || fileDto == null || fileDto.trashed) {
                    if (change.fileId in knownItemIds) {
                        removals.add(change.fileId)
                    }
                } else if (DriveMapper.isSupportedGalleryDto(fileDto)) {
                    val entity = DriveMapper.dtoToEntity(fileDto)
                    pendingUpserts.add(entity)
                }
            }
            if (!response.newStartPageToken.isNullOrBlank()) {
                newStartPageToken = response.newStartPageToken
            }
            pageToken = response.nextPageToken
        }

        // Only accept upserts whose parent is inside a pinned tree (resolving multi-level new folders)
        val acceptedUpserts = mutableListOf<DriveItemEntity>()
        val remaining = pendingUpserts.toMutableList()
        var progressed = true
        while (progressed && remaining.isNotEmpty()) {
            progressed = false
            val iter = remaining.iterator()
            while (iter.hasNext()) {
                val entity = iter.next()
                val inTrackedTree = entity.id in pinnedRootIds ||
                    (entity.parentId != null && entity.parentId in knownFolderIds)
                if (inTrackedTree) {
                    acceptedUpserts.add(entity)
                    if (entity.isFolder) knownFolderIds.add(entity.id)
                    iter.remove()
                    progressed = true
                }
            }
        }
        // If an item previously in our cache moved OUT of pinned roots, remove it cleanly
        for (movedOut in remaining) {
            if (movedOut.id in knownItemIds) {
                removals.add(movedOut.id)
            }
        }

        val now = System.currentTimeMillis()
        val deletedDriveIds = LinkedHashSet<String>()
        database.withTransaction {
            if (removals.isNotEmpty()) {
                val expandedRemovals = LinkedHashSet<String>(removals.size)
                for (id in removals) {
                    if (id in knownFolderIds) {
                        expandedRemovals.addAll(itemDao.getSubtreeItemIds(id))
                    } else {
                        expandedRemovals.add(id)
                    }
                }
                deletedDriveIds.addAll(expandedRemovals)
                expandedRemovals.chunked(SQLITE_MAX_BIND_PARAMS).forEach { chunk ->
                    itemDao.deleteByIds(chunk)
                }
            }
            if (acceptedUpserts.isNotEmpty()) {
                itemDao.upsertAll(acceptedUpserts)
            }
            val previous = syncStateDao.getSyncState()
            syncStateDao.upsert(
                SyncStateEntity(
                    id = SyncStateEntity.SINGLETON_ID,
                    changesStartPageToken = newStartPageToken ?: startPageToken,
                    lastFullSyncEpochMs = previous?.lastFullSyncEpochMs ?: now,
                    lastDeltaSyncEpochMs = now,
                    initialScanComplete = true
                )
            )
        }
        if (deletedDriveIds.isNotEmpty()) {
            onDriveItemsRemoved?.invoke(deletedDriveIds)
        }
    }

    private data class FolderSyncBatch(
        val folderId: String,
        val entities: List<DriveItemEntity>,
        val remoteIds: Set<String>
    )

    private data class RemoteFolderChildren(
        val batch: FolderSyncBatch,
        val childSubfolderIds: List<String>
    )

    private fun isRecentlyConfirmedEmpty(folderId: String, nowEpochMs: Long): Boolean {
        val verifiedAt = confirmedEmptyFolderSyncEpochMs[folderId] ?: return false
        return (nowEpochMs - verifiedAt) < CONFIRMED_EMPTY_FOLDER_COOLDOWN_MS
    }

    /**
     * Walks one or more Drive folder trees concurrently using fault-isolated `supervisorScope`
     * workers (so a single forbidden or transiently failing subfolder NEVER cancels sibling
     * folders!), bounded concurrency (5 in-flight requests to avoid Drive 429 bursts), and eager
     * Room flushes (`depth <= 1` and every 4 folders) so subfolder thumbnails pop in live!
     */
    private suspend fun syncFolderTreesParallel(
        rootFolderIds: List<String>,
        markPinnedRootsSynced: Boolean = true
    ) {
        if (rootFolderIds.isEmpty()) return
        val semaphore = Semaphore(MAX_CONCURRENT_FOLDER_SCANS)
        val visited = ConcurrentHashMap.newKeySet<String>()
        val pendingBatches = ConcurrentLinkedQueue<FolderSyncBatch>()
        val flushMutex = Mutex()
        val failuresByRoot = ConcurrentHashMap<String, AtomicInteger>()
        rootFolderIds.forEach { failuresByRoot[it] = AtomicInteger(0) }

        suspend fun walkFolder(rootOriginId: String, folderId: String, depth: Int) {
            if (depth >= MAX_FOLDER_DEPTH || !visited.add(folderId)) return
            val remote = try {
                semaphore.withPermit {
                    fetchFolderChildrenRemote(folderId)
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (e: Exception) {
                // Auth exceptions abort the sync cleanly; per-folder errors are isolated so siblings keep loading
                if (e is com.luminagallery.drive.data.remote.auth.DriveAuthException) throw e
                failuresByRoot[rootOriginId]?.incrementAndGet()
                return
            }

            if (remote.batch.entities.isEmpty()) {
                confirmedEmptyFolderSyncEpochMs[folderId] = System.currentTimeMillis()
            } else {
                confirmedEmptyFolderSyncEpochMs.remove(folderId)
            }

            pendingBatches.add(remote.batch)
            // Flush root & direct child subfolders immediately so album covers & counts paint fast!
            if (depth <= 1 || pendingBatches.size >= FOLDER_DB_FLUSH_BATCH_SIZE) {
                flushPendingBatches(pendingBatches, flushMutex)
            }
            if (remote.childSubfolderIds.isNotEmpty()) {
                supervisorScope {
                    remote.childSubfolderIds.forEach { childId ->
                        launch(Dispatchers.IO) {
                            walkFolder(rootOriginId, childId, depth + 1)
                        }
                    }
                }
            }
        }

        supervisorScope {
            rootFolderIds.forEach { rootId ->
                launch(Dispatchers.IO) {
                    walkFolder(rootOriginId = rootId, folderId = rootId, depth = 0)
                }
            }
        }

        flushPendingBatches(pendingBatches, flushMutex)
        if (markPinnedRootsSynced) {
            val now = System.currentTimeMillis()
            for (rootId in rootFolderIds) {
                // Only stamp root as fully synced when zero folders in its subtree failed!
                if ((failuresByRoot[rootId]?.get() ?: 0) == 0) {
                    pinnedRootDao.updateLastSynced(rootId, now)
                }
            }
        }
    }

    private suspend fun flushPendingBatches(
        queue: ConcurrentLinkedQueue<FolderSyncBatch>,
        flushMutex: Mutex
    ) {
        flushMutex.withLock {
            if (queue.isEmpty()) return
            val drained = ArrayList<FolderSyncBatch>(queue.size.coerceAtLeast(4))
            while (true) {
                val next = queue.poll() ?: break
                drained.add(next)
            }
            if (drained.isNotEmpty()) {
                persistFolderBatches(drained)
            }
        }
    }

    private suspend fun fetchFolderChildrenRemote(folderId: String): RemoteFolderChildren {
        val escapedId = folderId.replace("'", "\\'")
        val query = "'$escapedId' in parents and trashed = false"
        // Omit server-side orderBy so Google Drive uses its fastest index path; Room sorts locally.
        val dtos = fetchAllPages(query = query, orderBy = null)
        val supported = dtos.filter(DriveMapper::isSupportedGalleryDto)
        val entities = supported.map { DriveMapper.dtoToEntity(it, fallbackParentId = folderId) }
        val remoteIds = entities.mapTo(HashSet(entities.size)) { it.id }
        val childSubfolderIds = entities.filter { it.isFolder }.map { it.id }
        return RemoteFolderChildren(
            batch = FolderSyncBatch(
                folderId = folderId,
                entities = entities,
                remoteIds = remoteIds
            ),
            childSubfolderIds = childSubfolderIds
        )
    }

    private suspend fun persistFolderBatches(batches: List<FolderSyncBatch>) {
        if (batches.isEmpty()) return
        val now = System.currentTimeMillis()
        database.withTransaction {
            val allStaleWithDescendants = LinkedHashSet<String>()
            val allEntitiesToUpsert = ArrayList<DriveItemEntity>()
            for (batch in batches) {
                val existingChildIds = itemDao.getChildIdsInParent(batch.folderId)
                val staleIds = existingChildIds.filterNot { it in batch.remoteIds }
                for (staleId in staleIds) {
                    allStaleWithDescendants.addAll(itemDao.getSubtreeItemIds(staleId))
                }
                if (batch.entities.isNotEmpty()) {
                    allEntitiesToUpsert.addAll(batch.entities)
                }
            }
            if (allStaleWithDescendants.isNotEmpty()) {
                allStaleWithDescendants.chunked(SQLITE_MAX_BIND_PARAMS).forEach { chunk ->
                    itemDao.deleteByIds(chunk)
                }
            }
            if (allEntitiesToUpsert.isNotEmpty()) {
                itemDao.upsertAll(allEntitiesToUpsert)
            }
        }
        for (batch in batches) {
            lastFolderSyncEpochMs[batch.folderId] = now
        }
    }

    private suspend fun <T> executeDriveApiWithRetry(
        maxAttempts: Int = 3,
        block: suspend () -> T
    ): T {
        var attempt = 0
        var lastErr: Throwable? = null
        while (attempt < maxAttempts) {
            if (attempt > 0) {
                delay(if (attempt == 1) 400L else 1_100L)
            }
            try {
                return block()
            } catch (ce: CancellationException) {
                throw ce
            } catch (e: Throwable) {
                lastErr = e
                if (!isTransientDriveError(e) || attempt == maxAttempts - 1) {
                    throw e
                }
            }
            attempt++
        }
        throw lastErr ?: IOException("Drive API request failed")
    }

    /**
     * Exhaustive pagination loop across `nextPageToken` so folders with 1,000+ or 50,000+
     * items are indexed completely without truncation, with automatic retry on transient
     * Google Drive 429 rate-limit / 5xx errors.
     */
    private suspend fun fetchAllPages(
        query: String,
        orderBy: String?,
        fields: String = DriveConstants.FILES_LIST_FIELDS
    ): List<DriveFileDto> {
        val results = mutableListOf<DriveFileDto>()
        var nextPageToken: String? = null
        do {
            val response = executeDriveApiWithRetry {
                driveApi.listFiles(
                    query = query,
                    fields = fields,
                    pageSize = DriveConstants.DEFAULT_PAGE_SIZE,
                    pageToken = nextPageToken,
                    orderBy = orderBy
                )
            }
            results.addAll(response.files)
            nextPageToken = response.nextPageToken
        } while (!nextPageToken.isNullOrBlank())
        return results
    }

    internal companion object {
        const val MAX_CONCURRENT_FOLDER_SCANS = 5
        const val FOLDER_DB_FLUSH_BATCH_SIZE = 4
        const val MAX_FOLDER_DEPTH = 32
        const val SQLITE_MAX_BIND_PARAMS = 450
        const val SILENT_FOLDER_SYNC_COOLDOWN_MS = 120_000L
        const val CONFIRMED_EMPTY_FOLDER_COOLDOWN_MS = 30L * 60L * 1000L

        /**
         * Computes deep recursive cover thumbnails, up-to-4 Samsung collage covers, & total media counts
         * across arbitrary nested Drive folder depths in O(V+E) time.
         *
         * Collage tile order matches `sharedDriveSubfoldersByParent` (`name.lowercase()` ascending)
         * 1-to-1, with at most 1 cover per direct subfolder so expanding tiles land straight onto
         * their exact child folder cards inside `FolderScreen`.
         */
        internal fun computeFolderRollups(
            folders: List<LightFolderRow>,
            mediaSummaries: List<ParentCoverSummaryRow>,
            gridColumns: Int = 3
        ): Map<String, FolderRollup> {
            val childrenByParent = HashMap<String, MutableList<String>>(folders.size)
            val folderNameById = HashMap<String, String>(folders.size)
            val allFolderIds = HashSet<String>(folders.size + mediaSummaries.size)

            for (folder in folders) {
                allFolderIds.add(folder.id)
                folderNameById[folder.id] = folder.name
                val p = folder.parentId
                if (!p.isNullOrBlank()) {
                    allFolderIds.add(p)
                    childrenByParent.getOrPut(p) { mutableListOf() }.add(folder.id)
                }
            }

            val directMediaByParent = HashMap<String, ParentCoverSummaryRow>(mediaSummaries.size)
            for (summary in mediaSummaries) {
                allFolderIds.add(summary.parentId)
                directMediaByParent[summary.parentId] = summary
            }

            val memo = HashMap<String, FolderRollup>(allFolderIds.size)
            val visiting = HashSet<String>()

            fun dfs(folderId: String): FolderRollup {
                memo[folderId]?.let { return it }
                if (!visiting.add(folderId)) {
                    return FolderRollup(0, 0, null, null, false, 0L, Long.MIN_VALUE, emptyList())
                }

                val direct = directMediaByParent[folderId]
                var totalMedia = direct?.mediaCount ?: 0
                var bestCoverId = direct?.coverItemId
                var bestCoverLink = direct?.coverThumbnailLink
                var bestIsVideo = direct?.coverMediaType == MediaType.VIDEO.name
                var bestSizeBytes = direct?.coverSizeBytes ?: 0L
                var bestScore = direct?.latestEpochMs ?: Long.MIN_VALUE

                val directPreview = direct?.coverItemId?.let { id ->
                    AlbumCoverPreview(
                        itemId = id,
                        thumbnailLink = direct.coverThumbnailLink,
                        isLocal = false,
                        isVideo = direct.coverMediaType == MediaType.VIDEO.name,
                        sizeBytes = direct.coverSizeBytes,
                        sourceAlbumId = null,
                        isNestedCollage = false
                    )
                }

                val childFolders = childrenByParent[folderId].orEmpty()
                    .sortedBy { folderNameById[it].orEmpty().lowercase() }
                val childRollupById = HashMap<String, FolderRollup>(childFolders.size)

                for (childId in childFolders) {
                    val childRollup = dfs(childId)
                    childRollupById[childId] = childRollup
                    totalMedia += childRollup.totalMediaCount
                    if (childRollup.coverItemId != null && childRollup.coverScore > bestScore) {
                        bestScore = childRollup.coverScore
                        bestCoverId = childRollup.coverItemId
                        bestCoverLink = childRollup.coverThumbnailLink
                        bestIsVideo = childRollup.coverIsVideo
                        bestSizeBytes = childRollup.coverSizeBytes
                    }
                }

                // 1 cover per direct subfolder matched to the visual top-left 2x2 block of `gridColumns`
                val previews = com.luminagallery.drive.domain.model.AlbumCoverGridMath.selectSpatialCovers(
                    items = childFolders,
                    columns = gridColumns
                ) { childId ->
                    val childRollup = childRollupById[childId] ?: return@selectSpatialCovers null
                    val childIsCollage = childRollup.directSubfolderCount > 0 && childRollup.previewCovers.size >= 2
                    if (childIsCollage) {
                        childRollup.previewCovers.first().copy(
                            sourceAlbumId = childId,
                            isNestedCollage = true
                        )
                    } else {
                        childRollup.coverItemId?.let { id ->
                            AlbumCoverPreview(
                                itemId = id,
                                thumbnailLink = childRollup.coverThumbnailLink,
                                isLocal = false,
                                isVideo = childRollup.coverIsVideo,
                                sizeBytes = childRollup.coverSizeBytes,
                                sourceAlbumId = childId,
                                isNestedCollage = false
                            )
                        }
                    }
                }.toMutableList()
                // Only add direct folder cover when < 2 subfolder covers exist (keeps 2/3-subfolder splits exact!)
                if (directPreview != null && previews.size < 2) {
                    if (previews.none { it.itemId == directPreview.itemId }) {
                        previews.add(directPreview)
                    }
                }

                visiting.remove(folderId)
                return FolderRollup(
                    directSubfolderCount = childFolders.size,
                    totalMediaCount = totalMedia,
                    coverItemId = bestCoverId,
                    coverThumbnailLink = bestCoverLink,
                    coverIsVideo = bestIsVideo,
                    coverSizeBytes = bestSizeBytes,
                    coverScore = bestScore,
                    previewCovers = previews
                ).also { memo[folderId] = it }
            }

            for (id in allFolderIds) {
                dfs(id)
            }
            return memo
        }

        internal fun isTransientDriveError(error: Throwable?): Boolean {
            if (error == null) return false
            if (error is com.luminagallery.drive.data.remote.auth.DriveAuthException) return false
            if (error is IOException) return true
            if (error is HttpException) {
                val code = error.code()
                if (code == 429 || code == 500 || code == 502 || code == 503 || code == 504) return true
                // Google Drive often returns HTTP 403 with userRateLimitExceeded / rateLimitExceeded
                if (code == 403) {
                    val body = runCatching { error.response()?.errorBody()?.string() }.getOrNull().orEmpty()
                    if (body.contains("rateLimit", ignoreCase = true) ||
                        body.contains("quota", ignoreCase = true)
                    ) {
                        return true
                    }
                }
            }
            return false
        }

        /**
         * Traverses the cached folder tree rooted at [rootIds] and returns all reachable folder IDs
         * that currently have zero children (neither child folders nor child media) in Room.
         * Used to automatically heal partially-synced Drive trees where subfolder shells exist
         * without their photos or cover thumbnails!
         */
        internal fun findEmptyLeafFolderIdsInSubtrees(
            rootIds: Collection<String>,
            allFolders: List<LightFolderRow>,
            nonEmptyParentIds: Set<String>
        ): List<String> {
            if (rootIds.isEmpty()) return emptyList()
            val childrenByParent = HashMap<String, MutableList<String>>(allFolders.size)
            for (f in allFolders) {
                val p = f.parentId ?: continue
                childrenByParent.getOrPut(p) { mutableListOf() }.add(f.id)
            }
            val visited = HashSet<String>()
            val queue = ArrayDeque<String>()
            for (rootId in rootIds) {
                if (visited.add(rootId)) queue.add(rootId)
            }
            val emptyLeaves = ArrayList<String>()
            while (queue.isNotEmpty()) {
                val cur = queue.removeFirst()
                val childFolders = childrenByParent[cur].orEmpty()
                if (childFolders.isEmpty() && cur !in nonEmptyParentIds) {
                    emptyLeaves.add(cur)
                } else {
                    for (childId in childFolders) {
                        if (visited.add(childId)) queue.add(childId)
                    }
                }
            }
            return emptyLeaves
        }

        internal fun shouldUseDeltaSync(
            forceFullRescan: Boolean,
            initialScanComplete: Boolean,
            changesStartPageToken: String?
        ): Boolean = !forceFullRescan && initialScanComplete && !changesStartPageToken.isNullOrBlank()

        /**
         * O(N) linear merge of two already descending-by-timestamp media lists (e.g. local + Drive
         * videos or recent items) with blocked-folder filtering and optional prefix limit — avoids
         * allocating intermediate combined arrays and running O(N log N) TimSort on every screen open!
         */
        internal fun mergeSortedMediaDesc(
            first: List<MediaItem>,
            second: List<MediaItem>,
            blockedIds: Set<String> = emptySet(),
            limit: Int = Int.MAX_VALUE
        ): List<MediaItem> {
            if (limit <= 0 || (first.isEmpty() && second.isEmpty())) return emptyList()
            val maxSize = minOf(first.size + second.size, limit)
            val out = ArrayList<MediaItem>(maxSize.coerceAtMost(512))
            var i = 0
            var j = 0
            while (out.size < limit && (i < first.size || j < second.size)) {
                while (i < first.size && first[i].parentId in blockedIds) i++
                while (j < second.size && second[j].parentId in blockedIds) j++
                if (i >= first.size && j >= second.size) break
                val takeFirst = when {
                    j >= second.size -> true
                    i >= first.size -> false
                    else -> first[i].createdTimeEpochMs >= second[j].createdTimeEpochMs
                }
                if (takeFirst) {
                    out.add(first[i++])
                } else {
                    out.add(second[j++])
                }
            }
            return out
        }
    }
}
