package com.luminagallery.drive

import android.content.Context
import androidx.compose.runtime.staticCompositionLocalOf
import coil3.ImageLoader
import com.luminagallery.drive.data.local.GalleryDatabase
import com.luminagallery.drive.data.local.HiddenLockedFolderManager
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.remote.DriveApiService
import com.luminagallery.drive.data.remote.NetworkModule
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.remote.auth.CredentialStore
import com.luminagallery.drive.data.remote.auth.DriveAuthInterceptor
import com.luminagallery.drive.data.remote.auth.ServiceAccountTokenManager
import com.luminagallery.drive.data.repository.AlbumOrganizationRepository
import com.luminagallery.drive.data.repository.AppUpdateManager
import com.luminagallery.drive.data.repository.CloudProfileSyncManager
import com.luminagallery.drive.data.repository.CoilCacheManager
import com.luminagallery.drive.data.repository.CollagePdfCreator
import com.luminagallery.drive.data.repository.GalleryExtrasRepository
import com.luminagallery.drive.data.repository.GalleryRepository
import com.luminagallery.drive.data.repository.LocalFileOperationsManager
import com.luminagallery.drive.data.repository.MediaExportManager
import com.luminagallery.drive.data.repository.MotionPhotoDetector
import com.luminagallery.drive.data.repository.OcrIndexerManager
import com.luminagallery.drive.data.repository.OfflineMediaManager
import com.luminagallery.drive.data.repository.VideoTrimmer
import com.luminagallery.drive.data.repository.ai.AiModelPackManager
import com.luminagallery.drive.data.repository.ai.AiModelPackState
import com.luminagallery.drive.data.repository.sync.SmartScanScheduler
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.sync.DriveSyncScheduler
import com.luminagallery.drive.domain.usecase.ExportMediaUseCase
import com.luminagallery.drive.domain.usecase.ManageRootsUseCase
import com.luminagallery.drive.domain.usecase.SyncGalleryUseCase
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient

class AppContainer(context: Context) {
    val appContext: Context = context.applicationContext
    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    val json: Json = NetworkModule.createJson()
    val credentialStore: CredentialStore = CredentialStore(appContext, json)
    val tokenManager: ServiceAccountTokenManager = ServiceAccountTokenManager(appContext, credentialStore)
    val authInterceptor: DriveAuthInterceptor = DriveAuthInterceptor(tokenManager)
    val okHttpClient: OkHttpClient = NetworkModule.createOkHttpClient(authInterceptor)
    val driveApiService: DriveApiService = NetworkModule.createDriveApiService(okHttpClient, json)
    val networkMonitor: NetworkMonitor = NetworkMonitor(appContext)

    val database: GalleryDatabase = GalleryDatabase.build(appContext)
    val hiddenLockedFolderManager: HiddenLockedFolderManager = HiddenLockedFolderManager(appContext)
    val localMediaRepository: LocalMediaRepository = LocalMediaRepository(
        context = appContext,
        extrasDao = database.galleryExtrasDao(),
        hiddenFolderManager = hiddenLockedFolderManager
    )
    val preferencesManager: PreferencesManager = PreferencesManager(appContext)

    val coilCacheManager: CoilCacheManager = CoilCacheManager(
        context = appContext,
        okHttpClient = okHttpClient,
        driveApi = driveApiService,
        database = database,
        initialMaxCacheMb = PreferencesManager.DEFAULT_CACHE_MB
    )

    init {
        // Apply custom cache size asynchronously without blocking cold startup on the main thread
        appScope.launch {
            val savedCacheMb = runCatching {
                preferencesManager.getCurrentPreferences().maxCacheSizeMb
            }.getOrDefault(PreferencesManager.DEFAULT_CACHE_MB)
            if (savedCacheMb != PreferencesManager.DEFAULT_CACHE_MB) {
                coilCacheManager.updateMaxCacheSizeMb(savedCacheMb)
            }
            runCatching { galleryExtrasRepository.discoverAndRegisterHiddenLockedFolders() }
        }
    }

    val galleryRepository: GalleryRepository = GalleryRepository(
        database = database,
        driveApi = driveApiService,
        networkMonitor = networkMonitor,
        albumGridColumnsFlow = preferencesManager.preferencesFlow
            .map { it.albumGridColumns }
            .distinctUntilChanged()
    )

    val galleryExtrasRepository: GalleryExtrasRepository = GalleryExtrasRepository(
        database = database,
        localMediaRepository = localMediaRepository,
        hiddenFolderManager = hiddenLockedFolderManager
    )

    val albumOrganizationRepository: AlbumOrganizationRepository = AlbumOrganizationRepository(
        database = database,
        localMediaRepository = localMediaRepository,
        galleryRepository = galleryRepository,
        extrasRepository = galleryExtrasRepository,
        preferencesManager = preferencesManager
    )

    val mediaExportManager: MediaExportManager = MediaExportManager(
        context = appContext,
        driveApi = driveApiService
    )

    val offlineMediaManager: OfflineMediaManager = OfflineMediaManager(
        context = appContext,
        database = database,
        driveApi = driveApiService
    )

    val motionPhotoDetector: MotionPhotoDetector = MotionPhotoDetector(appContext)

    val localFileOperationsManager: LocalFileOperationsManager = LocalFileOperationsManager(
        context = appContext,
        driveApi = driveApiService,
        offlineMediaManager = offlineMediaManager
    )

    val videoTrimmer: VideoTrimmer = VideoTrimmer(
        context = appContext,
        driveApi = driveApiService,
        offlineMediaManager = offlineMediaManager
    )

    val appUpdateManager: AppUpdateManager = AppUpdateManager(
        context = appContext,
        preferencesManager = preferencesManager,
        networkMonitor = networkMonitor
    )

    val ocrIndexerManager: OcrIndexerManager = OcrIndexerManager(
        context = appContext,
        database = database,
        driveApi = driveApiService,
        offlineMediaManager = offlineMediaManager
    )

    val smartRecognitionManager: SmartRecognitionManager = SmartRecognitionManager(
        context = appContext,
        database = database,
        localMediaRepository = localMediaRepository,
        offlineMediaManager = offlineMediaManager,
        preferencesManager = preferencesManager,
        okHttpClient = okHttpClient,
        driveApi = driveApiService,
        networkMonitor = networkMonitor
    )

    val aiModelPackManager: AiModelPackManager = AiModelPackManager(
        context = appContext,
        networkMonitor = networkMonitor,
        onModelsUpdated = {
            smartRecognitionManager.onFlagshipModelPackUpdated()
        },
        onAdaFaceUpdated = smartRecognitionManager::onAdaFaceUpdated,
        onLvFaceUpdated = smartRecognitionManager::onLvFaceUpdated
    )

    // WorkManager's configuration reads LuminaApplication.container, so start after assignment.
    fun startRecognitionSettings() {
        val preferences = preferencesManager.preferencesFlow
        aiModelPackManager.observeOptionalPack(
            true,
            kotlinx.coroutines.flow.flowOf(smartRecognitionManager.isQwenDeviceEligible())
        )
        aiModelPackManager.observeOptionalPack(
            false,
            combine(
                preferences.map { it.adaFaceEnabled != false },
                aiModelPackManager.state
            ) { enabled, _ -> enabled && !smartRecognitionManager.isAdaFace101Active() }
        )
        aiModelPackManager.observeLvFacePack(
            combine(
                preferences.map { it.lvFaceVerifierEnabled },
                aiModelPackManager.state
            ) { enabled, _ ->
                enabled && smartRecognitionManager.isAdaFace101Active() && smartRecognitionManager.isLvFaceDeviceEligible()
            }
        )

        // Scrub any already-resolved Qwen queue rows on startup (~40 ms, zero VLM) so the queue
        // count always reflects only genuinely ambiguous photos.
        appScope.launch {
            runCatching { smartRecognitionManager.pruneAllResolvedPendingVlmReviews() }
        }

        // A viewer rescan can enqueue a review without ever starting the library scan worker.
        // Schedule before the charger is connected. WorkManager waits for the constraint.
        appScope.launch {
            combine(
                preferences.map { it.qwenSceneReasoningEnabled to it.qwenChargingOnly }.distinctUntilChanged(),
                aiModelPackManager.qwenState.map { it is AiModelPackState.Ready }.distinctUntilChanged(),
                combine(
                    smartRecognitionManager.offlineReviewWork.distinctUntilChanged(),
                    smartRecognitionManager.driveOnlyReviewWork.distinctUntilChanged()
                ) { offline, driveOnly -> offline to driveOnly }.distinctUntilChanged(),
                smartRecognitionManager.progress.map { it.isPausedByUser || it.isIndexing }.distinctUntilChanged()
            ) { (enabled, charging), ready, (offlinePending, drivePending), busy ->
                if (enabled && ready && !busy) Triple(charging, offlinePending, drivePending) else null
            }.distinctUntilChanged().collect { request ->
                val (chargingOnly, offlinePending, drivePending) = request ?: return@collect
                if (offlinePending || smartRecognitionManager.hasPendingQwenReviewsForCharging()) {
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        appContext,
                        requireCharging = chargingOnly || !offlinePending,
                        keepExisting = true
                    )
                }
                if (drivePending) {
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        appContext,
                        requireCharging = chargingOnly,
                        requireWifi = true,
                        keepExisting = true
                    )
                }
            }
        }
    }

    init {
        // Immediately scrub AI recognition caches when local or Google Drive items are trashed/deleted/unpinned
        localMediaRepository.onItemsRemovedFromActiveLibrary = { removedIds ->
            appScope.launch {
                runCatching { smartRecognitionManager.purgeItemIdsFromCache(removedIds) }
            }
        }
        galleryRepository.onDriveItemsRemoved = { removedIds ->
            appScope.launch {
                runCatching { smartRecognitionManager.purgeItemIdsFromCache(removedIds.toList()) }
            }
        }
        // Immediately scrub cached faces & object tags whenever an album is locked or hidden
        appScope.launch {
            galleryExtrasRepository.excludedAlbumIdsFlow
                .drop(1)
                .collect {
                    runCatching { smartRecognitionManager.purgeBlockedItemsFromCache() }
                    runCatching { ocrIndexerManager.purgeBlockedOcrEntries(localMediaRepository.getCachedAllMedia()) }
                }
        }
    }

    val collagePdfCreator: CollagePdfCreator = CollagePdfCreator(
        context = appContext,
        driveApi = driveApiService,
        offlineMediaManager = offlineMediaManager
    )

    val syncGalleryUseCase: SyncGalleryUseCase = SyncGalleryUseCase(galleryRepository)
    val manageRootsUseCase: ManageRootsUseCase = ManageRootsUseCase(galleryRepository)
    val exportMediaUseCase: ExportMediaUseCase = ExportMediaUseCase(mediaExportManager)

    val cloudProfileSyncManager: CloudProfileSyncManager = CloudProfileSyncManager(
        database = database,
        localMediaRepository = localMediaRepository,
        preferencesManager = preferencesManager,
        credentialStore = credentialStore,
        tokenManager = tokenManager,
        networkMonitor = networkMonitor,
        okHttpClient = okHttpClient,
        json = json,
        onPinnedRootsRestored = {
            syncGalleryUseCase.syncDeltaOrInitial(forceFullRescan = false, waitIfBusy = true)
        },
        onPreferencesRestored = { restored ->
            coilCacheManager.updateMaxCacheSizeMb(restored.maxCacheSizeMb)
            DriveSyncScheduler.setBackgroundSyncEnabled(appContext, restored.backgroundSyncEnabled)
        },
        onSavedPeopleRestored = {
            // Dispatch asynchronously so CloudProfileSyncManager.syncMutex never blocks waiting on
            // SmartRecognitionManager.scanMutex during an active library scan!
            appScope.launch {
                runCatching { smartRecognitionManager.reconcileSavedMemoriesNow() }
            }
        },
        onSavedPeopleCleared = {
            appScope.launch {
                runCatching { smartRecognitionManager.clearRememberedClustersAfterCloudReset() }
            }
        }
    )

    init {
        // Warm all shared in-memory repository snapshots on background IO right after launch
        // so tapping Drive albums, People, Favorites, Videos, Recent, or Search is 0ms Frame-0 instant!
        appScope.launch {
            localMediaRepository.warmCaches()
            galleryExtrasRepository.warmCaches()
            galleryRepository.warmCaches()
            albumOrganizationRepository.warmCaches()
            smartRecognitionManager.warmCaches()
        }
    }
}

val LocalAppContainer = staticCompositionLocalOf<AppContainer> {
    error("LocalAppContainer not provided")
}

val LocalGalleryImageLoader = staticCompositionLocalOf<ImageLoader> {
    error("LocalGalleryImageLoader not provided")
}
