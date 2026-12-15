package com.luminagallery.drive.ui.screens.settings

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import androidx.compose.runtime.Immutable
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.luminagallery.drive.AppContainer
import com.luminagallery.drive.data.local.CrashLogRecorder
import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.local.entity.IgnoredFaceSignatureEntity
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.remote.auth.CredentialStore
import com.luminagallery.drive.data.remote.auth.ServiceAccountTokenManager
import com.luminagallery.drive.data.repository.AppUpdateManager
import com.luminagallery.drive.data.repository.AppUpdateState
import com.luminagallery.drive.data.repository.CloudProfileSyncManager
import com.luminagallery.drive.data.repository.CloudProfileSyncStatus
import com.luminagallery.drive.data.repository.CoilCacheManager
import com.luminagallery.drive.data.repository.GalleryExtrasRepository
import com.luminagallery.drive.data.repository.GalleryRepository
import com.luminagallery.drive.data.repository.OcrIndexProgress
import com.luminagallery.drive.data.repository.OcrIndexerManager
import com.luminagallery.drive.data.repository.OfflineMediaManager
import com.luminagallery.drive.data.repository.ai.AiEngineDiagnostics
import com.luminagallery.drive.data.repository.ai.AiModelPackManager
import com.luminagallery.drive.data.repository.ai.AiModelPackState
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SmartIndexProgress
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.sync.DriveSyncScheduler
import com.luminagallery.drive.data.repository.sync.SmartScanScheduler
import com.luminagallery.drive.domain.model.AlbumSortMode
import com.luminagallery.drive.domain.model.MainTab
import com.luminagallery.drive.domain.model.NetworkState
import com.luminagallery.drive.domain.model.ServiceAccountState
import com.luminagallery.drive.domain.model.StorageStats
import com.luminagallery.drive.domain.model.SyncStatus
import com.luminagallery.drive.domain.model.ThemeMode
import com.luminagallery.drive.domain.model.UserPreferences
import com.luminagallery.drive.domain.usecase.SyncGalleryUseCase
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

@Immutable
data class SettingsUiState(
    val serviceAccountState: ServiceAccountState = ServiceAccountState.NotConfigured,
    val preferences: UserPreferences = UserPreferences(),
    val storageStats: StorageStats = StorageStats(
        diskCacheUsedBytes = 0L,
        maxCacheLimitMb = PreferencesManager.DEFAULT_CACHE_MB,
        cachedMediaCount = 0,
        cachedFolderCount = 0
    ),
    val syncStatus: SyncStatus = SyncStatus(),
    val cloudProfileSyncStatus: CloudProfileSyncStatus = CloudProfileSyncStatus(),
    val networkState: NetworkState = NetworkState(),
    val hiddenAlbumCount: Int = 0,
    val ignoredCleanOutCount: Int = 0,
    val offlinePinnedCount: Int = 0,
    val offlinePinnedBytes: Long = 0L,
    val isClearingCache: Boolean = false,
    val smartProgress: SmartIndexProgress = SmartIndexProgress(),
    val ocrProgress: OcrIndexProgress = OcrIndexProgress(),
    val recognizedPeopleCount: Int = 0,
    val recognizedPetsCount: Int = 0,
    val ocrIndexedPhotoCount: Int = 0,
    val aiDiagnostics: AiEngineDiagnostics = AiEngineDiagnostics(),
    val ignoredSignatures: List<IgnoredFaceSignatureEntity> = emptyList(),
    val isOptimizingPeople: Boolean = false,
    val isQwenDeviceEligible: Boolean = false,
    val pendingVlmReviewCount: Int = 0,
    val isQwenReviewRunning: Boolean = false,
    val qwenReviewStatus: String? = null,
    val lastCrashReport: String? = null,
    val snackbarMessage: String? = null
)

class SettingsViewModel(
    private val appContext: Context,
    private val credentialStore: CredentialStore,
    private val tokenManager: ServiceAccountTokenManager,
    private val preferencesManager: PreferencesManager,
    private val coilCacheManager: CoilCacheManager,
    private val repository: GalleryRepository,
    private val extrasRepository: GalleryExtrasRepository,
    private val offlineMediaManager: OfflineMediaManager,
    private val appUpdateManager: AppUpdateManager,
    private val cloudProfileSyncManager: CloudProfileSyncManager,
    private val smartRecognitionManager: SmartRecognitionManager,
    private val aiModelPackManager: AiModelPackManager,
    private val ocrIndexerManager: OcrIndexerManager,
    private val syncUseCase: SyncGalleryUseCase,
    private val networkMonitor: NetworkMonitor
) : ViewModel() {

    val updateState: StateFlow<AppUpdateState> = appUpdateManager.state
    val aiModelPackState: StateFlow<AiModelPackState> = aiModelPackManager.state
    val qwenModelPackState: StateFlow<AiModelPackState> = aiModelPackManager.qwenState

    private val qwenDeviceEligible: Boolean = smartRecognitionManager.isQwenDeviceEligible()
    private val isClearingCacheFlow = MutableStateFlow(false)
    private val isOptimizingPeopleFlow = MutableStateFlow(false)
    private val aiDiagnosticsFlow = MutableStateFlow(AiEngineDiagnostics())
    private val lastCrashReportFlow = MutableStateFlow<String?>(null)
    private val snackbarFlow = MutableStateFlow<String?>(null)
    private val isAdaFaceBusy = java.util.concurrent.atomic.AtomicBoolean(false)

    private val storageStatsFlow = combine(
        coilCacheManager.diskUsageBytesFlow,
        preferencesManager.preferencesFlow,
        repository.observeCachedMediaCount(),
        repository.observeCachedFolderCount()
    ) { diskBytes, prefs, mediaCount, folderCount ->
        StorageStats(
            diskCacheUsedBytes = diskBytes,
            maxCacheLimitMb = prefs.maxCacheSizeMb,
            cachedMediaCount = mediaCount,
            cachedFolderCount = folderCount
        )
    }

    private val extrasCountsFlow = combine(
        extrasRepository.hiddenAlbumIdsFlow,
        extrasRepository.ignoredCleanOutIdsFlow,
        offlineMediaManager.offlineItemsFlow
    ) { hidden, ignored, offlineList ->
        ExtrasSummary(hidden.size, ignored.size, offlineList.size, offlineList.sumOf { it.sizeBytes })
    }

    private val localStatusFlow = combine(
        repository.syncStatusFlow,
        networkMonitor.networkState,
        extrasCountsFlow,
        isClearingCacheFlow,
        snackbarFlow
    ) { sync, net, summary, clearing, snack ->
        SettingsLocalStatus(
            syncStatus = sync,
            networkState = net,
            hiddenAlbumCount = summary.hiddenCount,
            ignoredCleanOutCount = summary.ignoredCount,
            offlineCount = summary.offlineCount,
            offlineBytes = summary.offlineBytes,
            isClearingCache = clearing,
            snackbarMessage = snack
        )
    }

    private val smartStatusFlow = combine(
        smartRecognitionManager.progress,
        combine(
            smartRecognitionManager.allPersonsFlow,
            preferencesManager.preferencesFlow
        ) { persons, prefs -> persons to prefs.skipYoungChildrenInPeople },
        smartRecognitionManager.allActiveLightFacesFlow,
        ocrIndexerManager.progress,
        extrasRepository.ocrTextMapFlow
    ) { smartProg, (persons, skipYoungChildren), faces, ocrProg, ocrMap ->
        val photoCountByPerson = HashMap<String, MutableSet<String>>(persons.size)
        for (f in faces) {
            val pid = f.personId ?: continue
            photoCountByPerson.getOrPut(pid) { HashSet() }.add(f.itemId)
        }
        var peopleCount = 0
        var petsCount = 0
        for (p in persons) {
            if (p.isHidden) continue
            if (skipYoungChildren && p.isInfantOrToddler && p.name.isBlank() && !p.isFavorite) continue
            val count = photoCountByPerson[p.personId]?.size ?: 0
            if (count <= 0) continue
            if (!PetRecognitionEngine.shouldDisplayCluster(p.entityKind, count, p.name.isNotBlank(), p.isFavorite)) {
                continue
            }
            if (p.isPet) petsCount++ else peopleCount++
        }
        SettingsAiStatus(
            smartProgress = smartProg,
            ocrProgress = ocrProg,
            peopleCount = peopleCount,
            petsCount = petsCount,
            ocrIndexedCount = ocrMap.size
        )
    }

    private val qwenStatusFlow = combine(
        smartRecognitionManager.pendingVlmReviewCountFlow,
        smartRecognitionManager.isQwenReviewRunningFlow,
        smartRecognitionManager.qwenReviewStatusFlow
    ) { pendingCount, isRunning, statusText ->
        Triple(pendingCount, isRunning, statusText)
    }

    val uiState: StateFlow<SettingsUiState> = combine(
        credentialStore.state,
        preferencesManager.preferencesFlow,
        storageStatsFlow,
        localStatusFlow,
        combine(
            cloudProfileSyncManager.status,
            smartStatusFlow,
            aiDiagnosticsFlow,
            smartRecognitionManager.allIgnoredSignaturesFlow,
            combine(
                isOptimizingPeopleFlow,
                lastCrashReportFlow,
                qwenStatusFlow
            ) { optimizing, crashReport, qwen ->
                Triple(optimizing, crashReport, qwen)
            }
        ) { cloud, ai, diag, ignoredSigs, (optimizing, crashReport, qwen) ->
            SettingsAiBundle(
                cloudSync = cloud,
                aiStatus = ai,
                diagnostics = diag,
                ignoredSignatures = ignoredSigs,
                isOptimizingPeople = optimizing,
                lastCrashReport = crashReport,
                pendingVlmReviewCount = qwen.first,
                isQwenReviewRunning = qwen.second,
                qwenReviewStatus = qwen.third
            )
        }
    ) { account, prefs, stats, local, bundle ->
        val aiStatus = bundle.aiStatus
        SettingsUiState(
            serviceAccountState = account,
            preferences = prefs,
            storageStats = stats,
            syncStatus = local.syncStatus,
            cloudProfileSyncStatus = bundle.cloudSync,
            networkState = local.networkState,
            hiddenAlbumCount = local.hiddenAlbumCount,
            ignoredCleanOutCount = local.ignoredCleanOutCount,
            offlinePinnedCount = local.offlineCount,
            offlinePinnedBytes = local.offlineBytes,
            isClearingCache = local.isClearingCache,
            smartProgress = aiStatus.smartProgress,
            ocrProgress = aiStatus.ocrProgress,
            recognizedPeopleCount = aiStatus.peopleCount,
            recognizedPetsCount = aiStatus.petsCount,
            ocrIndexedPhotoCount = aiStatus.ocrIndexedCount,
            aiDiagnostics = bundle.diagnostics,
            ignoredSignatures = bundle.ignoredSignatures,
            isOptimizingPeople = bundle.isOptimizingPeople,
            isQwenDeviceEligible = qwenDeviceEligible,
            pendingVlmReviewCount = bundle.pendingVlmReviewCount,
            isQwenReviewRunning = bundle.isQwenReviewRunning,
            qwenReviewStatus = bundle.qwenReviewStatus,
            lastCrashReport = bundle.lastCrashReport,
            snackbarMessage = local.snackbarMessage
        )
    }.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = SettingsUiState(
            serviceAccountState = credentialStore.state.value,
            networkState = networkMonitor.networkState.value,
            smartProgress = smartRecognitionManager.progress.value,
            ocrProgress = ocrIndexerManager.progress.value,
            isQwenDeviceEligible = qwenDeviceEligible
        )
    )

    init {
        refreshDiskUsage()
        viewModelScope.launch {
            smartRecognitionManager.refreshProgressSnapshot()
            aiModelPackManager.refreshLocalStatusOnly()
            aiModelPackManager.refreshQwenStatusOnly()
            refreshAiDiagnostics()
        }
        viewModelScope.launch {
            aiModelPackManager.state.collect { packState ->
                if (packState is AiModelPackState.Ready) {
                    refreshAiDiagnostics()
                }
            }
        }
        viewModelScope.launch {
            aiModelPackManager.qwenState.collect { qwenState ->
                if (qwenState is AiModelPackState.Ready) {
                    refreshAiDiagnostics()
                }
            }
        }
    }

    fun downloadAiModelPack() {
        aiModelPackManager.startManualDownload()
    }

    fun downloadQwenModelPack() {
        if (!qwenDeviceEligible) {
            snackbarFlow.value = "Qwen3.5-2B requires a 64-bit ARM device with 8 GB+ RAM"
            return
        }
        aiModelPackManager.startQwenDownload()
    }

    fun cancelQwenModelPackDownload() {
        aiModelPackManager.cancelQwenDownload()
    }

    fun removeQwenModelPack() {
        viewModelScope.launch {
            SmartScanScheduler.cancelQwenRoleReviewPass(appContext)
            preferencesManager.setQwenSceneReasoningEnabled(false)
            if (aiModelPackManager.removeQwenPack()) {
                refreshAiDiagnostics()
                snackbarFlow.value = "Removed Qwen3.5-2B pack (~1.8 GB freed)"
            } else {
                snackbarFlow.value = "Could not remove Qwen3.5-2B model files"
            }
        }
    }

    fun setQwenSceneReasoningEnabled(enabled: Boolean) {
        if (enabled && !qwenDeviceEligible) {
            snackbarFlow.value = "Qwen3.5-2B requires a 64-bit ARM device with 8 GB+ RAM"
            return
        }
        viewModelScope.launch {
            preferencesManager.setQwenSceneReasoningEnabled(enabled)
            if (enabled) {
                if (smartRecognitionManager.hasPendingQwenReviewsForCharging()) {
                    SmartScanScheduler.scheduleQwenRoleReviewPass(
                        context = appContext,
                        requireCharging = preferencesManager.latestPreferences.qwenChargingOnly,
                        initialDelayMinutes = 0L
                    )
                }
                snackbarFlow.value = if (preferencesManager.latestPreferences.qwenChargingOnly) {
                    "Qwen3.5-2B group & bystander reasoning enabled (runs while charging)"
                } else {
                    "Qwen3.5-2B group & bystander reasoning enabled"
                }
            } else {
                SmartScanScheduler.cancelQwenRoleReviewPass(appContext)
                snackbarFlow.value = "Qwen3.5-2B group & bystander reasoning turned off"
            }
        }
    }

    fun setQwenChargingOnly(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setQwenChargingOnly(enabled)
            if (preferencesManager.latestPreferences.qwenSceneReasoningEnabled &&
                smartRecognitionManager.hasPendingQwenReviewsForCharging()
            ) {
                SmartScanScheduler.scheduleQwenRoleReviewPass(
                    context = appContext,
                    requireCharging = enabled,
                    initialDelayMinutes = 0L
                )
            }
            snackbarFlow.value = if (enabled) {
                "Qwen3.5-2B will run only while charging"
            } else {
                "Qwen3.5-2B may run on battery when above 35% and cool"
            }
        }
    }

    fun runPendingQwenReviewsNow() {
        if (!qwenDeviceEligible) {
            snackbarFlow.value = "Qwen3.5-2B requires a 64-bit ARM device with 8 GB+ RAM"
            return
        }
        if (aiModelPackManager.qwenState.value !is AiModelPackState.Ready) {
            snackbarFlow.value = "Download the Qwen3.5-2B model pack first"
            return
        }
        if (uiState.value.pendingVlmReviewCount <= 0) {
            snackbarFlow.value = "No ambiguous group photos queued for Qwen review"
            return
        }
        SmartScanScheduler.scheduleQwenRoleReviewPass(
            context = appContext,
            requireCharging = false,
            initialDelayMinutes = 0L,
            ignoreCharging = true
        )
        snackbarFlow.value = "Started Qwen3.5-2B review in background"
    }

    fun importAdaFace(uri: Uri) {
        if (!isAdaFaceBusy.compareAndSet(false, true)) return
        val am = appContext.getSystemService(ActivityManager::class.java)
        if (am == null || am.isLowRamDevice) {
            isAdaFaceBusy.set(false)
            snackbarFlow.value = "AdaFace requires more memory than this device supports."
            return
        }
        viewModelScope.launch {
            snackbarFlow.value = "Verifying AdaFace…"
            try {
                if (aiModelPackManager.importAdaFace(uri)) {
                    refreshAiDiagnostics()
                    snackbarFlow.value = "AdaFace installed for small faces. Rescan a photo to try it."
                } else {
                    snackbarFlow.value = "Model verification failed. Choose Lumina’s adaface_ir_50.onnx file."
                }
            } catch (_: java.io.IOException) {
                snackbarFlow.value = "Could not install AdaFace. Check the file and available storage."
            } catch (_: SecurityException) {
                snackbarFlow.value = "Could not read the selected model file."
            } finally {
                isAdaFaceBusy.set(false)
            }
        }
    }

    fun removeAdaFace() {
        if (!isAdaFaceBusy.compareAndSet(false, true)) return
        viewModelScope.launch {
            try {
                if (aiModelPackManager.removeAdaFace()) {
                    refreshAiDiagnostics()
                    snackbarFlow.value = "Removed AdaFace model (174 MB freed)."
                } else {
                    snackbarFlow.value = "Could not remove AdaFace model file."
                }
            } finally {
                isAdaFaceBusy.set(false)
            }
        }
    }

    fun cancelAiModelPackDownload() {
        aiModelPackManager.cancelDownload()
    }

    fun refreshAiDiagnostics() {
        viewModelScope.launch(Dispatchers.IO) {
            aiDiagnosticsFlow.value = smartRecognitionManager.getAiDiagnosticsSnapshot()
            lastCrashReportFlow.value = CrashLogRecorder.readLastCrashReport(appContext)
        }
    }

    fun clearLastCrashReport() {
        viewModelScope.launch(Dispatchers.IO) {
            CrashLogRecorder.clearLastCrashReport(appContext)
            lastCrashReportFlow.value = null
            snackbarFlow.value = "Cleared saved crash report"
        }
    }

    fun startFullSmartScan() {
        val wasPaused = smartRecognitionManager.isScanPausedByUser
        smartRecognitionManager.resumeLibraryScan()
        val onWifi = networkMonitor.isOnUnmeteredWifi()
        SmartScanScheduler.startBackgroundLibraryScan(appContext, wifiOnly = onWifi)
        snackbarFlow.value = when {
            wasPaused && onWifi -> "Resumed library scan on Wi-Fi · continues overnight while charging"
            wasPaused -> "Resumed local library scan · connect to Wi-Fi for Drive"
            onWifi -> "Scanning people, pets & objects on Wi-Fi · keeps going overnight while charging"
            else -> "Scanning local photos in background · connect to Wi-Fi for Drive"
        }
    }

    fun resumeSmartScan() {
        val prog = smartRecognitionManager.progress.value
        val hasRemaining = prog.remainingPhotos > 0 || prog.totalEligiblePhotos == 0
        if (hasRemaining) {
            startFullSmartScan()
        } else {
            smartRecognitionManager.resumeLibraryScan()
            snackbarFlow.value = "Library scan unpaused · automatic scanning resumed"
        }
    }

    fun pauseSmartScan() {
        smartRecognitionManager.pauseLibraryScan()
        SmartScanScheduler.cancelActiveScan(appContext)
        snackbarFlow.value = "Library scan paused · stays paused until you unpause"
    }

    fun pruneBlurryBackgroundFaces() {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val removed = smartRecognitionManager.pruneLowQualityUnnamedBackgroundFaces()
                aiDiagnosticsFlow.value = smartRecognitionManager.getAiDiagnosticsSnapshot()
                snackbarFlow.value = when {
                    removed <= 0 -> "No blurry background faces found to clean up"
                    removed == 1 -> "Cleaned up 1 blurry background face"
                    else -> "Cleaned up $removed blurry background faces"
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not finish cleanup right now — try again"
            }
        }
    }

    fun optimizePeopleClusters() {
        if (isOptimizingPeopleFlow.value) return
        viewModelScope.launch(Dispatchers.IO) {
            isOptimizingPeopleFlow.value = true
            try {
                val res = smartRecognitionManager.optimizeAllClustersGlobally()
                aiDiagnosticsFlow.value = smartRecognitionManager.getAiDiagnosticsSnapshot()
                snackbarFlow.value = when {
                    res.totalChanges == 0 -> "People & Pets are already cleanly grouped"
                    res.mergedClustersCount > 0 && res.pulledFacesCount > 0 ->
                        "Optimized · merged ${res.mergedClustersCount} split group(s) & matched ${res.pulledFacesCount} face(s)"
                    res.mergedClustersCount > 0 ->
                        "Optimized · merged ${res.mergedClustersCount} split group(s)"
                    else ->
                        "Optimized · matched ${res.pulledFacesCount} additional face(s)"
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not finish optimization right now — try again after scanning"
            } finally {
                isOptimizingPeopleFlow.value = false
            }
        }
    }

    fun removeIgnoredSignature(signatureId: String) {
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { smartRecognitionManager.removeIgnoredSignature(signatureId) }
            snackbarFlow.value = "Removed taught ignore rule"
        }
    }

    fun clearAllIgnoredSignatures() {
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { smartRecognitionManager.clearAllIgnoredSignatures() }
            snackbarFlow.value = "Cleared all taught 'Not a face' rules"
        }
    }

    fun rebuildSmartRecognitionIndex(clearSavedPeopleMemory: Boolean = false) {
        viewModelScope.launch(Dispatchers.IO) {
            smartRecognitionManager.pauseActiveScanForMaintenance()
            SmartScanScheduler.cancelActiveScan(appContext)
            if (clearSavedPeopleMemory) {
                snackbarFlow.value = "Resetting People, Pets & Google backup memory…"
                smartRecognitionManager.resetAllIndexData(preserveNames = false)
                val syncedCloud = cloudProfileSyncManager.clearSavedPeopleBackupAndSync()
                snackbarFlow.value = if (syncedCloud) {
                    "Reset People & Google backup — scanning fresh from scratch…"
                } else {
                    "Reset People locally (Google backup will sync when online) — scanning fresh…"
                }
            } else {
                snackbarFlow.value = "Rebuilding People, Pets & Objects (keeping saved names & combines)…"
                smartRecognitionManager.resetAllIndexData(preserveNames = true)
            }
            smartRecognitionManager.resumeLibraryScan()
            val onWifi = networkMonitor.isOnUnmeteredWifi()
            SmartScanScheduler.startBackgroundLibraryScan(appContext, wifiOnly = onWifi)
        }
    }

    fun refreshDiskUsage() {
        viewModelScope.launch {
            coilCacheManager.refreshDiskUsage()
        }
    }

    // --- Cloud & Sync ---

    fun setBackgroundSyncEnabled(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setBackgroundSyncEnabled(enabled)
            DriveSyncScheduler.setBackgroundSyncEnabled(appContext, enabled)
            snackbarFlow.value = if (enabled) {
                "Background sync scheduled (charging on Wi-Fi)"
            } else {
                "Background sync turned off"
            }
        }
    }

    fun setWifiOnlyHighRes(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setWifiOnlyHighRes(enabled)
        }
    }

    fun triggerDeltaSync() {
        viewModelScope.launch {
            syncUseCase.syncDeltaOrInitial(forceFullRescan = false)
                .onSuccess { snackbarFlow.value = "Google Drive synced" }
                .onFailure { err -> snackbarFlow.value = err.message ?: "Sync failed" }
        }
    }

    fun onGoogleSignInSuccess(
        accessToken: String,
        fallbackEmail: String?,
        grantedAppDataScope: Boolean = true
    ) {
        viewModelScope.launch {
            tokenManager.cacheInteractiveOAuthToken(
                accessToken = accessToken,
                grantedAppDataScope = grantedAppDataScope
            )
            credentialStore.saveGoogleSignInSession(
                email = fallbackEmail ?: "Google Account",
                displayName = null
            )
            var resolvedEmail = fallbackEmail
            repository.fetchSignedInUserProfile()
                .onSuccess { (email, displayName) ->
                    resolvedEmail = email
                    credentialStore.saveGoogleSignInSession(email, displayName)
                }

            val restoreResult = cloudProfileSyncManager.syncOnSignIn()
            val summary = restoreResult.getOrNull()
            if (summary != null && summary.restoredFromCloud) {
                val parts = buildList {
                    if (summary.restoredPinnedRootsCount > 0) {
                        add("${summary.restoredPinnedRootsCount} Drive album(s)")
                    }
                    if (summary.restoredCollectionsCount > 0) {
                        add("${summary.restoredCollectionsCount} group(s)")
                    }
                }
                snackbarFlow.value = if (parts.isNotEmpty()) {
                    "Restored settings & ${parts.joinToString(", ")} from Google"
                } else {
                    "Restored settings & layout from Google"
                }
                if (summary.restoredPinnedRootsCount > 0) {
                    launch { syncUseCase.syncDeltaOrInitial(forceFullRescan = false, waitIfBusy = true) }
                }
            } else if (!grantedAppDataScope) {
                snackbarFlow.value = "Connected Google Drive · allow app data permission to enable backup"
            } else if (restoreResult.isSuccess) {
                snackbarFlow.value = if (!resolvedEmail.isNullOrBlank()) {
                    "Signed in as $resolvedEmail · Account backup active"
                } else {
                    "Connected Google account · Backup active"
                }
            } else {
                snackbarFlow.value = if (!resolvedEmail.isNullOrBlank()) {
                    "Signed in as $resolvedEmail"
                } else {
                    "Connected Google account"
                }
            }
        }
    }

    fun backupCloudProfileNow() {
        viewModelScope.launch {
            cloudProfileSyncManager.backupToCloudNow()
                .onSuccess {
                    snackbarFlow.value = "Backed up settings, Drive links & album groups to Google"
                }
                .onFailure { err ->
                    snackbarFlow.value = err.message ?: "Account backup failed"
                }
        }
    }

    fun restoreCloudProfileNow() {
        viewModelScope.launch {
            cloudProfileSyncManager.restoreFromCloudNow()
                .onSuccess { summary ->
                    val parts = buildList {
                        if (summary.restoredPinnedRootsCount > 0) {
                            add("${summary.restoredPinnedRootsCount} Drive album(s)")
                        }
                        if (summary.restoredCollectionsCount > 0) {
                            add("${summary.restoredCollectionsCount} group(s)")
                        }
                    }
                    snackbarFlow.value = if (parts.isNotEmpty()) {
                        "Restored settings & ${parts.joinToString(", ")} from Google"
                    } else {
                        "Restored settings & layout from Google"
                    }
                    if (summary.restoredPinnedRootsCount > 0) {
                        launch { syncUseCase.syncDeltaOrInitial(forceFullRescan = false, waitIfBusy = true) }
                    }
                }
                .onFailure { err ->
                    snackbarFlow.value = err.message ?: "Restore failed"
                }
        }
    }

    fun exportLocalProfileBackup(uri: Uri) {
        viewModelScope.launch {
            cloudProfileSyncManager.exportProfileToUri(appContext, uri)
                .onSuccess { snackbarFlow.value = "Exported Lumina backup file" }
                .onFailure { err -> snackbarFlow.value = err.message ?: "Export failed" }
        }
    }

    fun importLocalProfileBackup(uri: Uri) {
        viewModelScope.launch {
            cloudProfileSyncManager.importProfileFromUri(appContext, uri)
                .onSuccess { summary ->
                    snackbarFlow.value = "Imported settings, ${summary.restoredCollectionsCount} group(s) & ${summary.restoredPinnedRootsCount} Drive album(s)"
                    if (summary.restoredPinnedRootsCount > 0 && credentialStore.state.value is ServiceAccountState.Configured) {
                        launch { syncUseCase.syncDeltaOrInitial(forceFullRescan = false, waitIfBusy = true) }
                    }
                }
                .onFailure { err -> snackbarFlow.value = err.message ?: "Import failed" }
        }
    }

    fun setLockHiddenAlbums(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setLockHiddenAlbums(enabled)
            snackbarFlow.value = if (enabled) {
                "Hidden albums locked with biometrics / screen lock"
            } else {
                "Hidden albums lock turned off"
            }
        }
    }

    fun signOutGoogleAccount() {
        viewModelScope.launch {
            cloudProfileSyncManager.onSignedOut()
            DriveSyncScheduler.setBackgroundSyncEnabled(appContext, false)
            preferencesManager.setBackgroundSyncEnabled(false)
            withContext(Dispatchers.IO) {
                tokenManager.clearPlayServicesTokenBlocking()
            }
            credentialStore.clearGoogleSignInSession()
            credentialStore.clearImportedCredentials()
            tokenManager.invalidate()
            // Purge all Drive account data, offline downloads, and Drive thumbnails so the previous
            // Google account's private metadata never lingers after sign-out.
            repository.clearDriveAccountData()
            offlineMediaManager.clearAllOffline()
            coilCacheManager.clearThumbnailCache()
            snackbarFlow.value = "Signed out and cleared Google Drive cache"
        }
    }

    // --- Display & Layout ---

    fun setThemeMode(mode: ThemeMode) {
        viewModelScope.launch { preferencesManager.setThemeMode(mode) }
    }

    fun setDynamicColor(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setDynamicColor(enabled) }
    }

    fun setDefaultStartTab(tab: MainTab) {
        viewModelScope.launch { preferencesManager.setDefaultStartTab(tab) }
    }

    fun setGridColumns(columns: Int) {
        viewModelScope.launch { preferencesManager.setGridColumns(columns) }
    }

    fun setAlbumGridColumns(columns: Int) {
        viewModelScope.launch { preferencesManager.setAlbumGridColumns(columns) }
    }

    fun setAlbumSortMode(mode: AlbumSortMode) {
        viewModelScope.launch { preferencesManager.setAlbumSortMode(mode) }
    }

    fun setShowDayLocationHeaders(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setShowDayLocationHeaders(enabled) }
    }

    fun setShowAlbumSidebarDefault(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setShowAlbumSidebarDefault(enabled) }
    }

    fun setShowCloudBadges(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setShowCloudBadges(enabled) }
    }

    // --- Viewer & Playback ---

    fun setAutoPlayVideos(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setAutoPlayVideos(enabled) }
    }

    fun setStartVideosMuted(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setStartVideosMuted(enabled) }
    }

    fun setLoopVideos(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setLoopVideos(enabled) }
    }

    fun setShowViewerFilmstrip(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setShowViewerFilmstrip(enabled) }
    }

    fun setMaxViewerBrightness(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setMaxViewerBrightness(enabled) }
    }

    fun setKeepScreenOnViewer(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setKeepScreenOnViewer(enabled) }
    }

    fun setSwipeDownToDismiss(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setSwipeDownToDismiss(enabled) }
    }

    fun setPrefetchAdjacentMedia(enabled: Boolean) {
        viewModelScope.launch { preferencesManager.setPrefetchAdjacentMedia(enabled) }
    }

    // --- Storage & Maintenance ---

    fun updateMaxCacheSizeMb(sizeMb: Int) {
        viewModelScope.launch {
            preferencesManager.setMaxCacheSizeMb(sizeMb)
            coilCacheManager.updateMaxCacheSizeMb(sizeMb)
            snackbarFlow.value = "Thumbnail cache limit set to ${if (sizeMb >= 1024) String.format(Locale.US, "%.1f GB", sizeMb / 1024f) else "$sizeMb MB"}"
        }
    }

    fun clearThumbnailCache() {
        if (isClearingCacheFlow.value) return
        viewModelScope.launch {
            isClearingCacheFlow.value = true
            coilCacheManager.clearThumbnailCache()
            isClearingCacheFlow.value = false
            snackbarFlow.value = "Thumbnail cache cleared"
        }
    }

    fun rebuildMetadataIndex() {
        viewModelScope.launch {
            repository.resetMetadataCache()
            syncUseCase.syncDeltaOrInitial(forceFullRescan = true)
                .onSuccess { snackbarFlow.value = "Rebuilt Google Drive folder index" }
                .onFailure { err -> snackbarFlow.value = err.message ?: "Rebuild failed" }
        }
    }

    fun resetIgnoredCleanOut() {
        viewModelScope.launch {
            extrasRepository.clearIgnoredCleanOut()
            snackbarFlow.value = "Restored dismissed Clean Out suggestions"
        }
    }

    fun clearAllOfflineMedia() {
        viewModelScope.launch {
            offlineMediaManager.clearAllOffline()
            snackbarFlow.value = "Removed all offline Google Drive downloads"
        }
    }

    fun setExternalGallery(packageName: String, label: String) {
        viewModelScope.launch {
            preferencesManager.setExternalGallery(packageName, label)
            snackbarFlow.value = if (packageName.isBlank()) {
                "External gallery set to Ask every time"
            } else {
                "External gallery set to $label"
            }
        }
    }

    fun setAutoCheckUpdates(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setAutoCheckUpdates(enabled)
        }
    }

    fun setSkipYoungChildrenInPeople(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setSkipYoungChildrenInPeople(enabled)
            snackbarFlow.value = if (enabled) {
                "Skipping unnamed babies & toddlers in People"
            } else {
                "Grouping babies & young children with strict anti-mix protection"
            }
        }
    }

    fun checkForUpdatesManually() {
        viewModelScope.launch {
            when (val result = appUpdateManager.checkForUpdate(manual = true)) {
                is AppUpdateState.UpToDate -> {
                    snackbarFlow.value = "You're already on the latest GitHub build"
                }
                is AppUpdateState.Error -> {
                    snackbarFlow.value = result.message
                }
                else -> Unit
            }
        }
    }

    fun resetSettingsToDefaults() {
        viewModelScope.launch {
            val defaults = UserPreferences()
            preferencesManager.setThemeMode(defaults.themeMode)
            preferencesManager.setDynamicColor(defaults.dynamicColor)
            preferencesManager.setDefaultStartTab(defaults.defaultStartTab)
            preferencesManager.setGridColumns(defaults.gridColumns)
            preferencesManager.setAlbumGridColumns(defaults.albumGridColumns)
            preferencesManager.setAlbumSortMode(defaults.albumSortMode)
            preferencesManager.setShowDayLocationHeaders(defaults.showDayLocationHeaders)
            preferencesManager.setShowAlbumSidebarDefault(defaults.showAlbumSidebarDefault)
            preferencesManager.setShowCloudBadges(defaults.showCloudBadges)
            preferencesManager.setAutoPlayVideos(defaults.autoPlayVideos)
            preferencesManager.setStartVideosMuted(defaults.startVideosMuted)
            preferencesManager.setLoopVideos(defaults.loopVideos)
            preferencesManager.setShowViewerFilmstrip(defaults.showViewerFilmstrip)
            preferencesManager.setMaxViewerBrightness(defaults.maxViewerBrightness)
            preferencesManager.setKeepScreenOnViewer(defaults.keepScreenOnViewer)
            preferencesManager.setSwipeDownToDismiss(defaults.swipeDownToDismiss)
            preferencesManager.setPrefetchAdjacentMedia(defaults.prefetchAdjacentMedia)
            preferencesManager.setWifiOnlyHighRes(defaults.wifiOnlyHighRes)
            preferencesManager.setExternalGallery(defaults.externalGalleryPackage, defaults.externalGalleryLabel)
            preferencesManager.setAutoCheckUpdates(defaults.autoCheckUpdates)
            preferencesManager.setSkipYoungChildrenInPeople(defaults.skipYoungChildrenInPeople)
            preferencesManager.setQwenSceneReasoningEnabled(defaults.qwenSceneReasoningEnabled)
            preferencesManager.setQwenChargingOnly(defaults.qwenChargingOnly)
            SmartScanScheduler.cancelQwenRoleReviewPass(appContext)
            // Never reset `lockHiddenAlbums` here — turning off biometric lock must always require
            // explicit biometric authentication in Privacy & Security.
            preferencesManager.setBackgroundSyncEnabled(defaults.backgroundSyncEnabled)
            DriveSyncScheduler.setBackgroundSyncEnabled(appContext, false)
            preferencesManager.setMaxCacheSizeMb(defaults.maxCacheSizeMb)
            coilCacheManager.updateMaxCacheSizeMb(defaults.maxCacheSizeMb)
            snackbarFlow.value = "Settings restored to defaults"
        }
    }

    fun showMessage(message: String) {
        snackbarFlow.value = message
    }

    fun clearSnackbar() {
        snackbarFlow.value = null
    }

    private data class ExtrasSummary(
        val hiddenCount: Int,
        val ignoredCount: Int,
        val offlineCount: Int,
        val offlineBytes: Long
    )

    private data class SettingsLocalStatus(
        val syncStatus: SyncStatus,
        val networkState: NetworkState,
        val hiddenAlbumCount: Int,
        val ignoredCleanOutCount: Int,
        val offlineCount: Int,
        val offlineBytes: Long,
        val isClearingCache: Boolean,
        val snackbarMessage: String?
    )

    private data class SettingsAiBundle(
        val cloudSync: CloudProfileSyncStatus,
        val aiStatus: SettingsAiStatus,
        val diagnostics: AiEngineDiagnostics,
        val ignoredSignatures: List<IgnoredFaceSignatureEntity>,
        val isOptimizingPeople: Boolean,
        val lastCrashReport: String?,
        val pendingVlmReviewCount: Int = 0,
        val isQwenReviewRunning: Boolean = false,
        val qwenReviewStatus: String? = null
    )

    private data class SettingsAiStatus(
        val smartProgress: SmartIndexProgress,
        val ocrProgress: OcrIndexProgress,
        val peopleCount: Int,
        val petsCount: Int,
        val ocrIndexedCount: Int
    )

    class Factory(
        private val appContext: Context,
        private val container: AppContainer
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T = SettingsViewModel(
            appContext = appContext.applicationContext,
            credentialStore = container.credentialStore,
            tokenManager = container.tokenManager,
            preferencesManager = container.preferencesManager,
            coilCacheManager = container.coilCacheManager,
            repository = container.galleryRepository,
            extrasRepository = container.galleryExtrasRepository,
            offlineMediaManager = container.offlineMediaManager,
            appUpdateManager = container.appUpdateManager,
            cloudProfileSyncManager = container.cloudProfileSyncManager,
            smartRecognitionManager = container.smartRecognitionManager,
            aiModelPackManager = container.aiModelPackManager,
            ocrIndexerManager = container.ocrIndexerManager,
            syncUseCase = container.syncGalleryUseCase,
            networkMonitor = container.networkMonitor
        ) as T
    }
}
