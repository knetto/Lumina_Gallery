package com.luminagallery.drive.ui.screens.settings

import com.luminagallery.drive.data.repository.ai.QwenRoleReasonerCore
import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import androidx.compose.runtime.Immutable
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.luminagallery.drive.AppContainer
import com.luminagallery.drive.data.local.CrashLogRecorder
import com.luminagallery.drive.data.local.LocalMediaRepository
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
import com.luminagallery.drive.data.repository.ai.AiClusterAuditExporter
import com.luminagallery.drive.data.repository.ai.AiEngineDiagnostics
import com.luminagallery.drive.data.repository.ai.AiModelPackManager
import com.luminagallery.drive.data.repository.ai.AiModelPackState
import com.luminagallery.drive.data.repository.ai.LiveAiRecognitionMonitor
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
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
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
    val qwenCorrectionSummary: String? = null,
    val isQwenDeviceEligible: Boolean = false,
    val pendingVlmReviewCount: Int = 0,
    val isQwenReviewRunning: Boolean = false,
    val qwenReviewStatus: String? = null,
    val lastQwenOutcomeMessage: String? = null,
    val lastCrashReport: String? = null,
    val isExportingAiAudit: Boolean = false,
    val aiAuditStatusText: String? = null,
    val aiLiveMonitorStats: LiveAiRecognitionMonitor.MonitorStats = LiveAiRecognitionMonitor.MonitorStats(),
    val snackbarMessage: String? = null
)

class SettingsViewModel(
    private val appContext: Context,
    private val credentialStore: CredentialStore,
    private val tokenManager: ServiceAccountTokenManager,
    private val preferencesManager: PreferencesManager,
    private val coilCacheManager: CoilCacheManager,
    private val repository: GalleryRepository,
    private val localMediaRepository: LocalMediaRepository,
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
    private val aiDiagnosticsFlow = MutableStateFlow(AiEngineDiagnostics())
    private val lastCrashReportFlow = MutableStateFlow<String?>(null)
    private val isExportingAiAuditFlow = MutableStateFlow(false)
    private val aiAuditStatusFlow = MutableStateFlow<String?>(null)
    private val snackbarFlow = MutableStateFlow<String?>(null)
    val adaFaceState = aiModelPackManager.adaState
    val isAdaFaceEligible = appContext.getSystemService(ActivityManager::class.java)?.isLowRamDevice == false
    val lvFaceState = aiModelPackManager.lvFaceState
    val isLvFaceEligible = smartRecognitionManager.isLvFaceDeviceEligible()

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

    private val visibleUnlockedItemIdsFlow = combine(
        localMediaRepository.observeAllLocalMedia(),
        repository.searchMedia("", null, null, null),
        extrasRepository.excludedAlbumIdsFlow
    ) { local, drive, excluded ->
        val blocked = repository.expandBlockedFolderIds(excluded)
        val ids = HashSet<String>(local.size + drive.size)
        for (item in local) {
            if (!item.isRaw && item.parentId !in blocked) ids.add(item.id)
        }
        for (item in drive) {
            if (!item.isRaw && item.parentId !in blocked) ids.add(item.id)
        }
        ids as Set<String>
    }.flowOn(Dispatchers.Default)

    private val personAndPetCountsFlow = combine(
        smartRecognitionManager.allPersonsFlow,
        smartRecognitionManager.allActiveLightFacesFlow,
        visibleUnlockedItemIdsFlow,
        preferencesManager.preferencesFlow
            .map { it.skipYoungChildrenInPeople to it.enabledPetSpecies }
            .distinctUntilChanged()
    ) { persons, faces, visibleItemIds, (skipYoungChildren, enabledPetSpecies) ->
        val photoCountByPerson = HashMap<String, MutableSet<String>>(persons.size)
        for (f in faces) {
            val pid = f.personId ?: continue
            if (visibleItemIds.isNotEmpty() && f.itemId !in visibleItemIds) continue
            photoCountByPerson.getOrPut(pid) { HashSet() }.add(f.itemId)
        }
        var peopleCount = 0
        var petsCount = 0
        for (p in persons) {
            if (p.isHidden) continue
            if (skipYoungChildren && p.isInfantOrToddler && p.name.isBlank() && !p.isFavorite) continue
            if (p.isPet && p.entityKind !in enabledPetSpecies && p.name.isBlank() && !p.isFavorite) continue
            val count = photoCountByPerson[p.personId]?.size ?: 0
            if (count <= 0) continue
            if (!PetRecognitionEngine.shouldDisplayCluster(p.entityKind, count, p.name.isNotBlank(), p.isFavorite)) {
                continue
            }
            if (p.isPet) petsCount++ else peopleCount++
        }
        peopleCount to petsCount
    }.distinctUntilChanged().flowOn(Dispatchers.Default)

    private val smartStatusFlow = combine(
        smartRecognitionManager.progress,
        personAndPetCountsFlow,
        ocrIndexerManager.progress,
        extrasRepository.ocrTextMapFlow
    ) { smartProg, (peopleCount, petsCount), ocrProg, ocrMap ->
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
        smartRecognitionManager.qwenReviewStatusFlow,
        smartRecognitionManager.lastQwenOutcomeMessageFlow,
        smartRecognitionManager.qwenCorrectionStatsFlow
    ) { pendingCount, isRunning, statusText, lastOutcomeMessage, corrections ->
        QwenStatusSnapshot(pendingCount, isRunning, statusText, lastOutcomeMessage, qwenCorrectionSummary(corrections))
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
                lastCrashReportFlow,
                qwenStatusFlow,
                isExportingAiAuditFlow,
                aiAuditStatusFlow,
                smartRecognitionManager.liveMonitorStatsFlow
            ) { crashReport, qwen, exportingAudit, auditStatus, liveStats ->
                DeveloperDiagnosticsSnapshot(
                    lastCrashReport = crashReport,
                    qwen = qwen,
                    isExportingAiAudit = exportingAudit,
                    aiAuditStatusText = auditStatus,
                    aiLiveMonitorStats = liveStats
                )
            }
        ) { cloud, ai, diag, ignoredSigs, devDiag ->
            SettingsAiBundle(
                cloudSync = cloud,
                aiStatus = ai,
                diagnostics = diag,
                ignoredSignatures = ignoredSigs,
                lastCrashReport = devDiag.lastCrashReport,
                pendingVlmReviewCount = devDiag.qwen.pendingCount,
                isQwenReviewRunning = devDiag.qwen.isRunning,
                qwenReviewStatus = devDiag.qwen.statusText,
                lastQwenOutcomeMessage = devDiag.qwen.lastOutcomeMessage,
                qwenCorrectionSummary = devDiag.qwen.correctionSummary,
                isExportingAiAudit = devDiag.isExportingAiAudit,
                aiAuditStatusText = devDiag.aiAuditStatusText,
                aiLiveMonitorStats = devDiag.aiLiveMonitorStats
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
            isQwenDeviceEligible = qwenDeviceEligible,
            pendingVlmReviewCount = bundle.pendingVlmReviewCount,
            isQwenReviewRunning = bundle.isQwenReviewRunning,
            qwenReviewStatus = bundle.qwenReviewStatus,
            lastQwenOutcomeMessage = bundle.lastQwenOutcomeMessage,
            qwenCorrectionSummary = bundle.qwenCorrectionSummary,
            lastCrashReport = bundle.lastCrashReport,
            isExportingAiAudit = bundle.isExportingAiAudit,
            aiAuditStatusText = bundle.aiAuditStatusText,
            aiLiveMonitorStats = bundle.aiLiveMonitorStats,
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
            runCatching { smartRecognitionManager.pruneAllResolvedPendingVlmReviews() }
            runCatching { smartRecognitionManager.refreshQwenCorrectionStats() }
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
            combine(qwenModelPackState, adaFaceState, lvFaceState) { qwen, ada, lv ->
                qwen is AiModelPackState.Ready || ada is AiModelPackState.Ready || lv is AiModelPackState.Ready
            }.collect { ready ->
                if (ready) refreshAiDiagnostics()
            }
        }
    }

    fun downloadAiModelPack() {
        aiModelPackManager.startManualDownload()
    }

    private val qwenManualTriggerInFlight = java.util.concurrent.atomic.AtomicBoolean(false)

    fun setQwenSceneReasoningEnabled(enabled: Boolean) {
        if (enabled && !qwenDeviceEligible) return
        viewModelScope.launch {
            preferencesManager.setQwenSceneReasoningEnabled(enabled)
            if (!enabled) {
                SmartScanScheduler.cancelQwenRoleReviewPass(appContext)
                smartRecognitionManager.stopActiveQwenReviewNow()
            }
        }
    }

    fun setQwenChargingOnly(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setQwenChargingOnly(enabled)
            val prefs = preferencesManager.getCurrentPreferences()
            if (prefs.qwenSceneReasoningEnabled &&
                qwenModelPackState.value is AiModelPackState.Ready &&
                !smartRecognitionManager.isScanPausedByUser &&
                smartRecognitionManager.hasAnyPendingQwenReviews()
            ) {
                SmartScanScheduler.scheduleQwenRoleReviewPass(
                    context = appContext,
                    requireCharging = enabled,
                    ignoreCharging = !enabled,
                    keepExisting = smartRecognitionManager.isQwenReviewRunningFlow.value,
                    bypassScanPause = false
                )
            }
        }
    }

    fun runQwenReviewNow() {
        if (!qwenManualTriggerInFlight.compareAndSet(false, true)) return
        viewModelScope.launch {
            try {
                val prefs = preferencesManager.getCurrentPreferences()
                if (!prefs.qwenSceneReasoningEnabled || qwenModelPackState.value !is AiModelPackState.Ready) return@launch
                if (smartRecognitionManager.isQwenReviewRunningFlow.value) {
                    snackbarFlow.value = "Qwen review is already running"
                    return@launch
                }
                val pruned = runCatching { smartRecognitionManager.pruneAllResolvedPendingVlmReviews() }.getOrDefault(0)
                runCatching { smartRecognitionManager.resetDelayedQwenRetriesNow() }
                val remaining = runCatching { smartRecognitionManager.pendingVlmReviewCountFlow.first() }.getOrDefault(0)
                if (remaining <= 0) {
                    snackbarFlow.value = if (pruned > 0) {
                        "Cleared $pruned already-resolved photos · queue empty"
                    } else {
                        "No photos waiting for Qwen review"
                    }
                    return@launch
                }
                val blockHint = runCatching { smartRecognitionManager.describeManualQwenBlockReason() }.getOrNull()
                if (blockHint != null) {
                    snackbarFlow.value = if (pruned > 0) {
                        "Cleared $pruned settled photos · $blockHint ($remaining queued)"
                    } else {
                        "$blockHint ($remaining queued)"
                    }
                    return@launch
                }
                SmartScanScheduler.scheduleQwenRoleReviewPass(
                    context = appContext,
                    requireCharging = false,
                    initialDelayMinutes = 0L,
                    ignoreCharging = true,
                    keepExisting = false,
                    bypassScanPause = true,
                    cancelOpposingWork = true
                )
                snackbarFlow.value = if (pruned > 0) {
                    "Cleared $pruned settled photos · reviewing $remaining remaining now"
                } else {
                    "Started Qwen review ($remaining queued)"
                }
            } finally {
                qwenManualTriggerInFlight.set(false)
            }
        }
    }

    fun setAdaFaceEnabled(enabled: Boolean) {
        if (enabled && !isAdaFaceEligible) return
        viewModelScope.launch { preferencesManager.setAdaFaceEnabled(enabled) }
    }

    fun setLvFaceVerifierEnabled(enabled: Boolean) {
        if (enabled && !isLvFaceEligible) return
        viewModelScope.launch { preferencesManager.setLvFaceVerifierEnabled(enabled) }
    }

    fun retryLvFaceModel() = aiModelPackManager.retryLvFacePack()

    fun removeLvFaceModel() {
        viewModelScope.launch {
            val prefs = preferencesManager.getCurrentPreferences()
            if (prefs.lvFaceVerifierEnabled) return@launch
            snackbarFlow.value = if (aiModelPackManager.removeLvFacePack()) {
                refreshAiDiagnostics()
                "LVFace-S model files removed"
            } else "Could not remove LVFace-S files"
        }
    }

    fun setDeveloperAiDiagnostics(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setDeveloperAiDiagnostics(enabled)
            if (enabled) {
                refreshDeveloperAiAuditSnapshot()
            } else {
                smartRecognitionManager.clearDeveloperAiAuditSnapshot()
                aiAuditStatusFlow.value = null
                snackbarFlow.value = "Developer AI diagnostics turned off & audit file cleared"
            }
        }
    }

    fun setDeveloperAiLiveMonitor(enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setDeveloperAiLiveMonitor(enabled)
            withContext(Dispatchers.IO) {
                smartRecognitionManager.setLiveAiMonitorEnabled(enabled)
            }
            snackbarFlow.value = if (enabled) {
                "Live AI monitor ON · streaming to logcat (LuminaAiMonitor) & diagnostics JSONL"
            } else {
                "Live AI monitor paused (saved log kept until cleared)"
            }
        }
    }

    fun clearDeveloperAiLiveMonitorLog() {
        viewModelScope.launch(Dispatchers.IO) {
            val ok = smartRecognitionManager.clearLiveAiMonitorLogs()
            snackbarFlow.value = if (ok) {
                "Cleared live AI monitor log & T0 baseline"
            } else {
                "Could not clear live AI monitor log"
            }
        }
    }

    fun refreshDeveloperAiAuditSnapshot() {
        if (isExportingAiAuditFlow.value) return
        viewModelScope.launch(Dispatchers.IO) {
            isExportingAiAuditFlow.value = true
            try {
                val res = smartRecognitionManager.exportDeveloperAiAuditSnapshot()
                val sizeLabel = if (res.sizeBytes >= 1024L * 1024L) {
                    String.format(java.util.Locale.US, "%.2f MB", res.sizeBytes / (1024.0 * 1024.0))
                } else {
                    String.format(java.util.Locale.US, "%.0f KB", res.sizeBytes / 1024.0)
                }
                val summary = "Saved ai_cluster_audit.json ($sizeLabel · ${res.humanClusters} people · ${res.petClusters} pets · ${res.mergePrompts} prompts)"
                aiAuditStatusFlow.value = summary
                snackbarFlow.value = summary
            } catch (t: Throwable) {
                val msg = "AI audit export failed: ${t.message ?: t.javaClass.simpleName}"
                aiAuditStatusFlow.value = msg
                snackbarFlow.value = msg
            } finally {
                isExportingAiAuditFlow.value = false
            }
        }
    }

    fun retryOptionalModel(qwen: Boolean) = aiModelPackManager.retryOptionalPack(qwen)

    fun removeOptionalModel(qwen: Boolean) {
        viewModelScope.launch {
            val prefs = preferencesManager.getCurrentPreferences()
            if (qwen && prefs.qwenSceneReasoningEnabled) return@launch
            if (!qwen && prefs.adaFaceEnabled != false) {
                preferencesManager.setAdaFaceEnabled(false)
            }
            snackbarFlow.value = if (aiModelPackManager.removeOptionalPack(qwen)) {
                refreshAiDiagnostics()
                "Model files removed"
            } else "Could not remove model files"
        }
    }

    fun cancelAiModelPackDownload() {
        aiModelPackManager.cancelDownload()
    }

    fun refreshAiDiagnostics() {
        viewModelScope.launch(Dispatchers.IO) {
            aiDiagnosticsFlow.value = smartRecognitionManager.getAiDiagnosticsSnapshot()
            lastCrashReportFlow.value = CrashLogRecorder.readLastCrashReport(appContext)
            val existingAudit = AiClusterAuditExporter.readExistingAuditMetadata(appContext)
            if (existingAudit != null && aiAuditStatusFlow.value == null) {
                val sizeKb = existingAudit.second / 1024L
                aiAuditStatusFlow.value = "Saved ai_cluster_audit.json (${sizeKb} KB)"
            }
            smartRecognitionManager.refreshLiveMonitorStats()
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
        SmartScanScheduler.startBackgroundLibraryScan(appContext)
        snackbarFlow.value = if (wasPaused) "Library scan resumed" else "Scanning library in background"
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
            SmartScanScheduler.startBackgroundLibraryScan(appContext)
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
            // Purge all Drive account data, Drive smart-recognition faces/clusters, offline downloads,
            // and Drive thumbnails so the previous Google account's private metadata never lingers!
            smartRecognitionManager.clearDriveAccountSmartData()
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

    fun setPetSpeciesEnabled(entityKind: String, enabled: Boolean) {
        viewModelScope.launch {
            preferencesManager.setPetSpeciesEnabled(entityKind, enabled)
            if (enabled && entityKind !in UserPreferences.DEFAULT_ENABLED_PET_SPECIES) {
                val label = when (PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)) {
                    PetRecognitionEngine.PetSpecies.BIRD -> "Pet Birds"
                    PetRecognitionEngine.PetSpecies.HORSE -> "Horses & Ponies"
                    PetRecognitionEngine.PetSpecies.REPTILE -> "Reptiles & Turtles"
                    else -> PetRecognitionEngine.PetSpecies.labelForEntityKind(entityKind)
                }
                snackbarFlow.value = "$label enabled · rebuild index below to group older photos"
            }
        }
    }

    fun setEnabledPetSpecies(enabled: Set<String>) {
        viewModelScope.launch {
            preferencesManager.setEnabledPetSpecies(enabled)
            snackbarFlow.value = when {
                enabled.isEmpty() -> "Pet grouping paused · all 75+ animals remain searchable"
                enabled == UserPreferences.DEFAULT_ENABLED_PET_SPECIES -> "Restored default pets"
                else -> null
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
            preferencesManager.setEnabledPetSpecies(defaults.enabledPetSpecies)
            preferencesManager.setQwenSceneReasoningEnabled(defaults.qwenSceneReasoningEnabled)
            preferencesManager.setAdaFaceEnabled(defaults.adaFaceEnabled)
            preferencesManager.setLvFaceVerifierEnabled(defaults.lvFaceVerifierEnabled)
            preferencesManager.setDeveloperAiDiagnostics(false)
            smartRecognitionManager.clearDeveloperAiAuditSnapshot()
            aiAuditStatusFlow.value = null
            preferencesManager.setDeveloperAiLiveMonitor(false)
            smartRecognitionManager.setLiveAiMonitorEnabled(false)
            smartRecognitionManager.clearLiveAiMonitorLogs()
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
        val lastCrashReport: String?,
        val pendingVlmReviewCount: Int = 0,
        val isQwenReviewRunning: Boolean = false,
        val qwenReviewStatus: String? = null,
        val lastQwenOutcomeMessage: String? = null,
        val qwenCorrectionSummary: String? = null,
        val isExportingAiAudit: Boolean = false,
        val aiAuditStatusText: String? = null,
        val aiLiveMonitorStats: LiveAiRecognitionMonitor.MonitorStats = LiveAiRecognitionMonitor.MonitorStats()
    )

    private data class DeveloperDiagnosticsSnapshot(
        val lastCrashReport: String?,
        val qwen: QwenStatusSnapshot,
        val isExportingAiAudit: Boolean,
        val aiAuditStatusText: String?,
        val aiLiveMonitorStats: LiveAiRecognitionMonitor.MonitorStats
    )

    private data class QwenStatusSnapshot(
        val pendingCount: Int,
        val isRunning: Boolean,
        val statusText: String?,
        val lastOutcomeMessage: String?,
        val correctionSummary: String?
    )

    private fun qwenCorrectionSummary(stats: QwenRoleReasonerCore.CorrectionStats): String? {
        val rescues = stats.confirmedRescues + stats.rejectedRescues
        val vetoes = stats.appliedVetoes
        if (rescues == 0 && vetoes == 0) return null
        val parts = mutableListOf<String>()
        if (rescues > 0) parts += "Added people: you kept ${stats.confirmedRescues} of $rescues you checked"
        if (vetoes > 0) parts += "Removed people: you put back ${stats.rejectedVetoes} of $vetoes"
        if (!stats.vetoesTrusted) parts += "Removing people is paused because you undid several"
        return parts.joinToString(" · ")
    }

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
            localMediaRepository = container.localMediaRepository,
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
