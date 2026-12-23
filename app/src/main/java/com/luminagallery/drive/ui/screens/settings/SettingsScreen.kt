package com.luminagallery.drive.ui.screens.settings

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CloudDone
import androidx.compose.material.icons.rounded.CloudOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LargeTopAppBar
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import coil3.compose.AsyncImage
import java.io.File
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.graphics.drawable.toBitmap
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.BuildConfig
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.R
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.remote.auth.GoogleAuthHelper
import com.luminagallery.drive.data.repository.AppUpdateState
import com.luminagallery.drive.data.repository.InstalledGalleryApp
import com.luminagallery.drive.data.repository.ai.AiModelPackState
import com.luminagallery.drive.data.repository.ai.SmartIndexProgress
import com.luminagallery.drive.data.repository.ai.formatScanEta
import com.luminagallery.drive.data.repository.ai.scanPercent
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.draw.rotate
import com.luminagallery.drive.domain.model.AlbumSortMode
import com.luminagallery.drive.domain.model.CredentialSource
import com.luminagallery.drive.domain.model.MainTab
import com.luminagallery.drive.domain.model.ServiceAccountState
import com.luminagallery.drive.domain.model.ThemeMode
import com.luminagallery.drive.domain.model.UserPreferences
import com.luminagallery.drive.ui.components.BiometricLockHelper
import com.luminagallery.drive.ui.components.FormatUtils
import com.luminagallery.drive.ui.components.LuminaDialogActionRow
import com.luminagallery.drive.ui.components.LuminaHyperModalDialog
import com.luminagallery.drive.ui.components.LuminaSheetHandle
import com.luminagallery.drive.ui.components.LuminaSnackbarHost
import com.luminagallery.drive.ui.components.LuminaSwitch
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.PersonAvatar
import com.luminagallery.drive.ui.components.luminaStaggeredReveal
import com.luminagallery.drive.ui.components.oneUiClickable
import com.luminagallery.drive.ui.components.rememberLuminaStaggerState
import com.luminagallery.drive.widget.LuminaPhotoWidgetProvider
import com.luminagallery.drive.widget.WidgetManagerSheetContent
import com.luminagallery.drive.widget.listPlacedWidgets
import kotlinx.coroutines.launch
import androidx.compose.runtime.rememberCoroutineScope
import java.text.DateFormat
import java.util.Date
import java.util.Locale

private enum class SettingsPickerSheet {
    THEME,
    START_TAB,
    GRID_DENSITY,
    ALBUM_GRID_DENSITY,
    ALBUM_SORT,
    CACHE_LIMIT,
    EXTERNAL_GALLERY,
    WIDGET_MANAGER,
    PET_DETECTION
}

private val OneUiGroupShape = RoundedCornerShape(26.dp)
private val OneUiSheetShape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    viewModel: SettingsViewModel,
    onNavigateBack: () -> Unit
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val updateState by viewModel.updateState.collectAsStateWithLifecycle()
    val aiModelPackState by viewModel.aiModelPackState.collectAsStateWithLifecycle()
    val qwenModelPackState by viewModel.qwenModelPackState.collectAsStateWithLifecycle()
    val adaPack by viewModel.adaFaceState.collectAsStateWithLifecycle()
    val lvFacePack by viewModel.lvFaceState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val appContainer = LocalAppContainer.current
    val haptic = LocalHapticFeedback.current
    val snackbarHostState = remember { SnackbarHostState() }
    val scrollBehavior = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()

    var resumeTick by remember { mutableIntStateOf(0) }
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) resumeTick++
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    LaunchedEffect(resumeTick) {
        if (resumeTick > 0 && appContainer.hiddenLockedFolderManager.hasAllFilesAccess()) {
            appContainer.galleryExtrasRepository.discoverAndRegisterHiddenLockedFolders()
        }
    }

    var activePicker by remember { mutableStateOf<SettingsPickerSheet?>(null) }
    var showCloudProfileDialog by remember { mutableStateOf(false) }
    var showSignOutDialog by remember { mutableStateOf(false) }
    var showRebuildAiDialog by remember { mutableStateOf(false) }
    var showIgnoredDetections by remember { mutableStateOf(false) }
    var showResetDefaultsDialog by remember { mutableStateOf(false) }
    var showAboutDialog by remember { mutableStateOf(false) }

    val exportBackupLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/json")
    ) { uri ->
        if (uri != null) viewModel.exportLocalProfileBackup(uri)
    }

    val importBackupLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) viewModel.importLocalProfileBackup(uri)
    }

    var activeGoogleAuthIsReadOnlyFallback by remember { mutableStateOf(false) }
    var activeGoogleAuthIsAppDataUpgrade by remember { mutableStateOf(false) }

    lateinit var launchGoogleAuthRequest: (readOnlyFallback: Boolean, appDataUpgradeOnly: Boolean) -> Unit

    val googleAuthLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { activityResult ->
        val wasReadOnlyFallback = activeGoogleAuthIsReadOnlyFallback
        val wasAppDataUpgrade = activeGoogleAuthIsAppDataUpgrade
        if (GoogleAuthHelper.isExplicitUserCancel(
                error = null,
                resultCode = activityResult.resultCode,
                hasIntentData = activityResult.data != null
            )
        ) {
            viewModel.showMessage("Google sign-in cancelled")
            return@rememberLauncherForActivityResult
        }
        runCatching {
            val authResult = GoogleAuthHelper.getAuthorizationClient(context)
                .getAuthorizationResultFromIntent(activityResult.data)
            val token = authResult.accessToken
            if (!token.isNullOrBlank()) {
                val granted = authResult.grantedScopes
                val hasAppData = !wasReadOnlyFallback && (
                    granted.isEmpty() || GoogleAuthHelper.hasGrantedAppDataScope(granted)
                )
                viewModel.onGoogleSignInSuccess(
                    accessToken = token,
                    fallbackEmail = authResult.toGoogleSignInAccount()?.email,
                    grantedAppDataScope = hasAppData
                )
            } else if (!wasReadOnlyFallback && !wasAppDataUpgrade) {
                launchGoogleAuthRequest(true, false)
            } else {
                viewModel.showMessage("Google sign-in cancelled")
            }
        }.onFailure { err ->
            if (!wasReadOnlyFallback && !wasAppDataUpgrade &&
                GoogleAuthHelper.shouldFallbackToReadOnly(err, afterConsentScreen = true)
            ) {
                launchGoogleAuthRequest(true, false)
            } else {
                viewModel.showMessage(
                    GoogleAuthHelper.formatAuthError(err, appDataUpgradeOnly = wasAppDataUpgrade)
                )
            }
        }
    }

    launchGoogleAuthRequest = { readOnlyFallback, appDataUpgradeOnly ->
        activeGoogleAuthIsReadOnlyFallback = readOnlyFallback
        activeGoogleAuthIsAppDataUpgrade = appDataUpgradeOnly
        val request = if (readOnlyFallback) {
            appContainer.tokenManager.buildReadOnlyAuthorizationRequest()
        } else {
            appContainer.tokenManager.buildGoogleAuthorizationRequest()
        }
        GoogleAuthHelper.getAuthorizationClient(context)
            .authorize(request)
            .addOnSuccessListener { result ->
                if (result.hasResolution()) {
                    val pendingIntent = result.pendingIntent
                    if (pendingIntent != null) {
                        googleAuthLauncher.launch(
                            IntentSenderRequest.Builder(pendingIntent.intentSender).build()
                        )
                    } else if (!readOnlyFallback && !appDataUpgradeOnly) {
                        launchGoogleAuthRequest(true, false)
                    } else {
                        viewModel.showMessage("Missing Google consent prompt intent")
                    }
                } else {
                    val token = result.accessToken
                    if (!token.isNullOrBlank()) {
                        val granted = result.grantedScopes
                        val hasAppData = !readOnlyFallback && (
                            granted.isEmpty() || GoogleAuthHelper.hasGrantedAppDataScope(granted)
                        )
                        viewModel.onGoogleSignInSuccess(
                            accessToken = token,
                            fallbackEmail = result.toGoogleSignInAccount()?.email,
                            grantedAppDataScope = hasAppData
                        )
                    } else if (!readOnlyFallback && !appDataUpgradeOnly) {
                        launchGoogleAuthRequest(true, false)
                    } else {
                        viewModel.showMessage("Google returned an empty access token")
                    }
                }
            }
            .addOnFailureListener { err ->
                if (!readOnlyFallback && !appDataUpgradeOnly &&
                    GoogleAuthHelper.shouldFallbackToReadOnly(err, afterConsentScreen = false)
                ) {
                    launchGoogleAuthRequest(true, false)
                } else {
                    viewModel.showMessage(
                        GoogleAuthHelper.formatAuthError(err, appDataUpgradeOnly = appDataUpgradeOnly)
                    )
                }
            }
    }

    fun startGoogleSignIn(appDataUpgradeOnly: Boolean = false) {
        launchGoogleAuthRequest(false, appDataUpgradeOnly)
    }

    LaunchedEffect(uiState.snackbarMessage) {
        val msg = uiState.snackbarMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.clearSnackbar()
    }

    val prefs = uiState.preferences
    val configuredAccount = uiState.serviceAccountState as? ServiceAccountState.Configured
    val isSignedIn = configuredAccount != null
    val isGoogleAccount = configuredAccount?.source == CredentialSource.GOOGLE_SIGN_IN

    Scaffold(
        modifier = Modifier.nestedScroll(scrollBehavior.nestedScrollConnection),
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { LuminaSnackbarHost(snackbarHostState) },
        topBar = {
            LargeTopAppBar(
                title = {
                    Text(
                        text = "Gallery settings",
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onNavigateBack) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                            contentDescription = "Back"
                        )
                    }
                },
                scrollBehavior = scrollBehavior,
                colors = TopAppBarDefaults.largeTopAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                    scrolledContainerColor = MaterialTheme.colorScheme.background
                )
            )
        }
    ) { innerPadding ->
        val settingsStagger = rememberLuminaStaggerState()
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 8.dp, bottom = 40.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // 1. CLOUD & SYNC (Samsung "Cloud sync" style top card — NO JSON Import)
            item(key = "section_cloud") {
                OneUiSettingsSection(
                    title = "Google Drive",
                    summary = if (!isSignedIn) "Connect an account or restore a backup"
                        else if (prefs.backgroundSyncEnabled) "Automatic sync on · Account and backups" else "Manual sync · Account and backups",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_cloud",
                        index = 0,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiAccountRow(
                        account = configuredAccount,
                        onSignInClick = { startGoogleSignIn(appDataUpgradeOnly = false) },
                        onCopyEmail = { email ->
                            val clipboard = context.getSystemService(
                                Context.CLIPBOARD_SERVICE
                            ) as ClipboardManager
                            clipboard.setPrimaryClip(ClipData.newPlainText("Google Account", email))
                            viewModel.showMessage("Copied email to clipboard")
                        },
                        onSignOutClick = { showSignOutDialog = true }
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "Sync now",
                        subtitle = if (uiState.syncStatus.isSyncing) {
                            "Syncing Google Drive changes…"
                        } else if (!isSignedIn) {
                            "Sign in to sync your Drive albums"
                        } else {
                            "Last synced · ${FormatUtils.formatLastSync(uiState.syncStatus.lastSyncEpochMs)}"
                        },
                        subtitleAccent = uiState.syncStatus.isSyncing,
                        enabled = isSignedIn && !uiState.syncStatus.isSyncing,
                        trailingContent = if (uiState.syncStatus.isSyncing) {
                            {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(18.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        } else null,
                        onClick = viewModel::triggerDeltaSync
                    )

                    OneUiDivider()

                    val cloudSync = uiState.cloudProfileSyncStatus
                    val cloudProfileSubtitle = when {
                        cloudSync.isSyncing -> "Syncing settings & album layout…"
                        !isGoogleAccount -> "Sign in with a Google account to sync settings, Drive links & nested albums"
                        cloudSync.needsScopeReconsent -> "Tap to grant backup permission (one-time Google prompt)"
                        cloudSync.lastSyncedEpochMs > 0L ->
                            "Backed up · ${FormatUtils.formatLastSync(cloudSync.lastSyncedEpochMs)}"
                        else -> "Syncs settings, Drive links & nested DCIM album groups"
                    }
                    OneUiActionRow(
                        title = "Account backup & restore",
                        subtitle = cloudProfileSubtitle,
                        subtitleAccent = cloudSync.isSyncing || (isGoogleAccount && cloudSync.needsScopeReconsent),
                        enabled = !cloudSync.isSyncing,
                        showChevron = !cloudSync.isSyncing,
                        trailingContent = if (cloudSync.isSyncing) {
                            {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(18.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        } else null,
                        onClick = {
                            if (isGoogleAccount && cloudSync.needsScopeReconsent) {
                                startGoogleSignIn(appDataUpgradeOnly = true)
                            } else {
                                showCloudProfileDialog = true
                            }
                        }
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Automatic sync",
                        subtitle = "Sync changes while charging on Wi-Fi",
                        checked = prefs.backgroundSyncEnabled,
                        enabled = isSignedIn,
                        onCheckedChange = viewModel::setBackgroundSyncEnabled
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "High-res on Wi-Fi only",
                        subtitle = if (uiState.networkState.isUnmeteredWifi) {
                            "Wi-Fi active · HD thumbnails & pre-fetch enabled"
                        } else if (uiState.networkState.isOnline) {
                            "Mobile data active · eco thumbnails active"
                        } else {
                            "Offline · browsing cached albums & local media"
                        },
                        checked = prefs.wifiOnlyHighRes,
                        onCheckedChange = viewModel::setWifiOnlyHighRes
                    )
                }
            }

            // 1B. PRIVACY & SECURITY
            item(key = "section_privacy") {
                OneUiSettingsSection(
                    title = "Privacy & security",
                    summary = if (prefs.lockHiddenAlbums) "Hidden albums locked" else "Hidden albums and file access",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_privacy",
                        index = 1,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiToggleRow(
                        title = "Lock hidden albums",
                        subtitle = "Require fingerprint, face, or screen PIN to view or unhide private albums (blocks screenshots)",
                        checked = prefs.lockHiddenAlbums,
                        onCheckedChange = { wantLocked ->
                            BiometricLockHelper.authenticate(
                                context = context,
                                title = if (wantLocked) "Enable hidden album lock" else "Disable hidden album lock",
                                subtitle = "Verify your identity to change privacy lock",
                                onSuccess = { viewModel.setLockHiddenAlbums(wantLocked) },
                                onFailure = { err -> viewModel.showMessage(err) }
                            )
                        }
                    )

                    if (appContainer.hiddenLockedFolderManager.requiresAllFilesPermission()) {
                        OneUiDivider()
                        val hasAllFilesAccess = remember(resumeTick) {
                            appContainer.hiddenLockedFolderManager.hasAllFilesAccess()
                        }
                        OneUiActionRow(
                            title = "Hide locked folders from File Explorer",
                            subtitle = if (hasAllFilesAccess) {
                                "Active · locked local albums hidden as .folder + .nomedia"
                            } else {
                                "Grant All files access once to hide locked albums from File Explorer & other galleries"
                            },
                            subtitleAccent = !hasAllFilesAccess,
                            showChevron = true,
                            onClick = {
                                runCatching {
                                    context.startActivity(
                                        appContainer.hiddenLockedFolderManager.buildAllFilesAccessIntent()
                                    )
                                }
                            }
                        )
                    }

                    if (appContainer.localMediaRepository.supportsManageMediaPermission()) {
                        OneUiDivider()
                        val hasDirectMediaAccess = remember(resumeTick) {
                            appContainer.localMediaRepository.canManageMediaDirectly()
                        }
                        OneUiActionRow(
                            title = "Instant trash & rename (no Android popup)",
                            subtitle = if (hasDirectMediaAccess) {
                                "Active · uses Lumina's HyperOS trash confirmation only"
                            } else {
                                "Grant Media Management once to skip Android's extra system popup"
                            },
                            subtitleAccent = !hasDirectMediaAccess,
                            showChevron = true,
                            onClick = {
                                appContainer.localMediaRepository.buildManageMediaSettingsIntent()?.let { intent ->
                                    runCatching { context.startActivity(intent) }
                                }
                            }
                        )
                    }
                }
            }

            // 1C. ON-DEVICE SMART RECOGNITION (People, Pets, Objects & Text progress)
            item(key = "section_smart_recognition") {
                val smartProg = uiState.smartProgress
                OneUiSettingsSection(
                    title = "Library scan",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_ai",
                        index = 2,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiSmartRecognitionMeterBlock(
                        progress = smartProg,
                        peopleCount = uiState.recognizedPeopleCount,
                        petsCount = uiState.recognizedPetsCount
                    )

                    OneUiDivider()
                    val paused = smartProg.isPausedByUser
                    val active = smartProg.isIndexing && !paused
                    OneUiActionRow(
                        title = when {
                            paused -> "Resume scanning"
                            active -> "Pause scanning"
                            smartProg.totalEligiblePhotos > 0 && smartProg.remainingPhotos == 0 -> "Check for new photos"
                            else -> "Scan library"
                        },
                        subtitle = when {
                            paused -> "Continue from the last saved photo"
                            active -> "Progress is saved when you pause"
                            else -> "Local photos scan offline. Drive downloads use your data settings."
                        },
                        enabled = !smartProg.isDownloadingModels,
                        subtitleAccent = active || paused,
                        onClick = when {
                            paused -> viewModel::resumeSmartScan
                            active -> viewModel::pauseSmartScan
                            else -> viewModel::startFullSmartScan
                        }
                    )
                }
            }

            item(key = "recognition_options") {
                val adaOn = prefs.adaFaceEnabled ?: (adaPack is AiModelPackState.Ready)
                val hasAdaFace101 = uiState.aiDiagnostics.activeModelsSummary.contains("AdaFace IR101")
                val hasFaceModel = hasAdaFace101 || uiState.aiDiagnostics.activeModelsSummary.contains("ArcFace R100")
                OneUiSettingsSection(title = "People & groups") {
                    OptionalRecognitionRow(
                        title = "Group photos · Qwen",
                        description = "Checks who belongs in People and who is a bystander.",
                        unavailable = if (!uiState.isQwenDeviceEligible) "Requires a 64-bit ARM phone with at least 8 GB of RAM." else null,
                        state = qwenModelPackState,
                        checked = prefs.qwenSceneReasoningEnabled,
                        onRetry = { viewModel.retryOptionalModel(true) },
                        onChange = viewModel::setQwenSceneReasoningEnabled
                    )
                    if (prefs.qwenSceneReasoningEnabled && uiState.isQwenDeviceEligible) {
                        val count = uiState.pendingVlmReviewCount
                        val queue = when {
                            uiState.isQwenReviewRunning -> uiState.qwenReviewStatus ?: "Reviewing photos…"
                            count == 0 -> "No photos waiting"
                            uiState.smartProgress.isPausedByUser -> "$count queued · scanning paused"
                            qwenModelPackState !is AiModelPackState.Ready -> "$count queued · waiting for download"
                            else -> "$count queued"
                        }
                        OneUiToggleRow(
                            title = "Review only while charging",
                            subtitle = queue + if (uiState.isQwenReviewRunning) "" else if (prefs.qwenChargingOnly)
                                " · New photos wait for power" else " · Can run on battery",
                            checked = prefs.qwenChargingOnly,
                            onCheckedChange = viewModel::setQwenChargingOnly
                        )
                        if (count > 0 && !uiState.isQwenReviewRunning && qwenModelPackState is AiModelPackState.Ready) {
                            OneUiDivider()
                            OneUiActionRow(
                                title = "Review Qwen queue now",
                                subtitle = "Clears settled photos & refines $count queued in safe slices",
                                onClick = viewModel::runQwenReviewNow
                            )
                        }
                    }
                    if (!hasAdaFace101) {
                        OneUiDivider()
                        OptionalRecognitionRow(
                            title = "Double-check face matches · AdaFace",
                            description = "Uses a second model to check uncertain matches and recheck split groups when enabled.",
                            unavailable = when {
                                !viewModel.isAdaFaceEligible -> "This device has too little memory for AdaFace."
                                !hasFaceModel -> "Requires the face model in the recognition pack below."
                                else -> null
                            },
                            state = adaPack,
                            checked = adaOn,
                            onRetry = { viewModel.retryOptionalModel(false) },
                            onChange = viewModel::setAdaFaceEnabled
                        )
                    } else {
                        OneUiDivider()
                        OptionalRecognitionRow(
                            title = "Double-check face matches · LVFace-S",
                            description = "Uses a second ViT model on borderline merges to cut split people (zero scan slowdown).",
                            unavailable = if (!viewModel.isLvFaceEligible) "This device has too little memory for LVFace-S." else null,
                            state = lvFacePack,
                            checked = prefs.lvFaceVerifierEnabled,
                            onRetry = viewModel::retryLvFaceModel,
                            onChange = viewModel::setLvFaceVerifierEnabled
                        )
                    }
                    OneUiDivider()
                    OneUiToggleRow(
                        title = "Hide unnamed babies and toddlers",
                        subtitle = "Children you name still appear in People.",
                        checked = prefs.skipYoungChildrenInPeople,
                        onCheckedChange = viewModel::setSkipYoungChildrenInPeople
                    )
                    OneUiDivider()
                    OneUiActionRow(
                        title = "Pets to detect",
                        subtitle = formatEnabledPetsSummary(prefs.enabledPetSpecies),
                        onClick = { activePicker = SettingsPickerSheet.PET_DETECTION }
                    )
                }
            }

            item(key = "recognition_tools") {
                val smartProg = uiState.smartProgress
                val ocrProg = uiState.ocrProgress
                OneUiSettingsSection(
                    title = "Recognition tools",
                    summary = when (val pack = aiModelPackState) {
                        is AiModelPackState.Downloading -> "Recognition pack · ${(pack.progress * 100).toInt()}%"
                        is AiModelPackState.NeedsDownload -> "Recognition pack · ${FormatUtils.formatFileSize(pack.missingBytes)} to download"
                        is AiModelPackState.Error -> "Recognition pack needs attention"
                        else -> "Model storage, corrections and rescanning"
                    }
                ) {
                    when (val pack = aiModelPackState) {
                        is AiModelPackState.Checking -> {
                            OneUiActionRow(
                                title = "Recognition pack",
                                subtitle = "Checking installed on-device AI models…",
                                enabled = false,
                                onClick = {}
                            )
                        }
                        is AiModelPackState.Ready -> {
                            OneUiActionRow(
                                title = "Recognition pack",
                                subtitle = "Installed · ${FormatUtils.formatFileSize(pack.totalBytes)}",
                                subtitleAccent = true,
                                enabled = true,
                                onClick = viewModel::refreshAiDiagnostics
                            )
                        }
                        is AiModelPackState.NeedsDownload -> {
                            val wifiHint = if (pack.waitingForWifi) " · waiting for Wi-Fi" else ""
                            OneUiActionRow(
                                title = "Recognition pack",
                                subtitle = "${pack.installedCount}/${pack.totalCount} ready · ${FormatUtils.formatFileSize(pack.missingBytes)} missing$wifiHint",
                                subtitleAccent = true,
                                trailingContent = {
                                    TextButton(onClick = viewModel::downloadAiModelPack) {
                                        Text("Download", fontWeight = FontWeight.SemiBold)
                                    }
                                },
                                onClick = viewModel::downloadAiModelPack
                            )
                        }
                        is AiModelPackState.Downloading -> {
                            val pct = (pack.progress * 100f).toInt().coerceIn(0, 100)
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 20.dp, vertical = 14.dp),
                                verticalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = "Downloading recognition pack (${pack.completedCount}/${pack.totalCount})",
                                            style = MaterialTheme.typography.bodyLarge,
                                            fontWeight = FontWeight.Medium,
                                            color = MaterialTheme.colorScheme.onSurface
                                        )
                                        Text(
                                            text = "${pack.currentModelName} · ${FormatUtils.formatFileSize(pack.downloadedBytes)} / ${FormatUtils.formatFileSize(pack.totalBytes)} ($pct%)",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.primary
                                        )
                                    }
                                    TextButton(onClick = viewModel::cancelAiModelPackDownload) {
                                        Text("Cancel", fontWeight = FontWeight.SemiBold)
                                    }
                                }
                                LinearProgressIndicator(
                                    progress = { pack.progress },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(6.dp)
                                        .clip(RoundedCornerShape(3.dp))
                                )
                            }
                        }
                        is AiModelPackState.Error -> {
                            OneUiActionRow(
                                title = "Recognition pack",
                                subtitle = "${pack.message} (${pack.installedCount}/${pack.totalCount} ready)",
                                trailingContent = {
                                    TextButton(onClick = viewModel::downloadAiModelPack) {
                                        Text("Retry", fontWeight = FontWeight.SemiBold)
                                    }
                                },
                                onClick = viewModel::downloadAiModelPack
                            )
                        }
                    }
                    if (!prefs.qwenSceneReasoningEnabled && qwenModelPackState is AiModelPackState.Ready) {
                        OneUiDivider()
                        OneUiActionRow("Remove Qwen download", "Free up space. Queued photos are kept.") {
                            viewModel.removeOptionalModel(true)
                        }
                    }
                    if (adaPack is AiModelPackState.Ready &&
                        (prefs.adaFaceEnabled == false || uiState.aiDiagnostics.activeModelsSummary.contains("AdaFace IR101"))
                    ) {
                        OneUiDivider()
                        OneUiActionRow("Remove AdaFace download", "Free up space without changing People.") {
                            viewModel.removeOptionalModel(false)
                        }
                    }
                    if (!prefs.lvFaceVerifierEnabled && lvFacePack is AiModelPackState.Ready) {
                        OneUiDivider()
                        OneUiActionRow("Remove LVFace-S download", "Free up space without changing People.") {
                            viewModel.removeLvFaceModel()
                        }
                    }
                    uiState.qwenCorrectionSummary?.let { summary ->
                        OneUiDivider()
                        OneUiActionRow("Qwen corrections", summary, enabled = false, dimWhenDisabled = false) {}
                    }
                    if (uiState.aiDiagnostics.activeModelsSummary.isNotBlank()) {
                        val diag = uiState.aiDiagnostics
                        OneUiDivider()
                        val engineSubtitle = buildString {
                            append(diag.activeModelsSummary)
                            if (diag.isXnnpackEnabled) append(" · XNNPACK")
                            if (diag.isSemanticSearchAvailable && diag.totalIndexedCount > 0) {
                                append("\nAI visual search: ${diag.semanticIndexedCount} / ${diag.totalIndexedCount} photos")
                            }
                            if (diag.aiCacheBytes > 0L) {
                                append(" · Cache ${FormatUtils.formatFileSize(diag.aiCacheBytes)}")
                            }
                        }
                        OneUiActionRow(
                            title = if (diag.isFlagshipStack) "On-device AI engine (Flagship)" else "On-device AI engine",
                            subtitle = engineSubtitle,
                            subtitleAccent = diag.isFlagshipStack,
                            enabled = true,
                            onClick = viewModel::refreshAiDiagnostics
                        )
                    }

                    OneUiDivider()
                    OneUiToggleRow(
                        title = "Developer AI diagnostics",
                        subtitle = if (prefs.developerAiDiagnostics) {
                            uiState.aiAuditStatusText
                                ?: "Saving read-only audit JSON to Android/data/…/diagnostics/"
                        } else {
                            "Export read-only cluster & scan audit JSON for ADB inspection (never modifies photos)"
                        },
                        checked = prefs.developerAiDiagnostics,
                        onCheckedChange = viewModel::setDeveloperAiDiagnostics
                    )
                    if (prefs.developerAiDiagnostics) {
                        OneUiDivider()
                        OneUiActionRow(
                            title = if (uiState.isExportingAiAudit) {
                                "Exporting AI audit snapshot…"
                            } else {
                                "Refresh AI audit snapshot"
                            },
                            subtitle = "Updates Android/data/com.luminagallery.drive/files/diagnostics/ai_cluster_audit.json",
                            enabled = !uiState.isExportingAiAudit,
                            onClick = viewModel::refreshDeveloperAiAuditSnapshot
                        )
                    }

                    uiState.lastCrashReport?.let { crashText ->
                        OneUiDivider()
                        OneUiActionRow(
                            title = "Last crash report",
                            subtitle = "Tap to copy diagnostic stack trace to clipboard",
                            subtitleAccent = true,
                            trailingContent = {
                                TextButton(onClick = viewModel::clearLastCrashReport) {
                                    Text("Clear", fontWeight = FontWeight.SemiBold)
                                }
                            },
                            onClick = {
                                val clipboard = context.getSystemService(
                                    Context.CLIPBOARD_SERVICE
                                ) as ClipboardManager
                                clipboard.setPrimaryClip(ClipData.newPlainText("Lumina Crash Report", crashText))
                                viewModel.showMessage("Copied crash report to clipboard")
                            }
                        )
                    }

                    OneUiDivider()
                    OneUiActionRow(
                        title = "Text in photos (OCR)",
                        subtitle = if (ocrProg.isIndexing) {
                            "Scanning offline (${ocrProg.indexedCount} / ${ocrProg.totalCount})…"
                        } else if (uiState.ocrIndexedPhotoCount > 0) {
                            "${uiState.ocrIndexedPhotoCount} photos scanned for searchable text"
                        } else {
                            "Scans screenshots & documents offline when searching"
                        },
                        subtitleAccent = ocrProg.isIndexing,
                        enabled = false,
                        dimWhenDisabled = false,
                        trailingContent = if (ocrProg.isIndexing) {
                            {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(18.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        } else null,
                        onClick = {}
                    )

                    OneUiDivider()

                    if (uiState.ignoredSignatures.isNotEmpty()) {
                        OneUiActionRow(
                            title = "Ignored detections",
                            subtitle = "Review the faces and animals you've taught Lumina to ignore",
                            onClick = { showIgnoredDetections = true }
                        )
                        OneUiDivider()
                    }

                    OneUiActionRow(
                        title = "Rebuild People, Pets & Objects",
                        subtitle = "Re-scan from scratch while keeping saved names & combined groups",
                        onClick = { showRebuildAiDialog = true }
                    )
                }
            }

            // 2. DISPLAY & LAYOUT
            item(key = "section_display") {
                OneUiSettingsSection(
                    title = "View & layout",
                    summary = "Theme, start tab and photo grids",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_display",
                        index = 3,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiValueRow(
                        title = "Theme",
                        value = themeModeLabel(prefs.themeMode),
                        onClick = { activePicker = SettingsPickerSheet.THEME }
                    )

                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        OneUiDivider()
                        OneUiToggleRow(
                            title = "Color palette (Material You)",
                            subtitle = "Match accent color to wallpaper while keeping AMOLED black",
                            checked = prefs.dynamicColor,
                            onCheckedChange = viewModel::setDynamicColor
                        )
                    }

                    OneUiDivider()

                    OneUiValueRow(
                        title = "Default start tab",
                        value = startTabLabel(prefs.defaultStartTab),
                        onClick = { activePicker = SettingsPickerSheet.START_TAB }
                    )

                    OneUiDivider()

                    OneUiValueRow(
                        title = "Photo grid density",
                        value = gridColumnsLabel(prefs.gridColumns),
                        onClick = { activePicker = SettingsPickerSheet.GRID_DENSITY }
                    )

                    OneUiDivider()

                    OneUiValueRow(
                        title = "Album grid density",
                        value = gridColumnsLabel(prefs.albumGridColumns),
                        onClick = { activePicker = SettingsPickerSheet.ALBUM_GRID_DENSITY }
                    )

                    OneUiDivider()

                    OneUiValueRow(
                        title = "Album sort order",
                        value = prefs.albumSortMode.label,
                        onClick = { activePicker = SettingsPickerSheet.ALBUM_SORT }
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Show location in Pictures",
                        subtitle = "Display city and region beside date headers",
                        checked = prefs.showDayLocationHeaders,
                        onCheckedChange = viewModel::setShowDayLocationHeaders
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Show album sidebar rail",
                        subtitle = "Show quick-switch album rail inside folders",
                        checked = prefs.showAlbumSidebarDefault,
                        onCheckedChange = viewModel::setShowAlbumSidebarDefault
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Show cloud badges",
                        subtitle = "Display Google Drive badge on synced albums and photos",
                        checked = prefs.showCloudBadges,
                        onCheckedChange = viewModel::setShowCloudBadges
                    )
                }
            }

            // 2B. HOME SCREEN WIDGETS
            item(key = "section_widgets") {
                val placedWidgets = remember(resumeTick) { listPlacedWidgets(context) }
                val widgetScope = rememberCoroutineScope()
                OneUiSettingsSection(
                    title = "Home screen widgets",
                    summary = "Customize widgets and shuffle photos",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_widgets",
                        index = 4,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiActionRow(
                        title = "Manage & customize widgets",
                        subtitle = if (placedWidgets.isEmpty()) {
                            "Add HyperOS glass photo frames & adaptive collages"
                        } else {
                            "${placedWidgets.size} active widget${if (placedWidgets.size == 1) "" else "s"} · tap to edit or add new ones"
                        },
                        subtitleAccent = placedWidgets.isNotEmpty(),
                        showChevron = true,
                        onClick = { activePicker = SettingsPickerSheet.WIDGET_MANAGER }
                    )
                    if (placedWidgets.isNotEmpty()) {
                        OneUiDivider()
                        OneUiActionRow(
                            title = "Shuffle all widgets now",
                            subtitle = "Immediately advance every active home screen widget",
                            onClick = {
                                widgetScope.launch {
                                    LuminaPhotoWidgetProvider.refreshAllWidgets(context, advance = true)
                                    viewModel.showMessage("Refreshed all home screen widgets")
                                }
                            }
                        )
                    }
                }
            }

            // 3. VIEWER & VIDEO PLAYBACK (Signature Samsung Gallery viewer controls)
            item(key = "section_viewer") {
                OneUiSettingsSection(
                    title = "Photo viewer & video",
                    summary = "Playback, brightness and gestures",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_viewer",
                        index = 5,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiToggleRow(
                        title = "Auto-play videos",
                        subtitle = "Start playing videos automatically when opened",
                        checked = prefs.autoPlayVideos,
                        onCheckedChange = viewModel::setAutoPlayVideos
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Start videos muted",
                        subtitle = "Mute audio until you tap the sound icon",
                        checked = prefs.startVideosMuted,
                        onCheckedChange = viewModel::setStartVideosMuted
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Loop videos",
                        subtitle = "Automatically repeat videos when playback ends",
                        checked = prefs.loopVideos,
                        onCheckedChange = viewModel::setLoopVideos
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Show filmstrip in viewer",
                        subtitle = "Display scrollable thumbnail strip at the bottom of photos",
                        checked = prefs.showViewerFilmstrip,
                        onCheckedChange = viewModel::setShowViewerFilmstrip
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Maximum screen brightness",
                        subtitle = "Boost brightness when viewing full-screen photos and videos",
                        checked = prefs.maxViewerBrightness,
                        onCheckedChange = viewModel::setMaxViewerBrightness
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Keep screen on in viewer",
                        subtitle = "Prevent display timeout while browsing full-screen media",
                        checked = prefs.keepScreenOnViewer,
                        onCheckedChange = viewModel::setKeepScreenOnViewer
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Swipe down to close",
                        subtitle = "Drag downward on any photo or video to return to the grid",
                        checked = prefs.swipeDownToDismiss,
                        onCheckedChange = viewModel::setSwipeDownToDismiss
                    )

                    OneUiDivider()

                    OneUiToggleRow(
                        title = "Pre-fetch adjacent photos",
                        subtitle = "Preload next and previous Drive photos into RAM for instant swipes",
                        checked = prefs.prefetchAdjacentMedia,
                        onCheckedChange = viewModel::setPrefetchAdjacentMedia
                    )

                    OneUiDivider()

                    OneUiValueRow(
                        title = "External gallery app",
                        value = prefs.externalGalleryLabel.ifBlank { "Ask every time" },
                        onClick = { activePicker = SettingsPickerSheet.EXTERNAL_GALLERY }
                    )
                }
            }

            // 4. STORAGE & DATA
            item(key = "section_storage") {
                OneUiSettingsSection(
                    title = "Storage & cache",
                    summary = "Thumbnails, offline photos and cleanup",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_storage",
                        index = 6,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiStorageMeterBlock(
                        usedBytes = uiState.storageStats.diskCacheUsedBytes,
                        maxCacheMb = uiState.storageStats.maxCacheLimitMb,
                        cachedMediaCount = uiState.storageStats.cachedMediaCount,
                        cachedFolderCount = uiState.storageStats.cachedFolderCount
                    )

                    OneUiDivider()

                    OneUiValueRow(
                        title = "Thumbnail cache limit",
                        value = formatMbLabel(prefs.maxCacheSizeMb),
                        onClick = { activePicker = SettingsPickerSheet.CACHE_LIMIT }
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "Clear thumbnail cache",
                        subtitle = "Frees ${FormatUtils.formatFileSize(uiState.storageStats.diskCacheUsedBytes)} of cached thumbnails · original photos stay safe",
                        enabled = !uiState.isClearingCache,
                        trailingContent = if (uiState.isClearingCache) {
                            {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(18.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        } else null,
                        onClick = viewModel::clearThumbnailCache
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "Rebuild Drive folder index",
                        subtitle = "Refresh all cached Google Drive folders and metadata",
                        enabled = isSignedIn && !uiState.syncStatus.isSyncing,
                        onClick = viewModel::rebuildMetadataIndex
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "Clear offline Drive downloads",
                        subtitle = if (uiState.offlinePinnedCount > 0) {
                            "${uiState.offlinePinnedCount} pinned file(s) · ${FormatUtils.formatFileSize(uiState.offlinePinnedBytes)}"
                        } else {
                            "No Drive files pinned offline"
                        },
                        subtitleAccent = uiState.offlinePinnedCount > 0,
                        enabled = uiState.offlinePinnedCount > 0,
                        onClick = viewModel::clearAllOfflineMedia
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "Reset dismissed Clean Out items",
                        subtitle = if (uiState.ignoredCleanOutCount > 0) {
                            "${uiState.ignoredCleanOutCount} dismissed suggestion(s) will reappear"
                        } else {
                            "No dismissed Clean Out items"
                        },
                        enabled = uiState.ignoredCleanOutCount > 0,
                        onClick = viewModel::resetIgnoredCleanOut
                    )
                }
            }

            // 5. GENERAL & ABOUT
            item(key = "section_about") {
                OneUiSettingsSection(
                    title = "Updates & about",
                    summary = "Version ${BuildConfig.VERSION_NAME} · Updates and reset",
                    modifier = Modifier.luminaStaggeredReveal(
                        key = "section_about",
                        index = 7,
                        state = settingsStagger,
                        stepMs = 26L,
                        maxSteps = 5,
                        slideY = 10.dp,
                        startScale = 0.985f,
                        durationMs = 240
                    )
                ) {
                    OneUiToggleRow(
                        title = "Auto-check for updates",
                        subtitle = "Show a popup when a newer build is pushed to GitHub",
                        checked = prefs.autoCheckUpdates,
                        onCheckedChange = viewModel::setAutoCheckUpdates
                    )

                    OneUiDivider()

                    val isCheckingUpdate = updateState is AppUpdateState.Checking
                    val updateSubtitle = when (val u = updateState) {
                        is AppUpdateState.Checking -> "Checking GitHub Releases for updates…"
                        is AppUpdateState.Available -> {
                            val badge = if (u.update.isGitHubRelease) u.update.shortSha else "#${u.update.shortSha}"
                            if (u.update.isSmartDeltaUpdate) {
                                "Smart update $badge (${FormatUtils.formatFileSize(u.update.effectiveDownloadBytes)}) · tap to install"
                            } else {
                                "Update $badge (${FormatUtils.formatFileSize(u.update.apkSizeBytes)}) · tap to install"
                            }
                        }
                        is AppUpdateState.Downloading -> {
                            val label = u.phaseLabel.ifBlank { "Downloading update…" }
                            "$label ${(u.progress * 100f).toInt()}%"
                        }
                        is AppUpdateState.ReadyToInstall -> {
                            val badge = if (u.update.isGitHubRelease) u.update.shortSha else "#${u.update.shortSha}"
                            "Update $badge ready · tap to install"
                        }
                        is AppUpdateState.UpToDate -> "Up to date · version ${BuildConfig.VERSION_NAME}"
                        is AppUpdateState.Error -> u.message
                        AppUpdateState.Idle -> "Version ${BuildConfig.VERSION_NAME} · tap to check GitHub"
                    }
                    val highlightUpdate = updateState is AppUpdateState.Available ||
                        updateState is AppUpdateState.Downloading ||
                        updateState is AppUpdateState.ReadyToInstall

                    OneUiActionRow(
                        title = "Check for updates",
                        subtitle = updateSubtitle,
                        subtitleAccent = highlightUpdate,
                        enabled = !isCheckingUpdate && updateState !is AppUpdateState.Downloading,
                        trailingContent = if (isCheckingUpdate) {
                            {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(18.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        } else null,
                        onClick = viewModel::checkForUpdatesManually
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "Reset settings to defaults",
                        subtitle = "Restore display, viewer, and sync preferences",
                        onClick = { showResetDefaultsDialog = true }
                    )

                    OneUiDivider()

                    OneUiActionRow(
                        title = "About Lumina Gallery",
                        subtitle = "Version ${BuildConfig.VERSION_NAME}",
                        subtitleAccent = true,
                        showChevron = true,
                        onClick = { showAboutDialog = true }
                    )
                }
            }
        }
    }

    // --- One UI Option Picker Bottom Sheets ---
    activePicker?.let { sheet ->
        ModalBottomSheet(
            onDismissRequest = { activePicker = null },
            containerColor = MaterialTheme.colorScheme.surfaceContainer,
            shape = OneUiSheetShape,
            dragHandle = { LuminaSheetHandle() }
        ) {
            when (sheet) {
                SettingsPickerSheet.THEME -> OneUiPickerSheetContent(
                    title = "Theme",
                    options = listOf(
                        PickerOption(ThemeMode.AMOLED_BLACK, "AMOLED black", "Pure #000000 black for OLED battery savings"),
                        PickerOption(ThemeMode.DARK, "Dark", "Deep charcoal dark mode"),
                        PickerOption(ThemeMode.LIGHT, "Light", "Clean bright One UI light palette"),
                        PickerOption(ThemeMode.SYSTEM, "Match system", "Follow Android system theme")
                    ),
                    selected = prefs.themeMode,
                    onSelect = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        viewModel.setThemeMode(it)
                        activePicker = null
                    }
                )

                SettingsPickerSheet.START_TAB -> OneUiPickerSheetContent(
                    title = "Default start tab",
                    options = listOf(
                        PickerOption(MainTab.PICTURES, "Pictures", "Chronological timeline of all photos & videos"),
                        PickerOption(MainTab.ALBUMS, "Albums", "Unified device & Google Drive album grid"),
                        PickerOption(MainTab.STORIES, "Stories", "Auto-curated trips and photo journals")
                    ),
                    selected = prefs.defaultStartTab,
                    onSelect = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        viewModel.setDefaultStartTab(it)
                        activePicker = null
                    }
                )

                SettingsPickerSheet.GRID_DENSITY -> OneUiPickerSheetContent(
                    title = "Photo grid density",
                    options = listOf(
                        PickerOption(1, "1 column", "Full-width single photo stream"),
                        PickerOption(2, "2 columns", "Large detailed thumbnails"),
                        PickerOption(3, "3 columns", "Balanced medium tiles"),
                        PickerOption(4, "4 columns", "Samsung Gallery default"),
                        PickerOption(5, "5 columns", "Compact overview"),
                        PickerOption(6, "6 columns", "Ultra-dense library overview")
                    ),
                    selected = prefs.gridColumns,
                    onSelect = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        viewModel.setGridColumns(it)
                        activePicker = null
                    }
                )

                SettingsPickerSheet.ALBUM_GRID_DENSITY -> OneUiPickerSheetContent(
                    title = "Album grid density",
                    options = listOf(
                        PickerOption(2, "2 columns", "Large showcase album covers"),
                        PickerOption(3, "3 columns", "Samsung Gallery default"),
                        PickerOption(4, "4 columns", "Compact album overview"),
                        PickerOption(5, "5 columns", "Dense album grid")
                    ),
                    selected = prefs.albumGridColumns,
                    onSelect = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        viewModel.setAlbumGridColumns(it)
                        activePicker = null
                    }
                )

                SettingsPickerSheet.ALBUM_SORT -> OneUiPickerSheetContent(
                    title = "Album sort order",
                    options = AlbumSortMode.entries.map { mode ->
                        PickerOption(
                            value = mode,
                            label = mode.label,
                            description = when (mode) {
                                AlbumSortMode.CUSTOM -> "Keep your manual drag-and-drop arrangement"
                                AlbumSortMode.NAME_ASC -> "Alphabetical order from A to Z"
                                AlbumSortMode.COUNT_DESC -> "Largest albums shown first"
                                AlbumSortMode.DATE_DESC -> "Most recently updated albums first"
                            }
                        )
                    },
                    selected = prefs.albumSortMode,
                    onSelect = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        viewModel.setAlbumSortMode(it)
                        activePicker = null
                    }
                )

                SettingsPickerSheet.CACHE_LIMIT -> OneUiPickerSheetContent(
                    title = "Thumbnail cache limit",
                    options = listOf(
                        PickerOption(250, "250 MB", "Minimal disk footprint"),
                        PickerOption(500, "500 MB", "Recommended default"),
                        PickerOption(750, "750 MB", "Balanced for medium libraries"),
                        PickerOption(1024, "1.0 GB", "Fast recall for large Drive collections"),
                        PickerOption(1536, "1.5 GB", "Extra headroom for heavy photo libraries"),
                        PickerOption(2048, "2.0 GB", "Maximum offline thumbnail cache")
                    ),
                    selected = nearestCachePreset(prefs.maxCacheSizeMb),
                    onSelect = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        viewModel.updateMaxCacheSizeMb(it)
                        activePicker = null
                    }
                )

                SettingsPickerSheet.EXTERNAL_GALLERY -> {
                    val installedApps = remember {
                        appContainer.localFileOperationsManager.queryInstalledGalleryApps()
                    }
                    ExternalGalleryPickerSheetContent(
                        installedApps = installedApps,
                        selectedPackage = prefs.externalGalleryPackage,
                        onSelect = { pkg, label ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            viewModel.setExternalGallery(pkg, label)
                            activePicker = null
                        }
                    )
                }

                SettingsPickerSheet.WIDGET_MANAGER -> {
                    WidgetManagerSheetContent(
                        refreshTick = resumeTick,
                        onDismiss = { activePicker = null }
                    )
                }

                SettingsPickerSheet.PET_DETECTION -> {
                    PetDetectionSheetContent(
                        enabledKinds = prefs.enabledPetSpecies,
                        onToggleKind = { kind, enabled ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            viewModel.setPetSpeciesEnabled(kind, enabled)
                        },
                        onSetKinds = { kinds ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            viewModel.setEnabledPetSpecies(kinds)
                        }
                    )
                }
            }
        }
    }

    // --- Confirmation & About Dialogs ---
    if (showCloudProfileDialog) {
        val cloudSync = uiState.cloudProfileSyncStatus
        AlertDialog(
            onDismissRequest = { showCloudProfileDialog = false },
            shape = OneUiGroupShape,
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            title = { Text("Backup & restore", fontWeight = FontWeight.SemiBold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        text = "Saves settings, linked Drive albums, nested DCIM groups, custom covers, album sort orders, and tags/notes automatically to Google Drive's private app data — or export/import a local JSON file.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    if (isGoogleAccount && cloudSync.lastSyncedEpochMs > 0L) {
                        Text(
                            text = "Last Google backup: ${FormatUtils.formatLastSync(cloudSync.lastSyncedEpochMs)}",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                    cloudSync.lastError?.let { err ->
                        Text(
                            text = err,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.error
                        )
                    }
                    if (isGoogleAccount) {
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MaterialTheme.colorScheme.primary.copy(alpha = 0.14f),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .clickable {
                                    showCloudProfileDialog = false
                                    viewModel.backupCloudProfileNow()
                                }
                        ) {
                            Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 11.dp)) {
                                Text(
                                    text = "Back up to Google now",
                                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.primary
                                )
                                Text(
                                    text = "Upload settings, Drive links, nested groups, covers & tags",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .clickable {
                                    showCloudProfileDialog = false
                                    viewModel.restoreCloudProfileNow()
                                }
                        ) {
                            Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 11.dp)) {
                                Text(
                                    text = "Restore from Google",
                                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                                Text(
                                    text = "Apply your saved cloud profile & match local DCIM albums",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    } else {
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MaterialTheme.colorScheme.primary.copy(alpha = 0.14f),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .clickable {
                                    showCloudProfileDialog = false
                                    startGoogleSignIn()
                                }
                        ) {
                            Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 11.dp)) {
                                Text(
                                    text = "Sign in with Google",
                                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.primary
                                )
                                Text(
                                    text = "Enable automatic zero-server Google account sync",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Surface(
                            shape = RoundedCornerShape(14.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(14.dp))
                                .clickable {
                                    showCloudProfileDialog = false
                                    exportBackupLauncher.launch("lumina_gallery_backup.json")
                                }
                        ) {
                            Text(
                                text = "Export JSON",
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp)
                            )
                        }
                        Surface(
                            shape = RoundedCornerShape(14.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(14.dp))
                                .clickable {
                                    showCloudProfileDialog = false
                                    importBackupLauncher.launch(arrayOf("application/json", "text/plain", "*/*"))
                                }
                        ) {
                            Text(
                                text = "Import JSON",
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp)
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showCloudProfileDialog = false }) {
                    Text("Close", fontWeight = FontWeight.SemiBold)
                }
            }
        )
    }

    if (showSignOutDialog) {
        LuminaHyperModalDialog(onDismissRequest = { showSignOutDialog = false }) { dismissSmooth ->
            Text(
                text = "Sign out of Google Drive?",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = "Your on-device photos stay untouched. You can sign back in anytime to view your Google Drive folders.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Sign out",
                primaryDestructive = true,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    dismissSmooth()
                    viewModel.signOutGoogleAccount()
                }
            )
        }
    }

    if (showIgnoredDetections) {
        AlertDialog(
            onDismissRequest = { showIgnoredDetections = false },
            title = { Text("Ignored detections") },
            text = {
                if (uiState.ignoredSignatures.isEmpty()) {
                    Text("There are no ignore rules.")
                } else {
                    LazyColumn(modifier = Modifier.heightIn(max = 360.dp)) {
                        items(uiState.ignoredSignatures, key = { it.signatureId }) { rule ->
                            val isPet = rule.entityKind != PersonClusterEntity.KIND_HUMAN
                            val title = rule.label.ifBlank { if (isPet) "Ignored non-pet" else "Ignored non-face" }
                            val created = remember(rule.createdAtEpochMs) {
                                DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT)
                                    .format(Date(rule.createdAtEpochMs))
                            }
                            val thumbFile = remember(rule.cropPath) {
                                rule.cropPath?.takeIf { it.isNotBlank() }?.let(::File)?.takeIf { it.isFile }
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                if (thumbFile != null) {
                                    AsyncImage(
                                        model = thumbFile,
                                        contentDescription = title,
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier
                                            .size(44.dp)
                                            .clip(RoundedCornerShape(10.dp))
                                            .background(MaterialTheme.colorScheme.surfaceVariant)
                                    )
                                }
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(title)
                                    Text(
                                        text = if (rule.matchCount > 1) "Blocked ${rule.matchCount}× · $created" else created,
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                }
                                TextButton(onClick = { viewModel.removeIgnoredSignature(rule.signatureId) }) {
                                    Text("Remove")
                                }
                            }
                        }
                    }
                }
            },
            dismissButton = if (uiState.ignoredSignatures.isNotEmpty()) {
                {
                    TextButton(
                        onClick = {
                            viewModel.clearAllIgnoredSignatures()
                            showIgnoredDetections = false
                        }
                    ) { Text("Clear all") }
                }
            } else null,
            confirmButton = {
                TextButton(onClick = { showIgnoredDetections = false }) { Text("Done") }
            }
        )
    }

    if (showRebuildAiDialog) {
        var alsoResetGoogleMemory by remember { mutableStateOf(false) }
        LuminaHyperModalDialog(onDismissRequest = { showRebuildAiDialog = false }) { dismissSmooth ->
            Text(
                text = if (alsoResetGoogleMemory) "Reset People, Pets & Google Memory?" else "Rebuild People, Pets & Objects?",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = if (alsoResetGoogleMemory) {
                    "Wipes all saved names, combined groups, anchors, and clears saved People & Pets memory from your Google account backup so everything scans 100% fresh. Your photos, albums, favorites, and settings stay untouched."
                } else {
                    "Re-analyzes your local & Google Drive photos and videos on-device while automatically keeping your saved names, combined groups, and pinned people/pets (locked folders are always skipped)."
                },
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            val toggleBg by animateColorAsState(
                targetValue = if (alsoResetGoogleMemory) {
                    MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.45f)
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.65f)
                },
                animationSpec = tween(200),
                label = "rebuildResetBg"
            )
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = toggleBg,
                border = BorderStroke(
                    0.7.dp,
                    if (alsoResetGoogleMemory) MaterialTheme.colorScheme.error.copy(alpha = 0.35f)
                    else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.25f)
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .clickable { alsoResetGoogleMemory = !alsoResetGoogleMemory }
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Also reset saved names & Google backup",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            text = "Clears old People memory so every person & pet starts fresh",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    LuminaSwitch(
                        checked = alsoResetGoogleMemory,
                        activeTrackColor = MaterialTheme.colorScheme.error,
                        onCheckedChange = { alsoResetGoogleMemory = it }
                    )
                }
            }
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = if (alsoResetGoogleMemory) "Reset & Rescan" else "Rebuild",
                primaryDestructive = alsoResetGoogleMemory,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    dismissSmooth()
                    viewModel.rebuildSmartRecognitionIndex(clearSavedPeopleMemory = alsoResetGoogleMemory)
                }
            )
        }
    }

    if (showResetDefaultsDialog) {
        LuminaHyperModalDialog(onDismissRequest = { showResetDefaultsDialog = false }) { dismissSmooth ->
            Text(
                text = "Reset settings?",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = "All display, viewer, playback, and cache limit settings will return to their defaults. Your albums, favorites, and Google account stay untouched.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Reset",
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    dismissSmooth()
                    viewModel.resetSettingsToDefaults()
                }
            )
        }
    }

    if (showAboutDialog) {
        LuminaHyperModalDialog(onDismissRequest = { showAboutDialog = false }) { dismissSmooth ->
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 4.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(RoundedCornerShape(22.dp))
                        .background(Color.White),
                    contentAlignment = Alignment.Center
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_launcher_foreground),
                        contentDescription = "Lumina Gallery",
                        modifier = Modifier.size(96.dp)
                    )
                }
                Text(
                    text = "Lumina Gallery",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold)
                )
                Surface(
                    shape = RoundedCornerShape(50),
                    color = MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)
                ) {
                    Text(
                        text = "Version ${BuildConfig.VERSION_NAME}",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                    )
                }
                Text(
                    text = "Fast 120 Hz unified photo & video gallery for your phone and Google Drive.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                if (uiState.hiddenAlbumCount > 0) {
                    Text(
                        text = "${uiState.hiddenAlbumCount} hidden album(s) · ${uiState.storageStats.cachedMediaCount} indexed Drive items",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHighest,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(46.dp)
                    .oneUiClickable(pressedScale = 0.96f, onClick = dismissSmooth)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        text = "Done",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onSurface
                    )
                }
            }
        }
    }
}

// ============================================================================================
// Samsung One UI Settings Building Blocks
// ============================================================================================

@Composable
private fun OneUiSettingsSection(
    title: String,
    modifier: Modifier = Modifier,
    summary: String? = null,
    content: @Composable ColumnScope.() -> Unit
) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    Column(modifier = modifier.fillMaxWidth()) {
        if (summary == null) Text(
            text = title,
            style = MaterialTheme.typography.labelMedium.copy(
                fontSize = 12.5.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 0.35.sp
            ),
            color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.82f),
            modifier = Modifier.padding(start = 18.dp, bottom = 9.dp)
        )
        Surface(
            shape = OneUiGroupShape,
            color = MaterialTheme.colorScheme.surfaceContainer,
            border = BorderStroke(0.65.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.24f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                if (summary != null) {
                    OneUiActionRow(
                        title = title,
                        subtitle = summary,
                        trailingContent = {
                            Icon(
                                Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                                contentDescription = if (expanded) "Collapse" else "Expand",
                                modifier = Modifier.rotate(if (expanded) 90f else 0f),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        },
                        onClick = { expanded = !expanded }
                    )
                    if (expanded) OneUiDivider()
                }
                if (summary == null || expanded) content()
            }
        }
    }
}

@Composable
private fun OneUiDivider() {
    HorizontalDivider(
        modifier = Modifier.padding(horizontal = 20.dp),
        thickness = 0.55.dp,
        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.42f)
    )
}

@Composable
private fun OneUiAccountRow(
    account: ServiceAccountState.Configured?,
    onSignInClick: () -> Unit,
    onCopyEmail: (String) -> Unit,
    onSignOutClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable {
                if (account != null) onCopyEmail(account.clientEmail) else onSignInClick()
            }
            .padding(horizontal = 20.dp, vertical = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Box(
            modifier = Modifier
                .size(42.dp)
                .clip(RoundedCornerShape(14.dp))
                .background(
                    if (account != null) MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)
                    else MaterialTheme.colorScheme.surfaceContainerHigh
                ),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = if (account != null) Icons.Rounded.CloudDone else Icons.Rounded.CloudOff,
                contentDescription = null,
                tint = if (account != null) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(21.dp)
            )
        }

        Column(modifier = Modifier.weight(1f)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Text(
                    text = "Google Drive",
                    style = MaterialTheme.typography.bodyLarge.copy(
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Medium
                    ),
                    color = MaterialTheme.colorScheme.onSurface
                )
                if (account != null) {
                    Box(
                        modifier = Modifier
                            .size(6.dp)
                            .clip(CircleShape)
                            .background(Color(0xFF4ADE80))
                    )
                }
            }
            Spacer(Modifier.height(2.dp))
            Text(
                text = account?.clientEmail ?: "Tap to sign in with Google",
                style = MaterialTheme.typography.bodySmall.copy(fontSize = 13.sp),
                color = if (account != null) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.primary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }

        if (account != null) {
            Surface(
                shape = RoundedCornerShape(50),
                color = MaterialTheme.colorScheme.error.copy(alpha = 0.10f),
                modifier = Modifier.oneUiClickable(pressedScale = 0.93f, onClick = onSignOutClick)
            ) {
                Text(
                    text = "Sign out",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.error,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                )
            }
        } else {
            Surface(
                shape = RoundedCornerShape(50),
                color = MaterialTheme.colorScheme.primary.copy(alpha = 0.15f),
                modifier = Modifier.oneUiClickable(pressedScale = 0.93f, onClick = onSignInClick)
            ) {
                Text(
                    text = "Sign in",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                )
            }
        }
    }
}

@Composable
private fun OptionalRecognitionRow(
    title: String,
    description: String,
    unavailable: String?,
    state: AiModelPackState,
    checked: Boolean,
    onRetry: () -> Unit,
    onChange: (Boolean) -> Unit
) {
    val status = when {
        unavailable != null -> unavailable
        state is AiModelPackState.Checking -> "Checking installation…"
        state is AiModelPackState.Downloading -> "Downloading ${(100 * state.progress).toInt()}% · ${FormatUtils.formatFileSize(state.totalBytes)}"
        state is AiModelPackState.Ready -> if (checked) "Active on this device" else "Downloaded · Off"
        state is AiModelPackState.NeedsDownload -> {
            val size = FormatUtils.formatFileSize(state.missingBytes)
            if (checked) "Waiting for Wi-Fi · $size" else "$size download on Wi-Fi"
        }
        state is AiModelPackState.Error -> state.message
        else -> ""
    }
    OneUiToggleRow(
        title = title,
        subtitle = if (unavailable != null) status else "$description\n$status",
        checked = checked,
        enabled = checked || (unavailable == null && state !is AiModelPackState.Checking),
        onCheckedChange = onChange
    )
    if (state is AiModelPackState.Error && checked && unavailable == null) {
        TextButton(onClick = onRetry, modifier = Modifier.padding(horizontal = 12.dp)) {
            Text("Retry download")
        }
    } else if (state is AiModelPackState.Downloading) {
        LinearProgressIndicator(
            progress = { state.progress },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 6.dp)
        )
    }
}

@Composable
private fun OneUiToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    enabled: Boolean = true,
    onCheckedChange: (Boolean) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (enabled) 1f else 0.45f)
            .clickable(enabled = enabled) {
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                onCheckedChange(!checked)
            }
            .padding(horizontal = 20.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyLarge.copy(
                    fontSize = 15.5.sp,
                    fontWeight = FontWeight.Normal
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Spacer(Modifier.height(2.dp))
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                overflow = TextOverflow.Clip
            )
        }

        LuminaSwitch(
            checked = checked,
            enabled = enabled,
            onCheckedChange = onCheckedChange
        )
    }
}

@Composable
private fun OneUiValueRow(
    title: String,
    value: String,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(horizontal = 20.dp, vertical = 15.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.bodyLarge.copy(
                fontSize = 15.5.sp,
                fontWeight = FontWeight.Normal
            ),
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f)
        )

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Surface(
                shape = RoundedCornerShape(10.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh
            ) {
                Text(
                    text = value,
                    style = MaterialTheme.typography.labelMedium.copy(
                        fontSize = 12.5.sp,
                        fontWeight = FontWeight.Medium
                    ),
                    color = MaterialTheme.colorScheme.primary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
                )
            }

            Icon(
                imageVector = Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                modifier = Modifier.size(19.dp)
            )
        }
    }
}

@Composable
private fun OneUiActionRow(
    title: String,
    subtitle: String,
    subtitleAccent: Boolean = false,
    enabled: Boolean = true,
    dimWhenDisabled: Boolean = true,
    showChevron: Boolean = false,
    trailingContent: (@Composable () -> Unit)? = null,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (enabled || !dimWhenDisabled) 1f else 0.45f)
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 20.dp, vertical = 14.5.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyLarge.copy(
                    fontSize = 15.5.sp,
                    fontWeight = FontWeight.Normal
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Spacer(Modifier.height(2.dp))
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                color = if (subtitleAccent) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant
                },
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )
        }

        if (trailingContent != null) {
            trailingContent()
        } else if (showChevron) {
            Icon(
                imageVector = Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                modifier = Modifier.size(19.dp)
            )
        }
    }
}

@Composable
private fun OneUiStorageMeterBlock(
    usedBytes: Long,
    maxCacheMb: Int,
    cachedMediaCount: Int,
    cachedFolderCount: Int
) {
    val maxBytes = (maxCacheMb.toLong() * 1024L * 1024L).coerceAtLeast(1L)
    val usedRatio = (usedBytes.toFloat() / maxBytes.toFloat()).coerceIn(0f, 1f)
    val animatedRatio by animateFloatAsState(
        targetValue = usedRatio,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "oneUiCacheBar"
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Bottom
        ) {
            Column {
                Text(
                    text = FormatUtils.formatFileSize(usedBytes),
                    style = MaterialTheme.typography.titleLarge.copy(
                        fontWeight = FontWeight.SemiBold,
                        fontFeatureSettings = "tnum"
                    ),
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = "of ${formatMbLabel(maxCacheMb)} thumbnail cache",
                    style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Surface(
                shape = RoundedCornerShape(10.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh
            ) {
                Text(
                    text = "$cachedMediaCount items · $cachedFolderCount folders",
                    style = MaterialTheme.typography.labelSmall.copy(fontFeatureSettings = "tnum"),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(8.dp)
                .clip(CircleShape)
                .background(MaterialTheme.colorScheme.surfaceContainerHighest)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth(animatedRatio.coerceAtLeast(if (usedBytes > 0L) 0.02f else 0f))
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primary)
            )
        }
    }
}

@Composable
private fun OneUiSmartRecognitionMeterBlock(
    progress: SmartIndexProgress,
    peopleCount: Int,
    petsCount: Int
) {
    val total = progress.totalEligiblePhotos.coerceAtLeast(0)
    val indexed = progress.totalIndexedPhotos.coerceIn(0, total)
    val ratio = if (total > 0) (indexed.toFloat() / total.toFloat()).coerceIn(0f, 1f) else 0f
    val animatedRatio by animateFloatAsState(
        targetValue = ratio,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "oneUiSmartAiBar"
    )
    val percent = scanPercent(indexed, total)

    val titleText = when {
        progress.isDownloadingModels -> "Downloading AI models…"
        progress.isIndexing -> "Scanning library"
        progress.isPausedByUser -> "Library scan paused"
        total > 0 && progress.remainingPhotos == 0 -> "Recognition up to date"
        total > 0 -> "Library scan"
        else -> "People, pets & objects"
    }
    val subtitleText = when {
        progress.isDownloadingModels -> "Downloading on-device models via Google Play Services"
        progress.isIndexing && total > 0 -> "$indexed of $total · " +
            (progress.estimatedRemainingMs?.let(::formatScanEta)
                ?: if (progress.remainingPhotos == 0) "Finishing…" else "Estimating time…")
        progress.isIndexing -> progress.statusText ?: "Preparing scan…"
        progress.isPausedByUser && total > 0 && progress.remainingPhotos > 0 ->
            "${progress.remainingPhotos} remaining · stays paused until you unpause"
        progress.isPausedByUser ->
            "Automatic background scans stay paused until you unpause"
        total > 0 && progress.remainingPhotos > 0 -> "${progress.remainingPhotos} remaining · locked albums skipped"
        total > 0 -> "All $total eligible items indexed · 100% on-device"
        else -> "100% on-device · locked & hidden albums always skipped"
    }
    val countsLine = buildList {
        if (peopleCount > 0) add(if (peopleCount == 1) "1 person" else "$peopleCount people")
        if (petsCount > 0) add(if (petsCount == 1) "1 pet" else "$petsCount pets")
    }.joinToString(" · ")

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Top
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = titleText,
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Spacer(Modifier.height(2.dp))
                Text(
                    text = subtitleText,
                    style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
            if (total > 0) {
                Spacer(Modifier.width(10.dp))
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = if (progress.isIndexing) {
                        MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)
                    } else {
                        MaterialTheme.colorScheme.surfaceContainerHigh
                    }
                ) {
                    Text(
                        text = "$percent%",
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontWeight = FontWeight.SemiBold,
                            fontFeatureSettings = "tnum"
                        ),
                        color = if (progress.isIndexing) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }
        }

        if (progress.isDownloadingModels) {
            LinearProgressIndicator(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(7.dp)
                    .clip(CircleShape),
                color = MaterialTheme.colorScheme.primary,
                trackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                strokeCap = StrokeCap.Round
            )
        } else if (total > 0) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(8.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(animatedRatio.coerceAtLeast(if (indexed > 0) 0.02f else 0f))
                        .fillMaxHeight()
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary)
                )
            }
        }

        if (countsLine.isNotEmpty()) {
            Text(
                text = countsLine,
                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                color = MaterialTheme.colorScheme.primary
            )
        }
    }
}

private data class PickerOption<T>(
    val value: T,
    val label: String,
    val description: String
)

private data class PetToggleOption(
    val entityKind: String,
    val label: String,
    val shortLabel: String,
    val description: String,
    val isOptional: Boolean = false
)

private val PET_TOGGLE_OPTIONS: List<PetToggleOption> = listOf(
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_DOG,
        label = "Dogs",
        shortLabel = "Dogs",
        description = "Dogs & puppies"
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_CAT,
        label = "Cats",
        shortLabel = "Cats",
        description = "Cats & kittens"
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_RABBIT,
        label = "Rabbits",
        shortLabel = "Rabbits",
        description = "Rabbits & bunnies"
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_GUINEA_PIG,
        label = "Guinea Pigs",
        shortLabel = "Guinea pigs",
        description = "Guinea pigs & cavies"
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_SMALL,
        label = "Hamsters & Small Pets",
        shortLabel = "Hamsters",
        description = "Hamsters, gerbils & pet mice"
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_BIRD,
        label = "Pet Birds",
        shortLabel = "Pet birds",
        description = "Parrots, budgies, cockatiels & cage birds",
        isOptional = true
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_HORSE,
        label = "Horses & Ponies",
        shortLabel = "Horses",
        description = "Horses, ponies & foals",
        isOptional = true
    ),
    PetToggleOption(
        entityKind = PersonClusterEntity.KIND_PET_REPTILE,
        label = "Reptiles & Turtles",
        shortLabel = "Reptiles",
        description = "Turtles, tortoises, lizards, geckos & pet snakes",
        isOptional = true
    )
)

internal fun formatEnabledPetsSummary(enabledKinds: Set<String>): String {
    val active = PET_TOGGLE_OPTIONS.filter { it.entityKind in enabledKinds }
    return when {
        active.isEmpty() -> "Off · all 75+ animals still searchable"
        enabledKinds == UserPreferences.DEFAULT_ENABLED_PET_SPECIES -> "Default pets (5)"
        enabledKinds == UserPreferences.ALL_PET_SPECIES -> "All 8 pet types"
        active.size <= 3 -> active.joinToString(", ") { it.shortLabel }
        else -> "${active.size} selected · ${active.take(2).joinToString(", ") { it.shortLabel }} + ${active.size - 2} more"
    }
}

@Composable
private fun PetDetectionSheetContent(
    enabledKinds: Set<String>,
    onToggleKind: (String, Boolean) -> Unit,
    onSetKinds: (Set<String>) -> Unit
) {
    val coreOptions = remember { PET_TOGGLE_OPTIONS.filterNot { it.isOptional } }
    val optionalOptions = remember { PET_TOGGLE_OPTIONS.filter { it.isOptional } }
    val isDefaultSelection = enabledKinds == UserPreferences.DEFAULT_ENABLED_PET_SPECIES

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(horizontal = 16.dp)
            .padding(bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Pets to detect",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                if (!isDefaultSelection) {
                    TextButton(onClick = { onSetKinds(UserPreferences.DEFAULT_ENABLED_PET_SPECIES) }) {
                        Text("Defaults", fontWeight = FontWeight.SemiBold)
                    }
                }
                if (enabledKinds.isNotEmpty()) {
                    TextButton(onClick = { onSetKinds(emptySet()) }) {
                        Text("All off", fontWeight = FontWeight.Medium)
                    }
                }
            }
        }

        Text(
            text = "Choose which pets are detected and grouped in People & Pets. Named or favorited pets stay visible, and all 75+ animals remain searchable in Search.",
            style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(horizontal = 8.dp)
        )

        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 460.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            contentPadding = PaddingValues(vertical = 2.dp)
        ) {
            item(key = "hdr_core") {
                Text(
                    text = "DEFAULT PETS",
                    style = MaterialTheme.typography.labelSmall.copy(
                        fontWeight = FontWeight.SemiBold,
                        letterSpacing = 0.6.sp
                    ),
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(start = 8.dp, top = 2.dp, bottom = 2.dp)
                )
            }
            items(coreOptions, key = { it.entityKind }) { opt ->
                PetToggleCard(
                    option = opt,
                    checked = opt.entityKind in enabledKinds,
                    onCheckedChange = { onToggleKind(opt.entityKind, it) }
                )
            }
            item(key = "hdr_optional") {
                Column(
                    modifier = Modifier.padding(start = 8.dp, end = 8.dp, top = 8.dp, bottom = 2.dp),
                    verticalArrangement = Arrangement.spacedBy(2.dp)
                ) {
                    Text(
                        text = "LESS COMMON PETS (OPT-IN)",
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontWeight = FontWeight.SemiBold,
                            letterSpacing = 0.6.sp
                        ),
                        color = MaterialTheme.colorScheme.primary
                    )
                    Text(
                        text = "Off by default so wild birds, farm animals, and zoo reptiles stay out of People & Pets.",
                        style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.sp),
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            items(optionalOptions, key = { it.entityKind }) { opt ->
                PetToggleCard(
                    option = opt,
                    checked = opt.entityKind in enabledKinds,
                    onCheckedChange = { onToggleKind(opt.entityKind, it) }
                )
            }
            item(key = "pet_sheet_footer") {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.65f),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 4.dp)
                ) {
                    Text(
                        text = "Turning a pet off hides unnamed groups immediately. If you enable a new pet type for older photos, use Rebuild index under Recognition tools.",
                        style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.sp),
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun PetToggleCard(
    option: PetToggleOption,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    val cardBg by animateColorAsState(
        targetValue = if (checked) {
            MaterialTheme.colorScheme.primary.copy(alpha = 0.11f)
        } else {
            MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.55f)
        },
        animationSpec = tween(180),
        label = "petOptBg"
    )
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = cardBg,
        border = BorderStroke(
            width = if (checked) 1.dp else 0.6.dp,
            color = if (checked) MaterialTheme.colorScheme.primary.copy(alpha = 0.40f)
            else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.22f)
        ),
        modifier = Modifier
            .fillMaxWidth()
            .oneUiClickable(pressedScale = 0.985f) { onCheckedChange(!checked) }
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = option.label,
                    style = MaterialTheme.typography.bodyLarge.copy(
                        fontSize = 15.5.sp,
                        fontWeight = if (checked) FontWeight.SemiBold else FontWeight.Normal
                    ),
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = option.description,
                    style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            LuminaSwitch(
                checked = checked,
                onCheckedChange = onCheckedChange
            )
        }
    }
}

@Composable
private fun <T> OneUiPickerSheetContent(
    title: String,
    options: List<PickerOption<T>>,
    selected: T,
    onSelect: (T) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(horizontal = 16.dp)
            .padding(bottom = 22.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium.copy(
                fontSize = 19.sp,
                fontWeight = FontWeight.SemiBold
            ),
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp)
        )

        options.forEach { opt ->
            val isSelected = opt.value == selected
            val cardBg by animateColorAsState(
                targetValue = if (isSelected) {
                    MaterialTheme.colorScheme.primary.copy(alpha = 0.13f)
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.55f)
                },
                animationSpec = tween(180),
                label = "pickerOptBg"
            )
            Surface(
                shape = RoundedCornerShape(20.dp),
                color = cardBg,
                border = BorderStroke(
                    width = if (isSelected) 1.dp else 0.6.dp,
                    color = if (isSelected) MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                    else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.22f)
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .oneUiClickable(pressedScale = 0.98f) { onSelect(opt.value) }
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 13.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = opt.label,
                            style = MaterialTheme.typography.bodyLarge.copy(
                                fontSize = 15.5.sp,
                                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal
                            ),
                            color = if (isSelected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            }
                        )
                        Text(
                            text = opt.description,
                            style = MaterialTheme.typography.bodySmall.copy(fontSize = 12.5.sp),
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    Box(
                        modifier = Modifier
                            .size(24.dp)
                            .clip(CircleShape)
                            .background(
                                if (isSelected) MaterialTheme.colorScheme.primary
                                else Color.Transparent
                            )
                            .border(
                                width = if (isSelected) 0.dp else 1.4.dp,
                                color = if (isSelected) Color.Transparent
                                else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f),
                                shape = CircleShape
                            ),
                        contentAlignment = Alignment.Center
                    ) {
                        if (isSelected) {
                            Icon(
                                imageVector = Icons.Rounded.Check,
                                contentDescription = "Selected",
                                tint = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.size(15.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}

private fun themeModeLabel(mode: ThemeMode): String = when (mode) {
    ThemeMode.AMOLED_BLACK -> "AMOLED black"
    ThemeMode.DARK -> "Dark"
    ThemeMode.LIGHT -> "Light"
    ThemeMode.SYSTEM -> "Match system"
}

private fun startTabLabel(tab: MainTab): String = when (tab) {
    MainTab.PICTURES -> "Pictures"
    MainTab.ALBUMS -> "Albums"
    MainTab.STORIES -> "Stories"
}

private fun gridColumnsLabel(columns: Int): String =
    if (columns == 1) "1 column" else "$columns columns"

private fun formatMbLabel(mb: Int): String =
    if (mb >= 1024) String.format(Locale.US, "%.1f GB", mb / 1024f) else "$mb MB"

private fun nearestCachePreset(mb: Int): Int {
    val presets = listOf(250, 500, 750, 1024, 1536, 2048)
    return presets.minByOrNull { kotlin.math.abs(it - mb) } ?: 500
}

@Composable
private fun ExternalGalleryPickerSheetContent(
    installedApps: List<InstalledGalleryApp>,
    selectedPackage: String,
    onSelect: (packageName: String, label: String) -> Unit
) {
    val context = LocalContext.current

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(bottom = 20.dp)
    ) {
        Text(
            text = "External gallery app",
            style = MaterialTheme.typography.titleMedium.copy(
                fontSize = 19.sp,
                fontWeight = FontWeight.SemiBold
            ),
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.padding(horizontal = 24.dp, vertical = 6.dp)
        )
        Text(
            text = "Choose which app opens when tapping \"Open in…\" inside the viewer's ⋮ menu",
            style = MaterialTheme.typography.bodySmall.copy(fontSize = 13.sp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(start = 24.dp, end = 24.dp, bottom = 12.dp)
        )

        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 420.dp)
        ) {
            item(key = "ask_every_time") {
                val isSelected = selectedPackage.isBlank()
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelect("", "") }
                        .padding(horizontal = 24.dp, vertical = 14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(36.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(MaterialTheme.colorScheme.surfaceContainerHighest),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.OpenInNew,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Ask every time",
                            style = MaterialTheme.typography.bodyLarge.copy(
                                fontSize = 16.sp,
                                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal
                            ),
                            color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            text = "Show the Android app chooser each time",
                            style = MaterialTheme.typography.bodySmall.copy(fontSize = 13.sp),
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    if (isSelected) {
                        Icon(
                            imageVector = Icons.Rounded.Check,
                            contentDescription = "Selected",
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(22.dp)
                        )
                    } else {
                        Spacer(Modifier.width(22.dp))
                    }
                }
                if (installedApps.isNotEmpty()) {
                    HorizontalDivider(
                        modifier = Modifier.padding(horizontal = 24.dp),
                        thickness = 0.5.dp,
                        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f)
                    )
                }
            }

            itemsIndexed(
                items = installedApps,
                key = { _, app -> app.packageName }
            ) { idx, app ->
                val isSelected = app.packageName == selectedPackage
                val appIconBitmap = remember(app.packageName) {
                    runCatching {
                        context.packageManager.getApplicationIcon(app.packageName)
                            .toBitmap(width = 96, height = 96)
                            .asImageBitmap()
                    }.getOrNull()
                }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelect(app.packageName, app.label) }
                        .padding(horizontal = 24.dp, vertical = 13.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    if (appIconBitmap != null) {
                        Image(
                            bitmap = appIconBitmap,
                            contentDescription = null,
                            modifier = Modifier
                                .size(36.dp)
                                .clip(RoundedCornerShape(10.dp))
                        )
                    } else {
                        Box(
                            modifier = Modifier
                                .size(36.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(MaterialTheme.colorScheme.surfaceContainerHighest),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.OpenInNew,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(20.dp)
                            )
                        }
                    }

                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = app.label,
                            style = MaterialTheme.typography.bodyLarge.copy(
                                fontSize = 16.sp,
                                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal
                            ),
                            color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = app.capabilitySummary,
                            style = MaterialTheme.typography.bodySmall.copy(fontSize = 13.sp),
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }

                    if (isSelected) {
                        Icon(
                            imageVector = Icons.Rounded.Check,
                            contentDescription = "Selected",
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(22.dp)
                        )
                    } else {
                        Spacer(Modifier.width(22.dp))
                    }
                }
                if (idx < installedApps.lastIndex) {
                    HorizontalDivider(
                        modifier = Modifier.padding(horizontal = 24.dp),
                        thickness = 0.5.dp,
                        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f)
                    )
                }
            }
        }
    }
}
