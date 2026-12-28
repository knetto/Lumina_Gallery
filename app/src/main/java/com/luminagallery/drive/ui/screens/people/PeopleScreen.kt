package com.luminagallery.drive.ui.screens.people

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitLongPressOrCancellation
import androidx.compose.foundation.gestures.calculateCentroidSize
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items as lazyItems
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.itemsIndexed as gridItemsIndexed
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.CompareArrows
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Block
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.KeyboardArrowUp
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Merge
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.Pets
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material.icons.rounded.ZoomIn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChangedIgnoreConsumed
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import coil3.request.crossfade
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.repository.DriveThumbnailRequest
import com.luminagallery.drive.data.repository.LocalThumbnailRequest
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.SmartIndexProgress
import com.luminagallery.drive.data.repository.ai.formatScanEta
import com.luminagallery.drive.data.repository.ai.scanPercent
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.ui.components.AlbumCoverMorphInfo
import com.luminagallery.drive.ui.components.LocalAlbumTransitionOrigin
import com.luminagallery.drive.ui.components.LocalNavScopeId
import com.luminagallery.drive.ui.components.LocalScreenRootCoords
import com.luminagallery.drive.ui.components.LuminaControlMath
import com.luminagallery.drive.ui.components.LuminaDialogActionRow
import com.luminagallery.drive.ui.components.LuminaHyperModalDialog
import com.luminagallery.drive.ui.components.LuminaSheetHandle
import com.luminagallery.drive.ui.components.LuminaSnackbarHost
import com.luminagallery.drive.ui.components.LuminaSwitch
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.luminaStaggeredReveal
import com.luminagallery.drive.ui.components.rememberLuminaStaggerState
import com.luminagallery.drive.ui.components.PersonAvatar
import com.luminagallery.drive.ui.components.blockSystemEdgeBackHorizontalScroll
import com.luminagallery.drive.ui.components.computeSettledScreenBounds
import com.luminagallery.drive.ui.components.oneUiClickable
import com.luminagallery.drive.ui.components.revealItemForReturnMorph
import com.luminagallery.drive.ui.screens.viewer.drawCameraFocusBrackets
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.hypot
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
fun PeopleScreen(
    viewModel: PeopleViewModel,
    onNavigateBack: () -> Unit,
    onOpenPerson: (personId: String) -> Unit,
    lastViewedPersonId: String? = null,
    onConsumedLastViewedPersonId: () -> Unit = {}
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    val gridState = rememberLazyGridState()

    val notifPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { /* Background scan runs either way; permission only enables lock-screen progress notification */ }

    val startBackgroundScan: () -> Unit = {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            notifPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        viewModel.scanEntireLibrary()
    }

    var showOverflowMenu by remember { mutableStateOf(false) }
    var multiCombineSources by remember { mutableStateOf<List<PersonSummary>?>(null) }
    var combineSingleSourcePerson by remember { mutableStateOf<PersonSummary?>(null) }
    var showRebuildConfirmDialog by remember { mutableStateOf(false) }
    var renameTargetPerson by remember { mutableStateOf<PersonSummary?>(null) }
    var showHideSingleUnnamedDialog by remember { mutableStateOf<List<String>?>(null) }
    var fullPhotoPreview by remember { mutableStateOf<PersonPhotoPreviewRequest?>(null) }
    var inspectedPossiblePrompt by remember { mutableStateOf<TeachAiReviewItemUi.PossibleMatch?>(null) }
    var showLibraryReviewSheet by remember { mutableStateOf(false) }
    var categoryFilter by rememberSaveable { mutableIntStateOf(0) } // 0 = All, 1 = People, 2 = Pets
    var isPeopleSearchActive by rememberSaveable { mutableStateOf(false) }
    var peopleSearchQuery by rememberSaveable { mutableStateOf("") }

    // Drag-to-combine state (hold & drag any person circle onto another person circle)
    var draggedPerson by remember { mutableStateOf<PersonSummary?>(null) }
    var dragPointerOffset by remember { mutableStateOf(Offset.Zero) }
    var hoveredMergeTargetId by remember { mutableStateOf<String?>(null) }
    var pendingDragCombinePair by remember { mutableStateOf<Pair<PersonSummary, PersonSummary>?>(null) }
    var autoScrollSpeed by remember { mutableFloatStateOf(0f) }

    BackHandler(
        enabled = uiState.isSelectionMode || draggedPerson != null || isPeopleSearchActive ||
            uiState.showSinglePhotoSection || uiState.showHiddenSection
    ) {
        if (draggedPerson != null) {
            draggedPerson = null
            hoveredMergeTargetId = null
            autoScrollSpeed = 0f
        } else if (uiState.isSelectionMode) {
            viewModel.clearSelection()
        } else if (isPeopleSearchActive) {
            isPeopleSearchActive = false
            peopleSearchQuery = ""
        } else if (uiState.showSinglePhotoSection) {
            viewModel.toggleShowSinglePhotoSection()
        } else {
            viewModel.toggleShowHidden()
        }
    }

    LaunchedEffect(uiState.snackbarMessage) {
        val msg = uiState.snackbarMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.clearSnackbar()
    }

    val rawActiveList = when {
        uiState.showHiddenSection -> uiState.hiddenPersons
        uiState.showSinglePhotoSection -> uiState.singlePhotoPersons
        else -> uiState.visiblePersons
    }
    val humanCount = remember(rawActiveList) { rawActiveList.count { !it.isPet } }
    val petCount = remember(rawActiveList) { rawActiveList.count { it.isPet } }
    val showCategoryChips = !uiState.showHiddenSection && !uiState.showSinglePhotoSection && humanCount > 0 && petCount > 0
    val effectiveFilter = if (showCategoryChips) categoryFilter else 0
    LaunchedEffect(effectiveFilter) {
        viewModel.setCategoryFilter(effectiveFilter)
    }
    val lifecycleOwner = LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        viewModel.onEnterPeopleScreen()
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_START -> viewModel.onEnterPeopleScreen()
                Lifecycle.Event.ON_STOP -> viewModel.onPeopleScreenStopped()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            viewModel.onLeavePeopleScreen()
        }
    }
    val activeList = remember(rawActiveList, effectiveFilter, peopleSearchQuery) {
        val byKind = when (effectiveFilter) {
            1 -> rawActiveList.filterNot { it.isPet }
            2 -> rawActiveList.filter { it.isPet }
            else -> rawActiveList
        }
        val q = peopleSearchQuery.trim()
        if (q.isEmpty()) {
            byKind
        } else {
            byKind.filter { p ->
                p.displayTitle.contains(q, ignoreCase = true) ||
                    (p.petSpeciesLabel?.contains(q, ignoreCase = true) == true) ||
                    (p.yearSpanLabel?.contains(q, ignoreCase = true) == true)
            }
        }
    }
    val activeById = remember(activeList) { activeList.associateBy { it.personId } }

    val showReviewAllChip = !uiState.showHiddenSection &&
        !uiState.showSinglePhotoSection &&
        !uiState.isSelectionMode &&
        peopleSearchQuery.isBlank() &&
        uiState.unifiedLibraryReviewItems.isNotEmpty()
    val showFilterOrReviewBar = showCategoryChips || showReviewAllChip

    LaunchedEffect(
        showLibraryReviewSheet,
        uiState.activeLibraryReviewSession.isEmpty(),
        uiState.isCheckingLibraryFollowUp,
        uiState.canCheckLibraryFollowUp
    ) {
        if (!showLibraryReviewSheet) return@LaunchedEffect
        if (uiState.activeLibraryReviewSession.isEmpty() && !uiState.isCheckingLibraryFollowUp) {
            if (uiState.canCheckLibraryFollowUp) {
                viewModel.checkLibraryReviewFollowUpInSheet()
            } else {
                showLibraryReviewSheet = false
                viewModel.closeLibraryReviewSession()
            }
        }
    }

    val returnMorphMarginPx = remember(density) { with(density) { 12.dp.roundToPx() } }
    LaunchedEffect(
        lastViewedPersonId,
        activeList,
        uiState.showHiddenSection,
        uiState.showSinglePhotoSection,
        uiState.isSelectionMode,
        uiState.activeReviewDeck,
        uiState.reviewBatchCompleted,
        uiState.pendingReviewCount,
        uiState.progress,
        showFilterOrReviewBar,
        isPeopleSearchActive,
        peopleSearchQuery
    ) {
        val targetId = lastViewedPersonId ?: return@LaunchedEffect
        val alreadyVisible = gridState.layoutInfo.visibleItemsInfo.any { it.key == targetId }
        if (alreadyVisible) {
            onConsumedLastViewedPersonId()
            return@LaunchedEffect
        }
        val prog = uiState.progress
        var offset = 0
        if (isPeopleSearchActive && !uiState.isSelectionMode) offset += 1
        if (prog.isIndexing || prog.isDownloadingModels || prog.remainingPhotos > 0 || prog.isPausedByUser) offset += 1
        if (showFilterOrReviewBar) offset += 1
        val hasTopReviewCard = !uiState.showHiddenSection && !uiState.showSinglePhotoSection &&
            !uiState.isSelectionMode && peopleSearchQuery.isBlank() &&
            (uiState.activeReviewDeck.isNotEmpty() ||
                (uiState.reviewBatchCompleted && uiState.pendingReviewCount > 0))
        if (hasTopReviewCard) offset += 1
        if (uiState.showSinglePhotoSection && activeList.isNotEmpty()) offset += 1
        val idx = activeList.indexOfFirst { it.personId == targetId }
        if (idx >= 0) {
            gridState.revealItemForReturnMorph(offset + idx, returnMorphMarginPx)
            onConsumedLastViewedPersonId()
        }
    }

    val latestActiveById by rememberUpdatedState(activeById)
    val latestIsSelectionMode by rememberUpdatedState(uiState.isSelectionMode)
    val latestCanDragCombine by rememberUpdatedState(!uiState.isSelectionMode && activeList.size >= 2)
    val dragTravelThresholdPx = remember(density) { with(density) { 18.dp.toPx() } }
    val autoScrollZonePx = remember(density) { with(density) { 64.dp.toPx() } }
    val maxAutoScrollSpeedPx = remember(density) { with(density) { 16.dp.toPx() } }
    val floatingAvatarSizeDp = 96.dp
    val floatingAvatarHalfPx = remember(density) { with(density) { (floatingAvatarSizeDp / 2).toPx() } }
    val floatingLiftUpPx = remember(density) { with(density) { 18.dp.toPx() } }
    val gridHorizontalPaddingPx = remember(density) { with(density) { 16.dp.toPx() } }

    fun findPersonAt(
        offset: Offset,
        excludePersonId: String? = null,
        expectedEntityKind: String? = null
    ): PersonSummary? {
        val layoutInfo = gridState.layoutInfo
        val adjustedX = offset.x - gridHorizontalPaddingPx
        val adjustedY = offset.y - layoutInfo.beforeContentPadding
        val hit = layoutInfo.visibleItemsInfo.firstOrNull { itemInfo ->
            val personId = itemInfo.key as? String ?: return@firstOrNull false
            if (personId == excludePersonId) return@firstOrNull false
            val cand = latestActiveById[personId] ?: return@firstOrNull false
            if (expectedEntityKind != null) {
                val expectedIsPet = expectedEntityKind != com.luminagallery.drive.data.local.entity.PersonClusterEntity.KIND_HUMAN
                if (cand.isPet != expectedIsPet) return@firstOrNull false
            }
            val left = itemInfo.offset.x.toFloat()
            val top = itemInfo.offset.y.toFloat()
            val right = left + itemInfo.size.width
            val bottom = top + itemInfo.size.height
            adjustedX in left..right && adjustedY in top..bottom
        } ?: return null
        return latestActiveById[hit.key as? String]
    }

    fun findDropTargetPerson(
        pointerPos: Offset,
        excludePersonId: String,
        expectedEntityKind: String
    ): PersonSummary? =
        findPersonAt(pointerPos, excludePersonId = excludePersonId, expectedEntityKind = expectedEntityKind)
            ?: findPersonAt(
                Offset(pointerPos.x, pointerPos.y - floatingLiftUpPx),
                excludePersonId = excludePersonId,
                expectedEntityKind = expectedEntityKind
            )

    LaunchedEffect(autoScrollSpeed) {
        if (autoScrollSpeed == 0f) return@LaunchedEffect
        while (isActive && autoScrollSpeed != 0f) {
            gridState.scrollBy(autoScrollSpeed)
            val activeDrag = draggedPerson
            if (activeDrag != null) {
                val targetId = findDropTargetPerson(
                    pointerPos = dragPointerOffset,
                    excludePersonId = activeDrag.personId,
                    expectedEntityKind = activeDrag.entityKind
                )?.personId
                if (targetId != hoveredMergeTargetId) {
                    hoveredMergeTargetId = targetId
                    if (targetId != null) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    }
                }
            }
            delay(16L)
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { LuminaSnackbarHost(snackbarHostState) },
        topBar = {
            TopAppBar(
                title = {
                    val modeKey = when {
                        uiState.isSelectionMode -> 3
                        uiState.showHiddenSection -> 2
                        uiState.showSinglePhotoSection -> 1
                        else -> 0
                    }
                    val titleStr = when (modeKey) {
                        3 -> "${uiState.selectedPersonIds.size} selected"
                        2 -> "Hidden people & pets"
                        1 -> "Single-photo faces & pets"
                        else -> "People & pets"
                    }
                    val subtitleStr = when {
                        uiState.isSelectionMode -> "Tap people to combine or manage"
                        uiState.showHiddenSection -> "${uiState.hiddenPersons.size} hidden"
                        uiState.showSinglePhotoSection -> "${uiState.singlePhotoPersons.size} single-photo · drag to combine"
                        uiState.visiblePersons.size >= 2 -> "${uiState.visiblePersons.size} groups · Drag onto another to combine"
                        uiState.visiblePersons.size == 1 -> "1 group · Local & Drive"
                        else -> "Local & Drive"
                    }
                    AnimatedContent(
                        targetState = modeKey,
                        transitionSpec = {
                            val dir = if (targetState >= initialState) 1 else -1
                            (slideInVertically(tween(220, easing = OneUiMotion.FluidEasing)) { dir * 16 } +
                                fadeIn(tween(180)))
                                .togetherWith(
                                    slideOutVertically(tween(160, easing = OneUiMotion.FluidEasing)) { -dir * 12 } +
                                        fadeOut(tween(120))
                                )
                        },
                        label = "peopleTitleModeTransition"
                    ) { _ ->
                        Column {
                            Text(
                                text = titleStr,
                                style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold)
                            )
                            Text(
                                text = subtitleStr,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                },
                navigationIcon = {
                    IconButton(
                        onClick = {
                            if (uiState.isSelectionMode) {
                                viewModel.clearSelection()
                            } else if (uiState.showHiddenSection) {
                                viewModel.toggleShowHidden()
                            } else if (uiState.showSinglePhotoSection) {
                                viewModel.toggleShowSinglePhotoSection()
                            } else {
                                onNavigateBack()
                            }
                        }
                    ) {
                        Icon(
                            imageVector = if (uiState.isSelectionMode) Icons.Rounded.Close else Icons.AutoMirrored.Rounded.ArrowBack,
                            contentDescription = "Back"
                        )
                    }
                },
                actions = {
                    if (!uiState.isSelectionMode && rawActiveList.size >= 6) {
                        IconButton(
                            onClick = {
                                isPeopleSearchActive = !isPeopleSearchActive
                                if (!isPeopleSearchActive) peopleSearchQuery = ""
                            }
                        ) {
                            Icon(
                                imageVector = if (isPeopleSearchActive) Icons.Rounded.Close else Icons.Rounded.Search,
                                contentDescription = if (isPeopleSearchActive) "Close search" else "Search people & pets"
                            )
                        }
                    }
                    if (!uiState.isSelectionMode && activeList.size >= 2) {
                        TextButton(onClick = { viewModel.enterSelectionMode() }) {
                            Icon(
                                imageVector = Icons.Rounded.Merge,
                                contentDescription = null,
                                modifier = Modifier.size(17.dp)
                            )
                            Spacer(Modifier.width(5.dp))
                            Text("Combine", fontWeight = FontWeight.SemiBold)
                        }
                    }
                    if (!uiState.isSelectionMode) {
                        Box {
                            IconButton(onClick = { showOverflowMenu = true }) {
                                Icon(Icons.Rounded.MoreVert, contentDescription = "More options")
                            }
                            DropdownMenu(
                                expanded = showOverflowMenu,
                                onDismissRequest = { showOverflowMenu = false },
                                shape = RoundedCornerShape(20.dp),
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
                            ) {
                                DropdownMenuItem(
                                    text = {
                                        Text(
                                            if (uiState.showHiddenSection) "Show active people"
                                            else "Hidden people (${uiState.hiddenPersons.size})"
                                        )
                                    },
                                    onClick = {
                                        showOverflowMenu = false
                                        viewModel.toggleShowHidden()
                                    }
                                )
                                if (uiState.singlePhotoPersons.isNotEmpty() || uiState.showSinglePhotoSection) {
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                if (uiState.showSinglePhotoSection) "Show grouped people"
                                                else "Single-photo (${uiState.singlePhotoPersons.size})"
                                            )
                                        },
                                        onClick = {
                                            showOverflowMenu = false
                                            viewModel.toggleShowSinglePhotoSection()
                                        }
                                    )
                                }
                                if (uiState.progress.isPausedByUser) {
                                    DropdownMenuItem(
                                        text = { Text("Resume library scan") },
                                        onClick = {
                                            showOverflowMenu = false
                                            startBackgroundScan()
                                        }
                                    )
                                } else if (uiState.progress.isIndexing) {
                                    DropdownMenuItem(
                                        text = { Text("Pause library scan") },
                                        onClick = {
                                            showOverflowMenu = false
                                            viewModel.pauseScan()
                                        }
                                    )
                                } else {
                                    DropdownMenuItem(
                                        text = { Text("Scan entire library") },
                                        onClick = {
                                            showOverflowMenu = false
                                            startBackgroundScan()
                                        }
                                    )
                                    if (uiState.progress.remainingPhotos > 0) {
                                        DropdownMenuItem(
                                            text = { Text("Pause library scan") },
                                            onClick = {
                                                showOverflowMenu = false
                                                viewModel.pauseScan()
                                            }
                                        )
                                    }
                                }
                                DropdownMenuItem(
                                    text = { Text("Rebuild People & Objects") },
                                    onClick = {
                                        showOverflowMenu = false
                                        showRebuildConfirmDialog = true
                                    }
                                )
                            }
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background
                )
            )
        }
    ) { innerPadding ->
        val peopleGridStagger = rememberLuminaStaggerState(uiState.showHiddenSection)
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            LazyVerticalGrid(
                columns = GridCells.Fixed(3),
                state = gridState,
                contentPadding = PaddingValues(
                    start = 16.dp,
                    end = 16.dp,
                    top = 8.dp,
                    bottom = if (uiState.isSelectionMode) 116.dp else 32.dp
                ),
                horizontalArrangement = Arrangement.spacedBy(14.dp),
                verticalArrangement = Arrangement.spacedBy(18.dp),
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInput(gridState) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            val longPress = awaitLongPressOrCancellation(down.id) ?: return@awaitEachGesture
                            val hitPerson = findPersonAt(longPress.position) ?: return@awaitEachGesture

                            // If already in selection mode or only 1 person exists, toggle selection cleanly
                            // and consume UP on Initial so releasing never fires a phantom click!
                            if (!latestCanDragCombine) {
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                if (latestIsSelectionMode) {
                                    viewModel.togglePersonSelected(hitPerson.personId)
                                } else {
                                    viewModel.enterSelectionMode(hitPerson.personId)
                                }
                                while (true) {
                                    val event = awaitPointerEvent(PointerEventPass.Initial)
                                    event.changes.forEach { it.consume() }
                                    if (event.changes.none { it.pressed }) {
                                        break
                                    }
                                }
                                return@awaitEachGesture
                            }

                            var lastPos = longPress.position
                            var totalTravelPx = 0f
                            draggedPerson = hitPerson
                            dragPointerOffset = longPress.position
                            hoveredMergeTargetId = null
                            autoScrollSpeed = 0f
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)

                            try {
                                while (true) {
                                    val event = awaitPointerEvent(PointerEventPass.Initial)
                                    val activeChange = event.changes.firstOrNull { it.id == longPress.id }
                                        ?: event.changes.firstOrNull()
                                        ?: break
                                    val moved = activeChange.positionChangedIgnoreConsumed()
                                    val pos = activeChange.position
                                    val isPressed = activeChange.pressed
                                    event.changes.forEach { it.consume() }

                                    if (!isPressed) {
                                        val activeDragged = draggedPerson
                                        val dropTargetId = hoveredMergeTargetId
                                        val travel = totalTravelPx
                                        draggedPerson = null
                                        hoveredMergeTargetId = null
                                        autoScrollSpeed = 0f

                                        val dropTarget = dropTargetId?.let { latestActiveById[it] }
                                        when {
                                            activeDragged != null && dropTarget != null && dropTarget.personId != activeDragged.personId -> {
                                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                                pendingDragCombinePair = activeDragged to dropTarget
                                            }
                                            activeDragged != null && travel < dragTravelThresholdPx -> {
                                                viewModel.enterSelectionMode(activeDragged.personId)
                                            }
                                        }
                                        break
                                    }
                                    if (moved) {
                                        totalTravelPx += hypot(pos.x - lastPos.x, pos.y - lastPos.y)
                                        lastPos = pos
                                        dragPointerOffset = pos

                                        val nextTargetId = findDropTargetPerson(
                                            pointerPos = pos,
                                            excludePersonId = hitPerson.personId,
                                            expectedEntityKind = hitPerson.entityKind
                                        )?.personId
                                        if (nextTargetId != hoveredMergeTargetId) {
                                            hoveredMergeTargetId = nextTargetId
                                            if (nextTargetId != null) {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            }
                                        }

                                        val viewportH = gridState.layoutInfo.viewportSize.height.toFloat()
                                        autoScrollSpeed = when {
                                            viewportH > 0f && pos.y < autoScrollZonePx -> {
                                                val f = ((autoScrollZonePx - pos.y) / autoScrollZonePx).coerceIn(0f, 1f)
                                                -maxAutoScrollSpeedPx * f
                                            }
                                            viewportH > 0f && pos.y > viewportH - autoScrollZonePx -> {
                                                val f = ((pos.y - (viewportH - autoScrollZonePx)) / autoScrollZonePx).coerceIn(0f, 1f)
                                                maxAutoScrollSpeedPx * f
                                            }
                                            else -> 0f
                                        }
                                    }
                                }
                            } catch (ce: CancellationException) {
                                draggedPerson = null
                                hoveredMergeTargetId = null
                                autoScrollSpeed = 0f
                                throw ce
                            }
                        }
                    }
            ) {
                // Inline quick-search field for jumping straight to any named person or pet
                if (isPeopleSearchActive && !uiState.isSelectionMode) {
                    item(key = "people_search_bar", span = { GridItemSpan(maxLineSpan) }) {
                        OutlinedTextField(
                            value = peopleSearchQuery,
                            onValueChange = { peopleSearchQuery = it },
                            placeholder = { Text("Search name, dog, cat, or year…") },
                            leadingIcon = {
                                Icon(
                                    imageVector = Icons.Rounded.Search,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                            },
                            trailingIcon = if (peopleSearchQuery.isNotEmpty()) {
                                {
                                    IconButton(onClick = { peopleSearchQuery = "" }) {
                                        Icon(Icons.Rounded.Close, contentDescription = "Clear", modifier = Modifier.size(18.dp))
                                    }
                                }
                            } else null,
                            singleLine = true,
                            shape = RoundedCornerShape(18.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .animateItem(
                                    fadeInSpec = tween(190, easing = OneUiMotion.FluidEasing),
                                    fadeOutSpec = tween(140),
                                    placementSpec = OneUiMotion.smoothPlacementSpring()
                                )
                        )
                    }
                }

                // Live scan status banner (collects high-frequency scanProgress locally so per-photo
                // progress ticks never recompose the entire PeopleScreen avatar grid!)
                val prog = uiState.progress
                if (prog.isIndexing || prog.isDownloadingModels || prog.remainingPhotos > 0 || prog.isPausedByUser) {
                    item(key = "smart_scan_banner", span = { GridItemSpan(maxLineSpan) }) {
                        val liveProgress by viewModel.scanProgress.collectAsStateWithLifecycle()
                        SmartScanProgressBanner(
                            progress = liveProgress,
                            onScanAll = startBackgroundScan,
                            onPause = viewModel::pauseScan
                        )
                    }
                }

                // Clean All / People / Pets filter chips + 1-tap back-to-back "Review all" pill
                if (showFilterOrReviewBar) {
                    item(key = "people_pet_filter_bar", span = { GridItemSpan(maxLineSpan) }) {
                        LazyRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            if (showReviewAllChip) {
                                item(key = "chip_review_all") {
                                    Surface(
                                        shape = RoundedCornerShape(10.dp),
                                        color = MaterialTheme.colorScheme.primaryContainer,
                                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.32f)),
                                        modifier = Modifier
                                            .height(32.dp)
                                            .clip(RoundedCornerShape(10.dp))
                                            .oneUiClickable(pressedScale = 0.95f) {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                viewModel.startLibraryReviewSession()
                                                showLibraryReviewSheet = true
                                            }
                                    ) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(5.dp),
                                            modifier = Modifier.padding(horizontal = 11.dp)
                                        ) {
                                            Icon(
                                                imageVector = Icons.Rounded.AutoAwesome,
                                                contentDescription = null,
                                                tint = MaterialTheme.colorScheme.primary,
                                                modifier = Modifier.size(15.dp)
                                            )
                                            Text(
                                                text = "Review all (${uiState.unifiedLibraryReviewItems.size})",
                                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                                color = MaterialTheme.colorScheme.onPrimaryContainer
                                            )
                                        }
                                    }
                                }
                            }
                            if (showCategoryChips) {
                                item(key = "filter_all") {
                                    FilterChip(
                                        selected = effectiveFilter == 0,
                                        onClick = {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            categoryFilter = 0
                                        },
                                        label = { Text("All (${rawActiveList.size})") }
                                    )
                                }
                                item(key = "filter_people") {
                                    FilterChip(
                                        selected = effectiveFilter == 1,
                                        onClick = {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            categoryFilter = 1
                                        },
                                        leadingIcon = {
                                            Icon(
                                                imageVector = Icons.Rounded.Face,
                                                contentDescription = null,
                                                modifier = Modifier.size(16.dp)
                                            )
                                        },
                                        label = { Text("People ($humanCount)") }
                                    )
                                }
                                item(key = "filter_pets") {
                                    FilterChip(
                                        selected = effectiveFilter == 2,
                                        onClick = {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            categoryFilter = 2
                                        },
                                        leadingIcon = {
                                            Icon(
                                                imageVector = Icons.Rounded.Pets,
                                                contentDescription = null,
                                                modifier = Modifier.size(16.dp)
                                            )
                                        },
                                        label = { Text("Pets ($petCount)") }
                                    )
                                }
                            }
                        }
                    }
                }

                // Unified frozen-deck review card (or post-batch "X more suggestions ready" banner)
                val showReviewDeckSlot = !uiState.showHiddenSection &&
                    !uiState.showSinglePhotoSection &&
                    !uiState.isSelectionMode &&
                    peopleSearchQuery.isBlank() &&
                    (uiState.activeReviewDeck.isNotEmpty() ||
                        (uiState.reviewBatchCompleted && uiState.pendingReviewCount > 0))
                if (showReviewDeckSlot) {
                    item(key = "people_review_card", span = { GridItemSpan(maxLineSpan) }) {
                        Box(
                            modifier = Modifier.animateItem(
                                fadeInSpec = tween(200, easing = OneUiMotion.FluidEasing),
                                fadeOutSpec = tween(160),
                                placementSpec = OneUiMotion.smoothPlacementSpring()
                            )
                        ) {
                            val topDeckItem = uiState.activeReviewDeck.firstOrNull()
                            if (topDeckItem != null) {
                                PeopleReviewDeckCard(
                                    activeItem = topDeckItem,
                                    remainingCount = uiState.activeReviewDeck.size,
                                    isUnmeteredWifi = uiState.isUnmeteredWifi,
                                    onInspectMergePerson = { displayed, pickedIdx ->
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        fullPhotoPreview = PersonPhotoPreviewRequest(
                                            people = listOf(displayed.target, displayed.source),
                                            initialIndex = pickedIdx
                                        )
                                    },
                                    onCombineMerge = { displayed ->
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        viewModel.acceptMergeSuggestion(displayed)
                                    },
                                    onDismissMerge = { displayed ->
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        viewModel.dismissMergeSuggestion(displayed)
                                    },
                                    onInspectPossibleTarget = { displayed ->
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        fullPhotoPreview = PersonPhotoPreviewRequest(
                                            people = listOf(displayed.targetPerson),
                                            initialIndex = 0
                                        )
                                    },
                                    onInspectPossibleCandidate = { displayed ->
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        inspectedPossiblePrompt = displayed
                                    },
                                    onConfirmPossible = { displayed ->
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        viewModel.confirmPossibleFacePrompt(displayed)
                                    },
                                    onRejectPossible = { displayed ->
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        viewModel.rejectPossibleFacePrompt(displayed)
                                    }
                                )
                            } else {
                                ReviewPendingSuggestionsBanner(
                                    pendingCount = uiState.pendingReviewCount,
                                    onReviewPending = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        viewModel.loadPendingReviewBatch()
                                    }
                                )
                            }
                        }
                    }
                }

                if (activeList.isEmpty()) {
                    item(key = "people_empty_state", span = { GridItemSpan(maxLineSpan) }) {
                        PeopleEmptyState(
                            isHiddenView = uiState.showHiddenSection,
                            isSinglePhotoView = uiState.showSinglePhotoSection,
                            singlePhotoCount = uiState.singlePhotoPersons.size,
                            isScanning = prog.isIndexing || prog.isDownloadingModels,
                            isPaused = prog.isPausedByUser && !prog.isIndexing,
                            onScanNow = startBackgroundScan,
                            onViewSinglePhoto = viewModel::toggleShowSinglePhotoSection
                        )
                    }
                } else {
                    if (uiState.showSinglePhotoSection) {
                        item(key = "single_photo_header", span = { GridItemSpan(maxLineSpan) }) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "Single-photo faces & pets",
                                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                val unnamedSingleHumanIds = remember(activeList) {
                                    activeList.filter { !it.isPet && !it.isNamed && !it.isFavorite }.map { it.personId }
                                }
                                if (!uiState.isSelectionMode && unnamedSingleHumanIds.size >= 3) {
                                    Surface(
                                        shape = RoundedCornerShape(50),
                                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(50))
                                            .clickable { showHideSingleUnnamedDialog = unnamedSingleHumanIds }
                                    ) {
                                        Text(
                                            text = "Hide all (${unnamedSingleHumanIds.size})",
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                            color = MaterialTheme.colorScheme.primary,
                                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }

                    gridItemsIndexed(
                        items = activeList,
                        key = { _, person -> person.personId }
                    ) { index, person ->
                        val isSelected = person.personId in uiState.selectedPersonIds
                        val hasPendingReviews = !uiState.showHiddenSection &&
                            person.personId in uiState.personIdsWithPendingReviews
                        PersonGridCard(
                            person = person,
                            isSelected = isSelected,
                            hasPendingReviews = hasPendingReviews,
                            isBeingDragged = draggedPerson?.personId == person.personId,
                            isDropTarget = hoveredMergeTargetId == person.personId,
                            onClick = {
                                if (draggedPerson != null) return@PersonGridCard
                                if (uiState.isSelectionMode) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    viewModel.togglePersonSelected(person.personId)
                                } else {
                                    onOpenPerson(person.personId)
                                }
                            },
                            modifier = Modifier
                                .luminaStaggeredReveal(
                                    key = person.personId,
                                    index = index,
                                    state = peopleGridStagger,
                                    stepMs = 20L,
                                    maxSteps = 8,
                                    maxAnimatedIndex = 11,
                                    slideY = 12.dp,
                                    startScale = 0.95f,
                                    durationMs = 240
                                )
                                .animateItem(
                                    fadeInSpec = tween(180, easing = OneUiMotion.FluidEasing),
                                    fadeOutSpec = tween(140),
                                    placementSpec = OneUiMotion.smoothPlacementSpring()
                                )
                        )
                    }
                }
            }

            // Floating drag-to-combine status pill at top while dragging a person circle
            AnimatedVisibility(
                visible = draggedPerson != null,
                enter = slideInVertically { -it } + fadeIn(),
                exit = slideOutVertically { -it } + fadeOut(),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 10.dp, start = 20.dp, end = 20.dp)
            ) {
                val targetPerson = hoveredMergeTargetId?.let { activeById[it] }
                val isHoveringTarget = targetPerson != null
                Surface(
                    shape = RoundedCornerShape(50),
                    color = if (isHoveringTarget) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.94f)
                    },
                    shadowElevation = 8.dp,
                    modifier = Modifier.border(
                        width = if (isHoveringTarget) 1.2.dp else 0.7.dp,
                        color = if (isHoveringTarget) {
                            MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                        } else {
                            MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)
                        },
                        shape = RoundedCornerShape(50)
                    )
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Merge,
                            contentDescription = null,
                            tint = if (isHoveringTarget) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.primary
                            },
                            modifier = Modifier.size(16.dp)
                        )
                        val draggedIsPet = draggedPerson?.isPet == true
                        Text(
                            text = when {
                                targetPerson == null -> if (draggedIsPet) "Drag onto another pet to combine" else "Drag onto another person to combine"
                                targetPerson.isNamed -> "Release to combine with ${targetPerson.name}"
                                draggedIsPet -> "Release to combine into 1 pet"
                                else -> "Release to combine into 1 person"
                            },
                            fontSize = 12.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = if (isHoveringTarget) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            // Floating lifted circular person avatar following finger smoothly at 120Hz
            draggedPerson?.let { lifting ->
                val ghostScale by animateFloatAsState(
                    targetValue = if (hoveredMergeTargetId != null) 0.92f else 1.08f,
                    animationSpec = spring(dampingRatio = 0.68f, stiffness = 500f),
                    label = "dragPersonGhostScale"
                )
                Box(
                    modifier = Modifier
                        .offset {
                            IntOffset(
                                x = (dragPointerOffset.x - floatingAvatarHalfPx).roundToInt(),
                                y = (dragPointerOffset.y - floatingAvatarHalfPx - floatingLiftUpPx).roundToInt()
                            )
                        }
                        .graphicsLayer {
                            scaleX = ghostScale
                            scaleY = ghostScale
                            alpha = 0.95f
                        }
                        .shadow(16.dp, CircleShape)
                ) {
                    PersonAvatar(
                        cropPath = lifting.coverCropPath,
                        contentDescription = lifting.displayTitle,
                        size = floatingAvatarSizeDp,
                        borderColor = MaterialTheme.colorScheme.primary
                    )
                }
            }

            // Floating Combine / Manage bottom pill bar
            AnimatedVisibility(
                visible = uiState.isSelectionMode && uiState.selectedPersonIds.isNotEmpty(),
                enter = slideInVertically { it } + fadeIn(),
                exit = slideOutVertically { it } + fadeOut(),
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 14.dp)
            ) {
                val count = uiState.selectedPersonIds.size
                Surface(
                    shape = RoundedCornerShape(28.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerHighest,
                    shadowElevation = 10.dp,
                    modifier = Modifier
                        .fillMaxWidth()
                        .border(
                            0.8.dp,
                            MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f),
                            RoundedCornerShape(28.dp)
                        )
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        if (count >= 2) {
                            Button(
                                onClick = {
                                    val snapshot = activeList.filter { it.personId in uiState.selectedPersonIds }
                                    if (snapshot.size >= 2) {
                                        val allSameKind = snapshot.all { it.isPet } || snapshot.none { it.isPet }
                                        if (!allSameKind) {
                                            viewModel.showMessage("People and pets can't be combined together")
                                        } else {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            multiCombineSources = snapshot
                                        }
                                    } else if (snapshot.size == 1) {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        combineSingleSourcePerson = snapshot.first()
                                    }
                                },
                                shape = RoundedCornerShape(20.dp),
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                                modifier = Modifier.weight(1.3f)
                            ) {
                                Icon(Icons.Rounded.Merge, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Combine ($count)", fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                            }
                        } else if (count == 1) {
                            val single = activeList.firstOrNull { it.personId in uiState.selectedPersonIds }
                            val hasCombineTargets = remember(single, uiState.visiblePersons, uiState.singlePhotoPersons) {
                                single != null && (uiState.visiblePersons + uiState.singlePhotoPersons).any {
                                    it.personId != single.personId && it.isPet == single.isPet
                                }
                            }
                            FilledTonalButton(
                                onClick = { if (single != null) renameTargetPerson = single },
                                shape = RoundedCornerShape(20.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                                modifier = Modifier.weight(0.95f)
                            ) {
                                Icon(Icons.Rounded.Edit, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Name", fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                            }
                            if (hasCombineTargets && single != null) {
                                Button(
                                    onClick = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        combineSingleSourcePerson = single
                                    },
                                    shape = RoundedCornerShape(20.dp),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                                    modifier = Modifier.weight(1.15f)
                                ) {
                                    Icon(Icons.Rounded.Merge, contentDescription = null, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text("Combine", fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                                }
                            }
                        }

                        FilledTonalButton(
                            onClick = { viewModel.setSelectedHidden(!uiState.showHiddenSection) },
                            shape = RoundedCornerShape(20.dp),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                            modifier = Modifier.weight(0.95f)
                        ) {
                            Icon(
                                imageVector = if (uiState.showHiddenSection) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp)
                            )
                            Spacer(Modifier.width(4.dp))
                            Text(
                                text = if (uiState.showHiddenSection) "Unhide" else "Hide",
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }
                }
            }
        }
    }

    // Drag-to-Combine HyperOS spring modal (dropping one person/pet circle onto another)
    pendingDragCombinePair?.let { (dragged, target) ->
        val (primary, secondary) = remember(dragged.personId, target.personId) {
            PeopleViewModel.resolveCombineOrder(dragged = dragged, target = target)
        }
        val defaultName = remember(primary.personId, secondary.personId) {
            primary.name.ifBlank { secondary.name }
        }
        var combinedName by remember(primary.personId, secondary.personId) {
            mutableStateOf(defaultName)
        }

        val isPetPair = primary.isPet
        val pairKindWord = if (isPetPair) "pet" else "person"
        LuminaHyperModalDialog(onDismissRequest = { pendingDragCombinePair = null }) { dismissSmooth ->
            Column(
                verticalArrangement = Arrangement.spacedBy(14.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = if (defaultName.isNotBlank()) "Combine into $defaultName?" else "Combine into 1 $pairKindWord?",
                    style = MaterialTheme.typography.titleMedium.copy(
                        fontSize = 19.sp,
                        fontWeight = FontWeight.SemiBold
                    ),
                    color = MaterialTheme.colorScheme.onSurface,
                    textAlign = TextAlign.Center
                )
                Row(
                    horizontalArrangement = Arrangement.spacedBy(14.dp, Alignment.CenterHorizontally),
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(16.dp))
                            .oneUiClickable(pressedScale = 0.93f) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                fullPhotoPreview = PersonPhotoPreviewRequest(
                                    people = listOf(primary, secondary),
                                    initialIndex = 0
                                )
                            }
                            .padding(horizontal = 6.dp, vertical = 4.dp)
                    ) {
                        PersonAvatar(
                            cropPath = primary.coverCropPath,
                            contentDescription = primary.displayTitle,
                            size = 66.dp,
                            isPet = primary.isPet,
                            borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                        )
                        Spacer(Modifier.height(5.dp))
                        Text(
                            text = primary.displayTitle,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "${primary.photoCount} items",
                            fontSize = 10.5.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    Box(
                        modifier = Modifier
                            .size(34.dp)
                            .clip(CircleShape)
                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Merge,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(18.dp)
                        )
                    }

                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(16.dp))
                            .oneUiClickable(pressedScale = 0.93f) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                fullPhotoPreview = PersonPhotoPreviewRequest(
                                    people = listOf(primary, secondary),
                                    initialIndex = 1
                                )
                            }
                            .padding(horizontal = 6.dp, vertical = 4.dp)
                    ) {
                        PersonAvatar(
                            cropPath = secondary.coverCropPath,
                            contentDescription = secondary.displayTitle,
                            size = 66.dp,
                            isPet = secondary.isPet,
                            borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                        )
                        Spacer(Modifier.height(5.dp))
                        Text(
                            text = secondary.displayTitle,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "${secondary.photoCount} items",
                            fontSize = 10.5.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
                Text(
                    text = "Tap either circle to inspect full photos · All items merge into one $pairKindWord.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                OutlinedTextField(
                    value = combinedName,
                    onValueChange = { combinedName = it },
                    label = { Text(if (isPetPair) "Pet's name (optional)" else "Person's name (optional)") },
                    placeholder = { Text(if (isPetPair) "e.g. Bella, Milo…" else "e.g. Alex, Mom…") },
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            }
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Combine",
                primaryIcon = Icons.Rounded.Merge,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    dismissSmooth()
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    viewModel.combineTwoPersons(
                        draggedPersonId = dragged.personId,
                        targetPersonId = target.personId,
                        combinedName = combinedName
                    )
                }
            )
        }
    }

    showHideSingleUnnamedDialog?.let { targetIds ->
        LuminaHyperModalDialog(onDismissRequest = { showHideSingleUnnamedDialog = null }) { dismissSmooth ->
            Text(
                text = "Hide ${targetIds.size} unnamed faces?",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = "Moves these one-photo unnamed faces out of your People tab so it stays focused on friends, family, and pets. Named people, favorites, and pets are never touched, and you can restore them anytime.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Hide all",
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    dismissSmooth()
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    viewModel.hideSinglePhotoUnnamedFaces(targetIds)
                }
            )
        }
    }

    // Combine Multiple Selected People/Pets HyperOS Spring Modal
    // Supports BOTH merging the selected groups together OR combining all of them directly into
    // 1 already-existing person/pet ranked from highest to lowest visual AI match!
    multiCombineSources?.let { selectedPeople ->
        val modalKey = remember(selectedPeople) {
            selectedPeople.map { it.personId }.sorted().joinToString(",")
        }
        val sourceIds = remember(modalKey) { selectedPeople.map { it.personId } }
        val defaultName = remember(modalKey) {
            selectedPeople.firstOrNull { it.isNamed }?.name.orEmpty()
        }
        val allPets = remember(modalKey) { selectedPeople.isNotEmpty() && selectedPeople.all { it.isPet } }
        val allHumans = remember(modalKey) { selectedPeople.isNotEmpty() && selectedPeople.none { it.isPet } }
        val sameKind = allPets || allHumans
        val kindPlural = if (allPets) "pets" else "people"
        val kindSingular = if (allPets) "pet" else "person"

        val existingCandidates by produceState<List<CombineCandidateUi>>(
            initialValue = emptyList(),
            key1 = modalKey,
            key2 = sameKind,
            key3 = uiState.visiblePersons.size + uiState.singlePhotoPersons.size
        ) {
            value = if (sameKind) {
                withContext(Dispatchers.Default) {
                    viewModel.rankCombineCandidatesForPersons(sourceIds)
                }
            } else {
                emptyList()
            }
        }
        val hasStrongExisting = remember(existingCandidates) {
            existingCandidates.firstOrNull()?.tier == FaceClusteringEngine.CombineMatchTier.STRONG
        }

        var intoExistingMode by remember(modalKey) { mutableStateOf(false) }
        var selectedTarget by remember(modalKey) { mutableStateOf<CombineCandidateUi?>(null) }
        var dropdownExpanded by remember(modalKey) { mutableStateOf(true) }
        var searchQuery by remember(modalKey) { mutableStateOf("") }
        var combinedName by remember(modalKey) { mutableStateOf(defaultName) }

        val filteredCandidates = remember(existingCandidates, searchQuery) {
            val q = searchQuery.trim()
            if (q.isEmpty()) existingCandidates
            else existingCandidates.filter {
                it.person.displayTitle.contains(q, ignoreCase = true) ||
                    it.subtitleHint.contains(q, ignoreCase = true)
            }
        }

        LuminaHyperModalDialog(
            onDismissRequest = { multiCombineSources = null },
            maxWidth = 420.dp
        ) { dismissSmooth ->
            Column(
                verticalArrangement = Arrangement.spacedBy(12.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = if (intoExistingMode) {
                        "Combine ${selectedPeople.size} $kindPlural into…"
                    } else {
                        "Combine ${selectedPeople.size} $kindPlural?"
                    },
                    style = MaterialTheme.typography.titleMedium.copy(
                        fontSize = 19.sp,
                        fontWeight = FontWeight.SemiBold
                    ),
                    color = MaterialTheme.colorScheme.onSurface,
                    textAlign = TextAlign.Center
                )

                // Segmented mode toggle: Merge together vs. Into existing (highest-to-lowest match!)
                if (existingCandidates.isNotEmpty()) {
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.surfaceContainer,
                        border = BorderStroke(0.7.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f)),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(4.dp),
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Surface(
                                shape = RoundedCornerShape(12.dp),
                                color = if (!intoExistingMode) MaterialTheme.colorScheme.primary else Color.Transparent,
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(12.dp))
                                    .clickable {
                                        if (intoExistingMode) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            intoExistingMode = false
                                            combinedName = defaultName
                                        }
                                    }
                            ) {
                                Text(
                                    text = "Merge together",
                                    fontSize = 12.5.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = if (!intoExistingMode) MaterialTheme.colorScheme.onPrimary
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                    textAlign = TextAlign.Center,
                                    maxLines = 1,
                                    softWrap = false,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp)
                                )
                            }
                            Surface(
                                shape = RoundedCornerShape(12.dp),
                                color = if (intoExistingMode) MaterialTheme.colorScheme.primary else Color.Transparent,
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(12.dp))
                                    .clickable {
                                        if (!intoExistingMode) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            intoExistingMode = true
                                            dropdownExpanded = selectedTarget == null
                                            selectedTarget?.let { t ->
                                                combinedName = t.person.name.ifBlank { defaultName }
                                            }
                                        }
                                    }
                            ) {
                                Row(
                                    horizontalArrangement = Arrangement.spacedBy(5.dp, Alignment.CenterHorizontally),
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp)
                                ) {
                                    Text(
                                        text = "Into existing",
                                        fontSize = 12.5.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        color = if (intoExistingMode) MaterialTheme.colorScheme.onPrimary
                                        else MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 1,
                                        softWrap = false
                                    )
                                    if (!intoExistingMode && hasStrongExisting) {
                                        Box(
                                            modifier = Modifier
                                                .size(6.dp)
                                                .clip(CircleShape)
                                                .background(MaterialTheme.colorScheme.primary)
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                // Selected group avatars (tappable for full-photo preview)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterHorizontally),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                        modifier = Modifier.weight(1f)
                    ) {
                        itemsIndexed(selectedPeople, key = { _, p -> "comb_${p.personId}" }) { idx, p ->
                            PersonAvatar(
                                cropPath = p.coverCropPath,
                                contentDescription = p.displayTitle,
                                size = if (intoExistingMode) 48.dp else 56.dp,
                                isPet = p.isPet,
                                borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.45f),
                                modifier = Modifier
                                    .clip(CircleShape)
                                    .oneUiClickable(pressedScale = 0.90f) {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        val targetSnapshot = selectedTarget
                                        val previewList = if (intoExistingMode && targetSnapshot != null) {
                                            selectedPeople + targetSnapshot.person
                                        } else selectedPeople
                                        fullPhotoPreview = PersonPhotoPreviewRequest(
                                            people = previewList,
                                            initialIndex = idx
                                        )
                                    }
                            )
                        }
                    }
                    if (intoExistingMode) {
                        Box(
                            modifier = Modifier
                                .size(30.dp)
                                .clip(CircleShape)
                                .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Merge,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                        val chosen = selectedTarget?.person
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier
                                .clip(RoundedCornerShape(14.dp))
                                .oneUiClickable(enabled = chosen != null, pressedScale = 0.92f) {
                                    if (chosen != null) {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        fullPhotoPreview = PersonPhotoPreviewRequest(
                                            people = selectedPeople + chosen,
                                            initialIndex = selectedPeople.size
                                        )
                                    }
                                }
                                .padding(horizontal = 4.dp, vertical = 2.dp)
                        ) {
                            if (chosen != null) {
                                PersonAvatar(
                                    cropPath = chosen.coverCropPath,
                                    contentDescription = chosen.displayTitle,
                                    size = 50.dp,
                                    isPet = chosen.isPet,
                                    borderColor = MaterialTheme.colorScheme.primary
                                )
                            } else {
                                Box(
                                    modifier = Modifier
                                        .size(50.dp)
                                        .clip(CircleShape)
                                        .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                                        .border(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f), CircleShape),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Icon(
                                        imageVector = if (allPets) Icons.Rounded.Pets else Icons.Rounded.Face,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                        modifier = Modifier.size(21.dp)
                                    )
                                }
                            }
                            Spacer(Modifier.height(3.dp))
                            Text(
                                text = chosen?.displayTitle ?: "Pick match",
                                fontSize = 10.5.sp,
                                fontWeight = if (chosen != null) FontWeight.SemiBold else FontWeight.Normal,
                                color = if (chosen != null) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.width(68.dp),
                                textAlign = TextAlign.Center
                            )
                        }
                    }
                }

                if (!intoExistingMode) {
                    Text(
                        text = "Tap any circle to inspect full photos · All groups merge into one $kindSingular.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        textAlign = TextAlign.Center
                    )
                    OutlinedTextField(
                        value = combinedName,
                        onValueChange = { combinedName = it },
                        label = { Text(if (allPets) "Pet's name (optional)" else "Person's name (optional)") },
                        placeholder = { Text(if (allPets) "e.g. Bella, Milo…" else "e.g. Alex, Mom…") },
                        singleLine = true,
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                } else {
                    CombineTargetPickerPanel(
                        candidates = existingCandidates,
                        filteredCandidates = filteredCandidates,
                        selectedTarget = selectedTarget,
                        dropdownExpanded = dropdownExpanded,
                        searchQuery = searchQuery,
                        isPet = allPets,
                        onToggleExpanded = { dropdownExpanded = !dropdownExpanded },
                        onSearchQueryChange = { searchQuery = it },
                        onSelectCandidate = { cand ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            selectedTarget = cand
                            combinedName = cand.person.name.ifBlank { defaultName }
                            dropdownExpanded = false
                        },
                        onInspectCandidate = { cand ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            fullPhotoPreview = PersonPhotoPreviewRequest(
                                people = selectedPeople + cand.person,
                                initialIndex = selectedPeople.size
                            )
                        }
                    )
                    if (selectedTarget != null) {
                        OutlinedTextField(
                            value = combinedName,
                            onValueChange = { combinedName = it },
                            label = { Text("Combined name (optional)") },
                            placeholder = { Text(if (allPets) "e.g. Bella, Milo…" else "e.g. Alex, Mom…") },
                            singleLine = true,
                            shape = RoundedCornerShape(16.dp),
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                }
            }
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = if (intoExistingMode && selectedTarget != null) "Combine (${selectedPeople.size})" else "Combine",
                primaryIcon = Icons.Rounded.Merge,
                primaryEnabled = !intoExistingMode || selectedTarget != null,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    if (intoExistingMode) {
                        val target = selectedTarget?.person ?: return@LuminaDialogActionRow
                        dismissSmooth()
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        viewModel.combineSelectedIntoExisting(
                            sourcePersonIds = sourceIds,
                            targetPersonId = target.personId,
                            combinedName = combinedName
                        )
                    } else {
                        dismissSmooth()
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        viewModel.combineSelectedPersons(
                            combinedName = combinedName,
                            explicitSourcePersonIds = sourceIds
                        )
                    }
                }
            )
        }
    }

    // Combine Single Selected Person via AI-ranked high-to-low avatar picker (HyperOS Spring Modal)
    combineSingleSourcePerson?.let { source ->
        val candidates by produceState<List<CombineCandidateUi>>(
            initialValue = emptyList(),
            key1 = source.personId,
            key2 = source.entityKind,
            key3 = uiState.visiblePersons.size + uiState.singlePhotoPersons.size
        ) {
            value = withContext(Dispatchers.Default) {
                viewModel.rankCombineCandidatesForPerson(source.personId)
            }
        }
        var selectedTarget by remember(source.personId) { mutableStateOf<CombineCandidateUi?>(null) }
        var dropdownExpanded by remember(source.personId) { mutableStateOf(true) }
        var searchQuery by remember(source.personId) { mutableStateOf("") }
        var combinedName by remember(source.personId) { mutableStateOf(source.name) }

        val filteredCandidates = remember(candidates, searchQuery) {
            val q = searchQuery.trim()
            if (q.isEmpty()) candidates
            else candidates.filter {
                it.person.displayTitle.contains(q, ignoreCase = true) ||
                    it.subtitleHint.contains(q, ignoreCase = true)
            }
        }
        val kindWord = if (source.isPet) "pet" else "person"

        LuminaHyperModalDialog(
            onDismissRequest = { combineSingleSourcePerson = null },
            maxWidth = 420.dp
        ) { dismissSmooth ->
            Text(
                text = if (source.isNamed) "Combine ${source.name} with…" else "Combine $kindWord with…",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )

            // Tappable side-by-side avatar preview
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(14.dp, Alignment.CenterHorizontally),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(16.dp))
                        .oneUiClickable(pressedScale = 0.93f) {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            val peopleForPreview = listOfNotNull(source, selectedTarget?.person)
                            fullPhotoPreview = PersonPhotoPreviewRequest(
                                people = peopleForPreview,
                                initialIndex = 0
                            )
                        }
                        .padding(horizontal = 6.dp, vertical = 4.dp)
                ) {
                    PersonAvatar(
                        cropPath = source.coverCropPath,
                        contentDescription = source.displayTitle,
                        size = 56.dp,
                        isPet = source.isPet,
                        borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.5f)
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = source.displayTitle,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                Box(
                    modifier = Modifier
                        .size(32.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Merge,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(17.dp)
                    )
                }

                val chosen = selectedTarget?.person
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(16.dp))
                        .oneUiClickable(enabled = chosen != null, pressedScale = 0.93f) {
                            if (chosen != null) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                fullPhotoPreview = PersonPhotoPreviewRequest(
                                    people = listOf(source, chosen),
                                    initialIndex = 1
                                )
                            }
                        }
                        .padding(horizontal = 6.dp, vertical = 4.dp)
                ) {
                    if (chosen != null) {
                        PersonAvatar(
                            cropPath = chosen.coverCropPath,
                            contentDescription = chosen.displayTitle,
                            size = 56.dp,
                            isPet = chosen.isPet,
                            borderColor = MaterialTheme.colorScheme.primary
                        )
                    } else {
                        Box(
                            modifier = Modifier
                                .size(56.dp)
                                .clip(CircleShape)
                                .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                                .border(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f), CircleShape),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = if (source.isPet) Icons.Rounded.Pets else Icons.Rounded.Face,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(23.dp)
                            )
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = chosen?.displayTitle ?: "Pick match",
                        fontSize = 11.5.sp,
                        fontWeight = if (chosen != null) FontWeight.SemiBold else FontWeight.Normal,
                        color = if (chosen != null) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            CombineTargetPickerPanel(
                candidates = candidates,
                filteredCandidates = filteredCandidates,
                selectedTarget = selectedTarget,
                dropdownExpanded = dropdownExpanded,
                searchQuery = searchQuery,
                isPet = source.isPet,
                onToggleExpanded = { dropdownExpanded = !dropdownExpanded },
                onSearchQueryChange = { searchQuery = it },
                onSelectCandidate = { cand ->
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    selectedTarget = cand
                    combinedName = cand.person.name.ifBlank { source.name }
                    dropdownExpanded = false
                },
                onInspectCandidate = { cand ->
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    fullPhotoPreview = PersonPhotoPreviewRequest(
                        people = listOf(source, cand.person),
                        initialIndex = 1
                    )
                }
            )

            if (selectedTarget != null) {
                OutlinedTextField(
                    value = combinedName,
                    onValueChange = { combinedName = it },
                    label = { Text("Combined name (optional)") },
                    placeholder = { Text(if (source.isPet) "e.g. Bella, Milo…" else "e.g. Alex, Mom…") },
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            }

            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Combine",
                primaryIcon = Icons.Rounded.Merge,
                primaryEnabled = selectedTarget != null,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    val target = selectedTarget?.person ?: return@LuminaDialogActionRow
                    dismissSmooth()
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    viewModel.combineTwoPersons(
                        draggedPersonId = source.personId,
                        targetPersonId = target.personId,
                        combinedName = combinedName
                    )
                }
            )
        }
    }

    // Rename single selected person/pet HyperOS spring modal (with automatic duplicate-name merge check)
    renameTargetPerson?.let { person ->
        var draft by remember(person.personId) { mutableStateOf(person.name) }
        var duplicatePromptName by remember(person.personId) { mutableStateOf<String?>(null) }
        val kindWord = if (person.isPet) "pet" else "person"

        LuminaHyperModalDialog(onDismissRequest = { renameTargetPerson = null }) { dismissSmooth ->
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                PersonAvatar(
                    cropPath = person.coverCropPath,
                    contentDescription = person.displayTitle,
                    size = 44.dp,
                    isPet = person.isPet
                )
                Text(
                    text = if (person.isNamed) "Rename $kindWord" else "Name this $kindWord",
                    style = MaterialTheme.typography.titleMedium.copy(
                        fontSize = 19.sp,
                        fontWeight = FontWeight.SemiBold
                    ),
                    color = MaterialTheme.colorScheme.onSurface
                )
            }
            OutlinedTextField(
                value = draft,
                onValueChange = {
                    draft = it
                    duplicatePromptName = null
                },
                label = { Text("Name") },
                placeholder = { Text(if (person.isPet) "e.g. Bella, Milo…" else "Enter name…") },
                singleLine = true,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.fillMaxWidth()
            )
            if (duplicatePromptName != null) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = MaterialTheme.colorScheme.primary.copy(alpha = 0.12f),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = "\"$duplicatePromptName\" already exists — tap Combine to merge both into one $kindWord.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp)
                    )
                }
            }
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = if (duplicatePromptName != null) "Combine" else "Save",
                primaryIcon = if (duplicatePromptName != null) Icons.Rounded.Merge else null,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    if (duplicatePromptName != null) {
                        dismissSmooth()
                        viewModel.renamePerson(person.personId, draft, mergeIfDuplicate = true)
                    } else {
                        scope.launch {
                            val dup = viewModel.findDuplicateNameTarget(draft, person.personId)
                            if (dup != null) {
                                duplicatePromptName = dup
                            } else {
                                dismissSmooth()
                                viewModel.renamePerson(person.personId, draft, mergeIfDuplicate = false)
                            }
                        }
                    }
                }
            )
        }
    }

    if (showRebuildConfirmDialog) {
        var alsoResetGoogleMemory by remember { mutableStateOf(false) }
        LuminaHyperModalDialog(onDismissRequest = { showRebuildConfirmDialog = false }) { dismissSmooth ->
            Text(
                text = if (alsoResetGoogleMemory) "Reset People & Google Memory?" else "Rebuild People & Objects?",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 19.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = if (alsoResetGoogleMemory) {
                    "Starts 100% fresh: wipes all saved names, combined groups, anchors, and clears saved People & Pets memory from your Google account backup. Your photos, albums, favorites, and settings stay untouched."
                } else {
                    "This re-analyzes your local & Google Drive photos and videos cleanly on-device while automatically keeping your saved names and pinned people (locked folders are always skipped)."
                },
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = if (alsoResetGoogleMemory) {
                    MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.45f)
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.65f)
                },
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
                    viewModel.rebuildAllSmartIndex(clearSavedPeopleMemory = alsoResetGoogleMemory)
                }
            )
        }
    }

    // Back-to-back "Review all" unified sheet across every person with pending merges, possible matches, or audits
    if (showLibraryReviewSheet) {
        TeachAiReviewSheet(
            items = uiState.activeLibraryReviewSession,
            isCheckingFollowUp = uiState.isCheckingLibraryFollowUp,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            onInspectMergePerson = { suggestion, pickedIdx ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                fullPhotoPreview = PersonPhotoPreviewRequest(
                    people = listOf(suggestion.target, suggestion.source),
                    initialIndex = pickedIdx
                )
            },
            onPositive = { item ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.handleLibraryReviewPositive(item)
            },
            onNegative = { item ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.handleLibraryReviewNegative(item)
            },
            onDismiss = {
                showLibraryReviewSheet = false
                viewModel.closeLibraryReviewSession()
            }
        )
    }

    // Full-screen photo preview overlay on top of "Same person?" / Combine popups:
    // Pressing Back or tapping the back arrow returns right back to the popup with both people!
    fullPhotoPreview?.let { request ->
        PersonFullPhotoPreviewDialog(
            people = request.people,
            initialPersonIndex = request.initialIndex,
            getPhotosForPerson = viewModel::getPhotosForPerson,
            onDismiss = { fullPhotoPreview = null }
        )
    }

    inspectedPossiblePrompt?.let { prompt ->
        val matchPercent = (prompt.similarity.coerceIn(0f, 1f) * 100f).toInt()
        ReviewFaceZoomInspectorDialog(
            item = prompt.item,
            targetFaceId = prompt.faceId,
            title = "Is this ${prompt.targetPerson.displayTitle}?",
            subtitle = "$matchPercent% match",
            targetLabel = if (prompt.targetPerson.isPet) "This pet" else "This face",
            bboxLeft = prompt.bboxLeft,
            bboxTop = prompt.bboxTop,
            bboxRight = prompt.bboxRight,
            bboxBottom = prompt.bboxBottom,
            cropPath = prompt.cropPath,
            isPet = prompt.targetPerson.isPet,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            accentColor = Color(0xFF3B8BFF),
            negativeLabel = "Not ${prompt.targetPerson.displayTitle}",
            positiveLabel = "Yes, add",
            onNegative = {
                inspectedPossiblePrompt = null
                viewModel.rejectPossibleFacePrompt(prompt)
            },
            onPositive = {
                inspectedPossiblePrompt = null
                viewModel.confirmPossibleFacePrompt(prompt)
            },
            onDismiss = { inspectedPossiblePrompt = null }
        )
    }
}

private data class PersonPhotoPreviewRequest(
    val people: List<PersonSummary>,
    val initialIndex: Int
)

@Composable
private fun PersonGridCard(
    person: PersonSummary,
    isSelected: Boolean,
    hasPendingReviews: Boolean,
    isBeingDragged: Boolean,
    isDropTarget: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val originTracker = LocalAlbumTransitionOrigin.current
    val navScopeId = LocalNavScopeId.current
    val screenCoordsHolder = LocalScreenRootCoords.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val hostView = LocalView.current
    val boundsKey = "person_${person.personId}"
    val boundsToken = remember(boundsKey, navScopeId) { originTracker.allocateBoundsToken() }
    val avatarCoordsRef = remember { arrayOf<LayoutCoordinates?>(null) }
    val avatarBoundsRef = remember { arrayOf<androidx.compose.ui.geometry.Rect?>(null) }

    DisposableEffect(boundsKey, navScopeId, boundsToken) {
        onDispose {
            if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                originTracker.clearBounds(boundsKey, navScopeId, boundsToken)
            }
        }
    }

    val coverMorphInfo = remember(person.coverCropPath, person.isPet) {
        AlbumCoverMorphInfo.Person(
            cropPath = person.coverCropPath,
            isPet = person.isPet
        )
    }
    SideEffect { originTracker.recordAlbumCover(boundsKey, coverMorphInfo) }

    val interactionSource = remember { MutableInteractionSource() }
    val isPressed by interactionSource.collectIsPressedAsState()
    val cardScale by animateFloatAsState(
        targetValue = when {
            isDropTarget -> 1.11f
            isBeingDragged -> 0.90f
            isPressed -> 0.93f
            else -> 1f
        },
        animationSpec = spring(dampingRatio = 0.68f, stiffness = 500f),
        label = "personCardScale"
    )
    val cardAlpha by animateFloatAsState(
        targetValue = if (isBeingDragged) 0.24f else 1f,
        animationSpec = spring(stiffness = 500f),
        label = "personCardAlpha"
    )

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = modifier
            .fillMaxWidth()
            .graphicsLayer {
                scaleX = cardScale
                scaleY = cardScale
                alpha = cardAlpha
            }
            .clip(RoundedCornerShape(20.dp))
            .background(
                if (isDropTarget) MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.34f)
                else MaterialTheme.colorScheme.background.copy(alpha = 0f)
            )
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                onClick = {
                    val liveRect = avatarCoordsRef[0]?.let { computeSettledScreenBounds(it, screenCoordsHolder) }
                        ?: avatarBoundsRef[0]
                    liveRect?.let { rect ->
                        originTracker.recordBounds(
                            key = boundsKey,
                            boundsInRoot = rect,
                            rootWidth = hostView.width.toFloat(),
                            rootHeight = hostView.height.toFloat(),
                            markAsLast = true,
                            scopeId = navScopeId,
                            token = boundsToken
                        )
                    }
                    originTracker.recordAlbumCover(boundsKey, coverMorphInfo)
                    onClick()
                }
            )
            .padding(vertical = 6.dp, horizontal = 4.dp)
    ) {
        Box(
            modifier = Modifier
                .onGloballyPositioned { coords ->
                    avatarCoordsRef[0] = coords
                    val rect = computeSettledScreenBounds(coords, screenCoordsHolder) ?: return@onGloballyPositioned
                    avatarBoundsRef[0] = rect
                    originTracker.recordBounds(
                        key = boundsKey,
                        boundsInRoot = rect,
                        rootWidth = hostView.width.toFloat(),
                        rootHeight = hostView.height.toFloat(),
                        markAsLast = false,
                        scopeId = navScopeId,
                        token = boundsToken
                    )
                }
                .graphicsLayer {
                    alpha = if (originTracker.isSourceHidden(navScopeId, boundsKey)) 0f else 1f
                }
        ) {
            PersonAvatar(
                cropPath = person.coverCropPath,
                contentDescription = person.displayTitle,
                size = 90.dp,
                isSelected = isSelected,
                isFavorite = person.isFavorite,
                isPet = person.isPet,
                hasNotificationDot = hasPendingReviews,
                borderColor = if (isDropTarget) MaterialTheme.colorScheme.primary else null
            )
        }
        Spacer(Modifier.height(8.dp))
        Text(
            text = when {
                isDropTarget -> "Drop to combine"
                person.isNamed -> person.name
                person.isPet -> person.petSpeciesLabel ?: "Pet"
                else -> "Add name"
            },
            fontSize = 13.5.sp,
            fontWeight = if (person.isNamed || isDropTarget) FontWeight.SemiBold else FontWeight.Medium,
            color = when {
                isDropTarget -> MaterialTheme.colorScheme.primary
                person.isNamed -> MaterialTheme.colorScheme.onSurface
                else -> MaterialTheme.colorScheme.primary
            },
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center
        )
        val countLabel = if (person.photoCount == 1) "1 photo" else "${person.photoCount} photos"
        val metaLine = if (person.isPet && person.isNamed && person.petSpeciesLabel != null) {
            "${person.petSpeciesLabel} · ${person.photoCount}"
        } else {
            countLabel
        }
        Text(
            text = metaLine,
            fontSize = 11.5.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

internal const val REVIEW_CARD_TAP_GUARD_MS = 480L

@Composable
private fun ReviewPendingSuggestionsBanner(
    pendingCount: Int,
    onReviewPending: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .fillMaxWidth()
            .border(
                0.8.dp,
                MaterialTheme.colorScheme.primary.copy(alpha = 0.24f),
                RoundedCornerShape(18.dp)
            )
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Icon(
                imageVector = Icons.Rounded.AutoAwesome,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(18.dp)
            )
            Text(
                text = if (pendingCount == 1) {
                    "1 more suggestion ready"
                } else {
                    "$pendingCount more suggestions ready"
                },
                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                color = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.weight(1f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            FilledTonalButton(
                onClick = onReviewPending,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
            ) {
                Text("Review", fontWeight = FontWeight.SemiBold)
            }
        }
    }
}

@Composable
private fun ReviewRemainingCountBadge(remainingCount: Int) {
    if (remainingCount < 1) return
    AnimatedContent(
        targetState = remainingCount,
        transitionSpec = {
            (fadeIn(tween(180)) + slideInVertically(tween(200)) { it / 2 }) togetherWith
                (fadeOut(tween(140)) + slideOutVertically(tween(160)) { -it / 2 })
        },
        label = "ReviewRemainingCount"
    ) { count ->
        Text(
            text = "$count left",
            style = MaterialTheme.typography.labelSmall.copy(fontFeatureSettings = "tnum"),
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

@Composable
private fun PeopleReviewDeckCard(
    activeItem: PeopleReviewDeckItem,
    remainingCount: Int,
    isUnmeteredWifi: Boolean,
    onInspectMergePerson: (suggestion: PersonMergeSuggestionUi, index: Int) -> Unit,
    onCombineMerge: (suggestion: PersonMergeSuggestionUi) -> Unit,
    onDismissMerge: (suggestion: PersonMergeSuggestionUi) -> Unit,
    onInspectPossibleTarget: (TeachAiReviewItemUi.PossibleMatch) -> Unit,
    onInspectPossibleCandidate: (TeachAiReviewItemUi.PossibleMatch) -> Unit,
    onConfirmPossible: (TeachAiReviewItemUi.PossibleMatch) -> Unit,
    onRejectPossible: (TeachAiReviewItemUi.PossibleMatch) -> Unit
) {
    // Persist exit direction & first-card identity OUTSIDE AnimatedContent so switching between
    // Merge and PossibleMatch cards animates in place without resetting the tap guard to 0ms.
    var lastExitDirection by remember { mutableStateOf(-1) }
    val initialCardKeyHolder = remember { arrayOfNulls<String>(1) }

    Surface(
        shape = RoundedCornerShape(22.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .fillMaxWidth()
            .border(
                0.8.dp,
                MaterialTheme.colorScheme.primary.copy(alpha = 0.28f),
                RoundedCornerShape(22.dp)
            )
    ) {
        AnimatedContent(
            targetState = activeItem,
            contentKey = { it.deckKey },
            transitionSpec = {
                val exitDir = lastExitDirection
                val enter = fadeIn(
                    animationSpec = tween(durationMillis = 240, delayMillis = 40, easing = FastOutSlowInEasing)
                ) + slideInHorizontally(
                    animationSpec = tween(durationMillis = 280, easing = FastOutSlowInEasing)
                ) { fullWidth -> (fullWidth * 0.18f).toInt() } + scaleIn(
                    initialScale = 0.96f,
                    animationSpec = tween(durationMillis = 260, easing = FastOutSlowInEasing)
                )
                val exit = fadeOut(
                    animationSpec = tween(durationMillis = 190, easing = FastOutSlowInEasing)
                ) + slideOutHorizontally(
                    animationSpec = tween(durationMillis = 220, easing = FastOutSlowInEasing)
                ) { fullWidth ->
                    if (exitDir >= 0) (fullWidth * 0.22f).toInt() else -(fullWidth * 0.22f).toInt()
                } + scaleOut(
                    targetScale = if (exitDir >= 0) 0.94f else 0.97f,
                    animationSpec = tween(durationMillis = 210, easing = FastOutSlowInEasing)
                )
                (enter togetherWith exit).using(SizeTransform(clip = false))
            },
            label = "PeopleReviewDeckCardTransition"
        ) { displayed ->
            val cardKey = displayed.deckKey
            val isInitialCard = remember(cardKey) {
                if (initialCardKeyHolder[0] == null) {
                    initialCardKeyHolder[0] = cardKey
                    true
                } else {
                    initialCardKeyHolder[0] == cardKey
                }
            }
            val shownAtUptimeMs = remember(cardKey) {
                if (isInitialCard) 0L else android.os.SystemClock.uptimeMillis()
            }
            var isTapReady by remember(cardKey) { mutableStateOf(isInitialCard) }
            LaunchedEffect(cardKey) {
                if (!isInitialCard) {
                    kotlinx.coroutines.delay(REVIEW_CARD_TAP_GUARD_MS)
                    isTapReady = true
                }
            }
            val actionRowAlpha by animateFloatAsState(
                targetValue = if (isTapReady) 1f else 0.58f,
                animationSpec = tween(durationMillis = 160),
                label = "PeopleReviewActionSettleAlpha"
            )
            var tappedKey by remember(cardKey) { mutableStateOf<String?>(null) }
            LaunchedEffect(tappedKey) {
                if (tappedKey != null) {
                    kotlinx.coroutines.delay(900L)
                    tappedKey = null
                }
            }
            fun guardTap(direction: Int, action: () -> Unit) {
                if (tappedKey == cardKey) return
                if (shownAtUptimeMs > 0L && android.os.SystemClock.uptimeMillis() - shownAtUptimeMs < REVIEW_CARD_TAP_GUARD_MS) return
                tappedKey = cardKey
                lastExitDirection = direction
                action()
            }

            when (displayed) {
                is PeopleReviewDeckItem.Merge -> MergeSuggestionCardBody(
                    displayed = displayed.suggestion,
                    remainingCount = remainingCount,
                    actionRowAlpha = actionRowAlpha,
                    onInspectPerson = onInspectMergePerson,
                    onCombine = { guardTap(+1) { onCombineMerge(displayed.suggestion) } },
                    onDismiss = { guardTap(-1) { onDismissMerge(displayed.suggestion) } }
                )
                is PeopleReviewDeckItem.PossibleMatch -> PossibleFacePromptCardBody(
                    displayed = displayed.prompt,
                    remainingCount = remainingCount,
                    isUnmeteredWifi = isUnmeteredWifi,
                    actionRowAlpha = actionRowAlpha,
                    onInspectTarget = onInspectPossibleTarget,
                    onInspectCandidate = onInspectPossibleCandidate,
                    onConfirm = { guardTap(+1) { onConfirmPossible(displayed.prompt) } },
                    onReject = { guardTap(-1) { onRejectPossible(displayed.prompt) } }
                )
            }
        }
    }
}

@Composable
internal fun MergeSuggestionCard(
    suggestion: PersonMergeSuggestionUi,
    totalCount: Int,
    onInspectPerson: (suggestion: PersonMergeSuggestionUi, index: Int) -> Unit,
    onCombine: (suggestion: PersonMergeSuggestionUi) -> Unit,
    onDismiss: (suggestion: PersonMergeSuggestionUi) -> Unit
) {
    // Track last action direction so "Combine" and "Not the same" each have a crisp, intuitive exit:
    //  +1 = Combine (glides right with subtle merge scale), -1 = Not the same (dismisses left)
    var lastExitDirection by remember { mutableStateOf(-1) }
    val firstSeenPairKeyHolder = remember { arrayOfNulls<String>(1) }

    Surface(
        shape = RoundedCornerShape(22.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .fillMaxWidth()
            .border(
                0.8.dp,
                MaterialTheme.colorScheme.primary.copy(alpha = 0.28f),
                RoundedCornerShape(22.dp)
            )
    ) {
        AnimatedContent(
            targetState = suggestion,
            contentKey = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) },
            transitionSpec = {
                val exitDir = lastExitDirection
                val enter = fadeIn(
                    animationSpec = tween(durationMillis = 240, delayMillis = 40, easing = FastOutSlowInEasing)
                ) + slideInHorizontally(
                    animationSpec = tween(durationMillis = 280, easing = FastOutSlowInEasing)
                ) { fullWidth -> (fullWidth * 0.18f).toInt() } + scaleIn(
                    initialScale = 0.96f,
                    animationSpec = tween(durationMillis = 260, easing = FastOutSlowInEasing)
                )
                val exit = fadeOut(
                    animationSpec = tween(durationMillis = 190, easing = FastOutSlowInEasing)
                ) + slideOutHorizontally(
                    animationSpec = tween(durationMillis = 220, easing = FastOutSlowInEasing)
                ) { fullWidth ->
                    if (exitDir >= 0) (fullWidth * 0.22f).toInt() else -(fullWidth * 0.22f).toInt()
                } + scaleOut(
                    targetScale = if (exitDir >= 0) 0.94f else 0.97f,
                    animationSpec = tween(durationMillis = 210, easing = FastOutSlowInEasing)
                )
                (enter togetherWith exit).using(SizeTransform(clip = false))
            },
            label = "MergeSuggestionCardTransition"
        ) { displayed ->
            val pairKey = FaceClusteringEngine.canonicalPairKey(displayed.target.personId, displayed.source.personId)
            val isInitialCard = remember(pairKey) {
                if (firstSeenPairKeyHolder[0] == null) {
                    firstSeenPairKeyHolder[0] = pairKey
                    true
                } else {
                    firstSeenPairKeyHolder[0] == pairKey
                }
            }
            val shownAtUptimeMs = remember(pairKey) {
                if (isInitialCard) 0L else android.os.SystemClock.uptimeMillis()
            }
            var isTapReady by remember(pairKey) { mutableStateOf(isInitialCard) }
            LaunchedEffect(pairKey) {
                if (!isInitialCard) {
                    kotlinx.coroutines.delay(REVIEW_CARD_TAP_GUARD_MS)
                    isTapReady = true
                }
            }
            val actionRowAlpha by animateFloatAsState(
                targetValue = if (isTapReady) 1f else 0.58f,
                animationSpec = tween(durationMillis = 160),
                label = "MergeActionSettleAlpha"
            )
            var tappedPairKey by remember(pairKey) { mutableStateOf<String?>(null) }
            LaunchedEffect(tappedPairKey) {
                if (tappedPairKey != null) {
                    kotlinx.coroutines.delay(900L)
                    tappedPairKey = null
                }
            }
            fun guardTap(direction: Int, action: () -> Unit) {
                if (tappedPairKey == pairKey) return
                if (shownAtUptimeMs > 0L && android.os.SystemClock.uptimeMillis() - shownAtUptimeMs < REVIEW_CARD_TAP_GUARD_MS) return
                tappedPairKey = pairKey
                lastExitDirection = direction
                action()
            }

            MergeSuggestionCardBody(
                displayed = displayed,
                remainingCount = totalCount,
                actionRowAlpha = actionRowAlpha,
                onInspectPerson = onInspectPerson,
                onCombine = { guardTap(+1) { onCombine(displayed) } },
                onDismiss = { guardTap(-1) { onDismiss(displayed) } }
            )
        }
    }
}

@Composable
private fun MergeSuggestionCardBody(
    displayed: PersonMergeSuggestionUi,
    remainingCount: Int,
    actionRowAlpha: Float,
    onInspectPerson: (suggestion: PersonMergeSuggestionUi, index: Int) -> Unit,
    onCombine: () -> Unit,
    onDismiss: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        val isAgeBridge = displayed.reason == FaceClusteringEngine.MergeSuggestionReason.AGE_PROGRESSION_BRIDGE
        val isFamilyChild = displayed.reason == FaceClusteringEngine.MergeSuggestionReason.FAMILY_CONTEXT_CHILD
        val isCompanionContext = displayed.reason == FaceClusteringEngine.MergeSuggestionReason.COMPANION_CONTEXT
        val matchPercent = (displayed.similarity.coerceIn(0f, 1f) * 100f).toInt()
        val cardTitle = when {
            displayed.target.isPet -> "Same pet?"
            isAgeBridge && displayed.target.isNamed -> "Earlier photos of ${displayed.target.name}?"
            isAgeBridge -> "Same person growing up?"
            isFamilyChild && displayed.target.isNamed -> "More photos of ${displayed.target.name}?"
            isFamilyChild -> "Same child?"
            isCompanionContext && displayed.target.isNamed -> "More photos of ${displayed.target.name}?"
            else -> "Same person?"
        }
        val cardSubtitle = when {
            isAgeBridge -> "Keeps separate face templates for each age · tap to inspect"
            isFamilyChild -> "Photographed with the same family · tap to inspect"
            isCompanionContext -> "Often photographed with the same friends · $matchPercent% match"
            else -> "$matchPercent% match · tap either photo to inspect"
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = cardTitle,
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = cardSubtitle,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val tier = LuminaControlMath.classifyMatchConfidence(displayed.similarity)
                if (matchPercent >= 20) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = when (tier) {
                            LuminaControlMath.MatchConfidenceTier.HIGH -> MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                            else -> MaterialTheme.colorScheme.surfaceContainerHighest
                        }
                    ) {
                        Text(
                            text = "$matchPercent%",
                            style = MaterialTheme.typography.labelSmall.copy(
                                fontWeight = FontWeight.SemiBold,
                                fontFeatureSettings = "tnum"
                            ),
                            color = when (tier) {
                                LuminaControlMath.MatchConfidenceTier.HIGH -> MaterialTheme.colorScheme.primary
                                else -> MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
                ReviewRemainingCountBadge(remainingCount = remainingCount)
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(16.dp))
                    .oneUiClickable(pressedScale = 0.94f) { onInspectPerson(displayed, 0) }
                    .padding(vertical = 4.dp)
            ) {
                PersonAvatar(
                    cropPath = displayed.target.coverCropPath,
                    contentDescription = displayed.target.displayTitle,
                    size = 64.dp,
                    isFavorite = displayed.target.isFavorite,
                    isPet = displayed.target.isPet,
                    borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.4f)
                )
                Spacer(Modifier.height(5.dp))
                Text(
                    text = displayed.target.displayTitle,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                val targetMeta = buildString {
                    append("${displayed.target.photoCount} items")
                    displayed.target.yearSpanLabel?.let { append(" · $it") }
                }
                Text(
                    text = targetMeta,
                    fontSize = 10.5.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Box(
                modifier = Modifier
                    .size(34.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.CompareArrows,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(18.dp)
                )
            }

            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(16.dp))
                    .oneUiClickable(pressedScale = 0.94f) { onInspectPerson(displayed, 1) }
                    .padding(vertical = 4.dp)
            ) {
                PersonAvatar(
                    cropPath = displayed.source.coverCropPath,
                    contentDescription = displayed.source.displayTitle,
                    size = 64.dp,
                    isFavorite = displayed.source.isFavorite,
                    isPet = displayed.source.isPet,
                    borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.4f)
                )
                Spacer(Modifier.height(5.dp))
                Text(
                    text = displayed.source.displayTitle,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                val sourceMeta = buildString {
                    append("${displayed.source.photoCount} items")
                    displayed.source.yearSpanLabel?.let { append(" · $it") }
                }
                Text(
                    text = sourceMeta,
                    fontSize = 10.5.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        LuminaDialogActionRow(
            secondaryLabel = "Not the same",
            primaryLabel = if (isAgeBridge) "Link ages" else "Combine",
            primaryIcon = Icons.Rounded.Merge,
            onSecondaryClick = onDismiss,
            onPrimaryClick = onCombine,
            modifier = Modifier.graphicsLayer { alpha = actionRowAlpha }
        )
    }
}

@Composable
private fun PossibleFacePromptCardBody(
    displayed: TeachAiReviewItemUi.PossibleMatch,
    remainingCount: Int,
    isUnmeteredWifi: Boolean,
    actionRowAlpha: Float,
    onInspectTarget: (TeachAiReviewItemUi.PossibleMatch) -> Unit,
    onInspectCandidate: (TeachAiReviewItemUi.PossibleMatch) -> Unit,
    onConfirm: () -> Unit,
    onReject: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        val matchPercent = (displayed.similarity.coerceIn(0f, 1f) * 100f).toInt()
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "Is this ${displayed.targetPerson.displayTitle}?",
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "Possible match · tap photo to zoom",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val tier = LuminaControlMath.classifyMatchConfidence(displayed.similarity)
                if (matchPercent >= 20) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = when (tier) {
                            LuminaControlMath.MatchConfidenceTier.HIGH -> MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                            else -> MaterialTheme.colorScheme.surfaceContainerHighest
                        }
                    ) {
                        Text(
                            text = "$matchPercent%",
                            style = MaterialTheme.typography.labelSmall.copy(
                                fontWeight = FontWeight.SemiBold,
                                fontFeatureSettings = "tnum"
                            ),
                            color = when (tier) {
                                LuminaControlMath.MatchConfidenceTier.HIGH -> MaterialTheme.colorScheme.primary
                                else -> MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
                ReviewRemainingCountBadge(remainingCount = remainingCount)
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(16.dp))
                    .oneUiClickable(pressedScale = 0.94f) { onInspectTarget(displayed) }
                    .padding(vertical = 4.dp)
            ) {
                PersonAvatar(
                    cropPath = displayed.targetPerson.coverCropPath,
                    contentDescription = displayed.targetPerson.displayTitle,
                    size = 64.dp,
                    isFavorite = displayed.targetPerson.isFavorite,
                    isPet = displayed.targetPerson.isPet,
                    borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.4f)
                )
                Spacer(Modifier.height(5.dp))
                Text(
                    text = displayed.targetPerson.displayTitle,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "${displayed.targetPerson.photoCount} items",
                    fontSize = 10.5.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Box(
                modifier = Modifier
                    .size(34.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.CompareArrows,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(18.dp)
                )
            }

            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(16.dp))
                    .oneUiClickable(pressedScale = 0.94f) { onInspectCandidate(displayed) }
                    .padding(vertical = 4.dp)
            ) {
                Box(contentAlignment = Alignment.BottomEnd) {
                    if (!displayed.cropPath.isNullOrBlank()) {
                        PersonAvatar(
                            cropPath = displayed.cropPath,
                            contentDescription = "Tap to inspect face",
                            size = 64.dp,
                            isPet = displayed.targetPerson.isPet,
                            borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.4f)
                        )
                    } else {
                        BoxFaceCropAvatar(
                            item = displayed.item,
                            bboxLeft = displayed.bboxLeft,
                            bboxTop = displayed.bboxTop,
                            bboxRight = displayed.bboxRight,
                            bboxBottom = displayed.bboxBottom,
                            isUnmeteredWifi = isUnmeteredWifi,
                            borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.4f),
                            size = 64.dp
                        )
                    }
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surface,
                        shadowElevation = 2.dp,
                        modifier = Modifier.size(20.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.ZoomIn,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.padding(3.dp)
                        )
                    }
                }
                Spacer(Modifier.height(5.dp))
                Text(
                    text = "Tap to zoom",
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = if (displayed.sourcePersonId.isBlank()) "Unmatched face" else "Single photo",
                    fontSize = 10.5.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        LuminaDialogActionRow(
            secondaryLabel = "Not ${displayed.targetPerson.displayTitle}",
            primaryLabel = "Yes, add",
            primaryIcon = Icons.Rounded.Check,
            onSecondaryClick = onReject,
            onPrimaryClick = onConfirm,
            modifier = Modifier.graphicsLayer { alpha = actionRowAlpha }
        )
    }
}

@Composable
private fun BoxFaceCropAvatar(
    item: MediaItem,
    bboxLeft: Float,
    bboxTop: Float,
    bboxRight: Float,
    bboxBottom: Float,
    isUnmeteredWifi: Boolean,
    borderColor: Color,
    size: androidx.compose.ui.unit.Dp
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current
    val sizePx = remember(size, density) { with(density) { size.toPx() }.coerceAtLeast(1f) }
    var intrinsicSize by remember(item.id) {
        val fw = (item.effectiveWidth ?: 0).toFloat()
        val fh = (item.effectiveHeight ?: 0).toFloat()
        mutableStateOf(if (fw > 0f && fh > 0f) Size(fw, fh) else Size.Unspecified)
    }

    val imageModel = remember(item.id, item.localContentUri, item.thumbnailLink, item.isVideo, isUnmeteredWifi) {
        val data: Any? = when {
            item.isLocal && !item.localContentUri.isNullOrBlank() && !item.isVideo ->
                Uri.parse(item.localContentUri)
            item.isLocal && !item.localContentUri.isNullOrBlank() ->
                LocalThumbnailRequest(item.localContentUri, isVideo = true)
            else -> {
                val offlinePath = if (!item.isVideo) container.offlineMediaManager.getOfflineFilePath(item.id) else null
                val offlineFile = offlinePath?.let(::File)?.takeIf { it.exists() }
                offlineFile ?: DriveThumbnailRequest(
                    fileId = item.id,
                    thumbnailLink = item.thumbnailLink,
                    isUnmeteredWifi = isUnmeteredWifi,
                    isVideo = item.isVideo,
                    sizeBytes = item.sizeBytes,
                    requestedMaxPx = if (isUnmeteredWifi) 1080 else 720
                )
            }
        }
        ImageRequest.Builder(context)
            .data(data)
            .size(256)
            .crossfade(true)
            .build()
    }

    val box = PersonMemoryEngine.FaceBox(bboxLeft, bboxTop, bboxRight, bboxBottom)
    val hasValidBox = box.isValidBox && !box.isLegacyWholePhotoPlaceholder

    Box(
        modifier = Modifier
            .size(size)
            .clip(CircleShape)
            .background(MaterialTheme.colorScheme.surfaceContainerHighest)
            .border(1.5.dp, borderColor, CircleShape),
        contentAlignment = Alignment.Center
    ) {
        AsyncImage(
            model = imageModel,
            imageLoader = imageLoader,
            contentDescription = "Detected face",
            contentScale = if (hasValidBox) ContentScale.Fit else ContentScale.Crop,
            onSuccess = { success ->
                val s = success.painter.intrinsicSize
                if (s.width.isFinite() && s.height.isFinite() && s.width > 0f && s.height > 0f) {
                    intrinsicSize = s
                }
            },
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    if (hasValidBox && intrinsicSize != Size.Unspecified && intrinsicSize.width > 0f && intrinsicSize.height > 0f) {
                        val fitScale = kotlin.math.min(sizePx / intrinsicSize.width, sizePx / intrinsicSize.height)
                        val drawnW = intrinsicSize.width * fitScale
                        val drawnH = intrinsicSize.height * fitScale
                        val faceW = box.width * drawnW
                        val faceH = box.height * drawnH
                        val zoom = (sizePx * 0.72f / kotlin.math.max(kotlin.math.max(faceW, faceH), 1f)).coerceIn(1.2f, 8f)
                        val offsetX = (box.centerX - 0.5f) * drawnW
                        val offsetY = (box.centerY - 0.5f) * drawnH
                        scaleX = zoom
                        scaleY = zoom
                        translationX = -offsetX * zoom
                        translationY = -offsetY * zoom
                    }
                }
        )
    }
}

@Composable
private fun SmartScanProgressBanner(
    progress: SmartIndexProgress,
    onScanAll: () -> Unit,
    onPause: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .fillMaxWidth()
            .border(
                0.7.dp,
                MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f),
                RoundedCornerShape(20.dp)
            )
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 13.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(
                        imageVector = if (progress.isPausedByUser && !progress.isIndexing) {
                            Icons.Rounded.Pause
                        } else {
                            Icons.Rounded.AutoAwesome
                        },
                        contentDescription = null,
                        tint = if (progress.isPausedByUser && !progress.isIndexing) {
                            MaterialTheme.colorScheme.onSurfaceVariant
                        } else {
                            MaterialTheme.colorScheme.primary
                        },
                        modifier = Modifier.size(18.dp)
                    )
                    Column {
                        Text(
                            text = when {
                                progress.isDownloadingModels -> "Preparing on-device AI models…"
                                progress.isIndexing -> progress.statusText ?: "Analyzing photos & videos on-device…"
                                progress.isPausedByUser -> progress.statusText ?: "Library scan paused"
                                !progress.statusText.isNullOrBlank() -> progress.statusText
                                else -> "${progress.remainingPhotos} more items ready to scan"
                            },
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                            color = MaterialTheme.colorScheme.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = when {
                                progress.isPausedByUser && !progress.isIndexing && progress.totalEligiblePhotos > 0 ->
                                    "${progress.totalIndexedPhotos}/${progress.totalEligiblePhotos} indexed · Stays paused until you resume"
                                progress.isPausedByUser && !progress.isIndexing ->
                                    "Automatic background scans paused until you resume"
                                progress.isIndexing && progress.totalEligiblePhotos > 0 -> {
                                    val percent = scanPercent(progress.totalIndexedPhotos, progress.totalEligiblePhotos)
                                    val eta = progress.estimatedRemainingMs?.let(::formatScanEta)
                                        ?: if (progress.remainingPhotos == 0) "Finishing…" else "Estimating time…"
                                    "$percent% · $eta · ${progress.totalIndexedPhotos}/${progress.totalEligiblePhotos}"
                                }
                                else -> "${progress.totalIndexedPhotos}/${progress.totalEligiblePhotos} indexed"
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
                if (progress.isIndexing) {
                    IconButton(onClick = onPause, modifier = Modifier.size(32.dp)) {
                        Icon(Icons.Rounded.Pause, contentDescription = "Pause library scan", modifier = Modifier.size(18.dp))
                    }
                } else if (!progress.isDownloadingModels) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        if (!progress.isPausedByUser && progress.statusText?.contains("Wi-Fi", ignoreCase = true) == true) {
                            IconButton(onClick = onPause, modifier = Modifier.size(32.dp)) {
                                Icon(Icons.Rounded.Pause, contentDescription = "Pause library scan", modifier = Modifier.size(18.dp))
                            }
                        }
                        FilledTonalButton(
                            onClick = onScanAll,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                            modifier = Modifier.height(32.dp)
                        ) {
                            Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(Modifier.width(3.dp))
                            Text(if (progress.isPausedByUser) "Resume" else "Scan all", fontSize = 12.sp)
                        }
                    }
                }
            }

            if (progress.isIndexing || progress.isDownloadingModels) {
                val frac = if (progress.totalEligiblePhotos > 0) {
                    (progress.totalIndexedPhotos.toFloat() / progress.totalEligiblePhotos).coerceIn(0f, 1f)
                } else 0f
                if (progress.isDownloadingModels || frac <= 0.01f) {
                    LinearProgressIndicator(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp)
                            .clip(CircleShape)
                    )
                } else {
                    LinearProgressIndicator(
                        progress = { frac },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp)
                            .clip(CircleShape)
                    )
                }
            }
        }
    }
}

@Composable
private fun PeopleEmptyState(
    isHiddenView: Boolean,
    isSinglePhotoView: Boolean = false,
    singlePhotoCount: Int = 0,
    isScanning: Boolean,
    isPaused: Boolean = false,
    onScanNow: () -> Unit,
    onViewSinglePhoto: () -> Unit = {}
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 24.dp, vertical = 56.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Box(
            modifier = Modifier
                .size(68.dp)
                .clip(CircleShape)
                .background(MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = if (isHiddenView) Icons.Rounded.VisibilityOff else Icons.Rounded.Face,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(34.dp)
            )
        }
        Text(
            text = when {
                isHiddenView -> "No hidden people"
                isSinglePhotoView -> "No single-photo faces or pets"
                isScanning -> "Finding faces on your device…"
                isPaused -> "Library scan paused"
                else -> "No people grouped yet"
            },
            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
            color = MaterialTheme.colorScheme.onSurface
        )
        Text(
            text = when {
                isHiddenView ->
                    "People you hide from the main People list will appear here so you can restore them anytime."
                isSinglePhotoView ->
                    "1-photo detections stay tucked away here until they group into 2+ photos or get named."
                singlePhotoCount > 0 ->
                    "1-photo detections stay hidden until a person or pet appears in 2+ photos. Confident matches still appear as Combine suggestions."
                else ->
                    "Lumina recognizes faces and objects 100% locally across your phone and connected Google Drive folders — your photos never leave your device."
            },
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center
        )
        if (!isHiddenView && !isSinglePhotoView) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                    .padding(horizontal = 12.dp, vertical = 6.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Lock,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(13.dp)
                )
                Text(
                    text = "Locked & hidden folders are always skipped",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            if (singlePhotoCount > 0) {
                FilledTonalButton(onClick = onViewSinglePhoto, shape = RoundedCornerShape(20.dp)) {
                    Text("View $singlePhotoCount single-photo faces & pets", fontWeight = FontWeight.SemiBold)
                }
            }
            if (!isScanning) {
                Spacer(Modifier.height(4.dp))
                Button(onClick = onScanNow, shape = RoundedCornerShape(20.dp)) {
                    Icon(
                        if (isPaused) Icons.Rounded.PlayArrow else Icons.Rounded.AutoAwesome,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(if (isPaused) "Resume library scan" else "Scan photos now", fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }
}

/**
 * Full-screen high-resolution photo lightbox opened right on top of "Same person?" / Combine
 * popups so you can inspect full photos (swipe through all photos of each person, pinch or
 * double-tap to zoom, and switch between the two people to compare) — and pressing Back or
 * tapping the back arrow returns straight back to the popup!
 */
@Composable
internal fun PersonFullPhotoPreviewDialog(
    people: List<PersonSummary>,
    initialPersonIndex: Int,
    getPhotosForPerson: (PersonSummary) -> List<MediaItem>,
    onDismiss: () -> Unit
) {
    if (people.isEmpty()) return
    val context = LocalContext.current
    val appContainer = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()
    val dialogReveal = remember { Animatable(0f) }
    var isDismissing by remember { mutableStateOf(false) }
    val personsNameMap by appContainer.smartRecognitionManager.personNamesByIdFlow
        .collectAsStateWithLifecycle()
    val activePersonBlue = Color(0xFF3B8BFF)
    val otherFaceGray = Color(0xFFA8B0BC)

    LaunchedEffect(Unit) {
        dialogReveal.animateTo(1f, tween(220, easing = OneUiMotion.FluidEasing))
    }

    fun dismissSmooth() {
        if (isDismissing) return
        isDismissing = true
        scope.launch {
            dialogReveal.animateTo(0f, tween(170, easing = OneUiMotion.FluidEasing))
            onDismiss()
        }
    }

    var activePersonIndex by remember(people, initialPersonIndex) {
        mutableIntStateOf(initialPersonIndex.coerceIn(0, people.lastIndex))
    }
    val activePerson = people.getOrNull(activePersonIndex) ?: people.first()
    val photos by produceState<List<MediaItem>>(
        initialValue = emptyList(),
        key1 = activePerson.personId,
        key2 = activePerson.photoIds
    ) {
        value = withContext(Dispatchers.Default) {
            getPhotosForPerson(activePerson)
        }
    }

    Dialog(
        onDismissRequest = ::dismissSmooth,
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
            dismissOnBackPress = true,
            dismissOnClickOutside = false
        )
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    val v = dialogReveal.value.coerceIn(0f, 1f)
                    alpha = v
                    val s = 0.94f + 0.06f * v
                    scaleX = s
                    scaleY = s
                }
                .background(Color.Black)
        ) {
            if (photos.isEmpty()) {
                // Fallback to larger avatar preview if full media isn't cached yet
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center
                ) {
                    PersonAvatar(
                        cropPath = activePerson.coverCropPath,
                        contentDescription = activePerson.displayTitle,
                        size = 200.dp,
                        isPet = activePerson.isPet
                    )
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .align(Alignment.TopCenter)
                        .statusBarsPadding()
                        .padding(horizontal = 8.dp, vertical = 8.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        IconButton(onClick = ::dismissSmooth) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                contentDescription = "Back",
                                tint = Color.White
                            )
                        }
                        Text(
                            text = activePerson.displayTitle,
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = Color.White
                        )
                    }
                }
            } else {
                key(activePerson.personId) {
                val pagerState = rememberPagerState(
                    initialPage = 0,
                    pageCount = { photos.size }
                )

                HorizontalPager(
                    state = pagerState,
                    key = { idx -> "${activePerson.personId}_${photos.getOrNull(idx)?.id ?: idx}" },
                    modifier = Modifier
                        .fillMaxSize()
                        .blockSystemEdgeBackHorizontalScroll()
                ) { pageIdx ->
                    val item = photos.getOrNull(pageIdx) ?: return@HorizontalPager
                    val pageScope = rememberCoroutineScope()
                    val scaleAnim = remember(item.id) { Animatable(1f) }
                    val panXAnim = remember(item.id) { Animatable(0f) }
                    val panYAnim = remember(item.id) { Animatable(0f) }
                    var containerSize by remember { mutableStateOf(IntSize.Zero) }

                    val request = remember(item.id, item.localContentUri, item.thumbnailLink, item.isVideo) {
                        val data: Any? = when {
                            item.isLocal && !item.localContentUri.isNullOrBlank() && !item.isVideo ->
                                Uri.parse(item.localContentUri)
                            item.isLocal && !item.localContentUri.isNullOrBlank() ->
                                LocalThumbnailRequest(item.localContentUri, isVideo = true)
                            else -> {
                                val offlinePath = if (!item.isVideo) {
                                    appContainer.offlineMediaManager.getOfflineFilePath(item.id)
                                } else null
                                val offlineFile = offlinePath?.let(::File)?.takeIf { it.exists() }
                                offlineFile ?: DriveThumbnailRequest(
                                    fileId = item.id,
                                    thumbnailLink = item.thumbnailLink,
                                    isUnmeteredWifi = true,
                                    isVideo = item.isVideo,
                                    sizeBytes = item.sizeBytes,
                                    requestedMaxPx = 1600
                                )
                            }
                        }
                        ImageRequest.Builder(context)
                            .data(data)
                            .size(1600)
                            .crossfade(true)
                            .build()
                    }

                    val pageFaces by remember(item.id) {
                        appContainer.smartRecognitionManager.observeFaceBoxesForPhoto(item.id)
                    }.collectAsStateWithLifecycle(initialValue = emptyList())
                    var intrinsicSize by remember(item.id) {
                        val fw = (item.effectiveWidth ?: 0).toFloat()
                        val fh = (item.effectiveHeight ?: 0).toFloat()
                        mutableStateOf(if (fw > 0f && fh > 0f) Size(fw, fh) else Size.Unspecified)
                    }

                    BoxWithConstraints(
                        modifier = Modifier
                            .fillMaxSize()
                            .onSizeChanged { containerSize = it }
                            .pointerInput(item.id) {
                                detectTapGestures(
                                    onDoubleTap = {
                                        val zoomSpring = spring<Float>(dampingRatio = 0.85f, stiffness = 460f)
                                        if (scaleAnim.value > 1.05f) {
                                            pageScope.launch { scaleAnim.animateTo(1f, zoomSpring) }
                                            pageScope.launch { panXAnim.animateTo(0f, zoomSpring) }
                                            pageScope.launch { panYAnim.animateTo(0f, zoomSpring) }
                                        } else {
                                            pageScope.launch { scaleAnim.animateTo(2.4f, zoomSpring) }
                                        }
                                    }
                                )
                            }
                            .pointerInput(item.id) {
                                awaitEachGesture {
                                    awaitFirstDown(requireUnconsumed = false)
                                    var curScale = scaleAnim.value
                                    var curPanX = panXAnim.value
                                    var curPanY = panYAnim.value
                                    while (true) {
                                        val event = awaitPointerEvent()
                                        val pressedCount = event.changes.count { it.pressed }
                                        if (pressedCount == 0) break
                                        val zoomChange = event.calculateZoom()
                                        val panChange = event.calculatePan()
                                        val centroidSize = event.calculateCentroidSize(useCurrent = false)
                                        val isPinching = pressedCount >= 2 && (zoomChange != 1f || centroidSize > 0f)
                                        if (isPinching || curScale > 1.02f) {
                                            curScale = (curScale * zoomChange).coerceIn(1f, 4.5f)
                                            val maxX = (containerSize.width * (curScale - 1f)) * 0.5f
                                            val maxY = (containerSize.height * (curScale - 1f)) * 0.5f
                                            if (curScale <= 1.02f) {
                                                curPanX = 0f
                                                curPanY = 0f
                                            } else {
                                                curPanX = (curPanX + panChange.x).coerceIn(-maxX, maxX)
                                                curPanY = (curPanY + panChange.y).coerceIn(-maxY, maxY)
                                            }
                                            val targetScale = curScale
                                            val targetPanX = curPanX
                                            val targetPanY = curPanY
                                            pageScope.launch {
                                                scaleAnim.snapTo(targetScale)
                                                panXAnim.snapTo(targetPanX)
                                                panYAnim.snapTo(targetPanY)
                                            }
                                            event.changes.forEach { it.consume() }
                                        }
                                    }
                                }
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        val containerW = constraints.maxWidth.toFloat()
                        val containerH = constraints.maxHeight.toFloat()

                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .graphicsLayer {
                                    scaleX = scaleAnim.value
                                    scaleY = scaleAnim.value
                                    translationX = panXAnim.value
                                    translationY = panYAnim.value
                                }
                        ) {
                            AsyncImage(
                                model = request,
                                imageLoader = imageLoader,
                                contentDescription = item.name,
                                contentScale = ContentScale.Fit,
                                onSuccess = { success ->
                                    val s = success.painter.intrinsicSize
                                    if (s.width.isFinite() && s.height.isFinite() && s.width > 0f && s.height > 0f) {
                                        intrinsicSize = s
                                    }
                                },
                                modifier = Modifier.fillMaxSize()
                            )

                            // Face highlight overlay: active person in crisp vibrant blue, all other people in muted gray!
                            if (intrinsicSize != Size.Unspecified &&
                                intrinsicSize.width > 0f &&
                                intrinsicSize.height > 0f &&
                                pageFaces.isNotEmpty()
                            ) {
                                val localizedFaces = remember(pageFaces, containerW, containerH, intrinsicSize, activePerson.personId) {
                                    pageFaces.mapNotNull { f ->
                                        val box = PersonMemoryEngine.FaceBox(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom)
                                        val isFullFrameManual = box.isLegacyWholePhotoPlaceholder ||
                                            (!f.faceId.contains("_pet") && box == PersonMemoryEngine.FaceBox(0.05f, 0.05f, 0.95f, 0.95f)) ||
                                            (f.faceId.contains("_manual") && box.width >= 0.85f && box.height >= 0.85f)
                                        if (isFullFrameManual) return@mapNotNull null
                                        val rect = computeFittedFaceRect(
                                            containerW = containerW,
                                            containerH = containerH,
                                            imageW = intrinsicSize.width,
                                            imageH = intrinsicSize.height,
                                            bboxLeft = f.bboxLeft,
                                            bboxTop = f.bboxTop,
                                            bboxRight = f.bboxRight,
                                            bboxBottom = f.bboxBottom
                                        ) ?: return@mapNotNull null
                                        Triple(f, rect, f.personId == activePerson.personId)
                                    }.sortedBy { if (it.third) 1 else 0 } // Draw active blue face on top
                                }

                                if (localizedFaces.isNotEmpty()) {
                                    val fittedImageRect = remember(containerW, containerH, intrinsicSize) {
                                        val scale = minOf(containerW / intrinsicSize.width, containerH / intrinsicSize.height)
                                        val drawnW = intrinsicSize.width * scale
                                        val drawnH = intrinsicSize.height * scale
                                        val ox = (containerW - drawnW) * 0.5f
                                        val oy = (containerH - drawnH) * 0.5f
                                        androidx.compose.ui.geometry.Rect(ox, oy, ox + drawnW, oy + drawnH)
                                    }
                                    Canvas(modifier = Modifier.fillMaxSize()) {
                                        for ((face, r, isActiveFace) in localizedFaces) {
                                            val faceRect = androidx.compose.ui.geometry.Rect(r.left, r.top, r.left + r.width, r.top + r.height)
                                            val isPet = face.faceId.contains("_pet") || (isActiveFace && activePerson.isPet)
                                            drawCameraFocusBrackets(
                                                rect = faceRect,
                                                isAccent = isActiveFace,
                                                isPet = isPet,
                                                bounds = fittedImageRect
                                            )
                                        }
                                    }

                                    // Floating name tags: active face in blue pill, other faces in subtle gray pill
                                    val pillGapPx = with(density) { 6.dp.toPx() }
                                    val pillTopSafe = with(density) { 96.dp.toPx() }
                                    val pillBottomSafe = with(density) { 104.dp.toPx() }
                                    val pillH = with(density) { 24.dp.toPx() }
                                    for ((face, r, isActiveFace) in localizedFaces) {
                                        val label = if (isActiveFace) {
                                            activePerson.displayTitle
                                        } else {
                                            face.personId?.let { personsNameMap[it] }?.takeIf { it.isNotBlank() } ?: continue
                                        }
                                        val estW = with(density) { (label.length.coerceIn(4, 15) * 7.2f + 22f).dp.toPx() }
                                        val px = (r.left + r.width * 0.5f - estW * 0.5f)
                                            .coerceIn(pillGapPx, (containerW - estW - pillGapPx).coerceAtLeast(pillGapPx))
                                        val belowY = r.top + r.height + pillGapPx
                                        val py = if (belowY + pillH <= containerH - pillBottomSafe) {
                                            belowY
                                        } else {
                                            (r.top - pillH - pillGapPx).coerceAtLeast(pillTopSafe)
                                        }
                                        Surface(
                                            shape = RoundedCornerShape(50),
                                            color = if (isActiveFace) activePersonBlue else Color(0xCC242830),
                                            shadowElevation = if (isActiveFace) 4.dp else 1.dp,
                                            modifier = Modifier
                                                .offset { IntOffset(px.roundToInt(), py.roundToInt()) }
                                                .border(
                                                    width = if (isActiveFace) 1.dp else 0.7.dp,
                                                    color = if (isActiveFace) {
                                                        Color.White.copy(alpha = 0.55f)
                                                    } else {
                                                        otherFaceGray.copy(alpha = 0.45f)
                                                    },
                                                    shape = RoundedCornerShape(50)
                                                )
                                        ) {
                                            Text(
                                                text = label,
                                                color = if (isActiveFace) Color.White else Color(0xFFD5DAE2),
                                                fontSize = 11.sp,
                                                fontWeight = if (isActiveFace) FontWeight.Bold else FontWeight.Medium,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp)
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Top bar scrim with Back button + person & photo info
                val currentPhoto = photos.getOrNull(pagerState.currentPage)
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .align(Alignment.TopCenter)
                        .background(
                            Brush.verticalGradient(
                                listOf(Color.Black.copy(alpha = 0.72f), Color.Transparent)
                            )
                        )
                        .statusBarsPadding()
                        .padding(horizontal = 8.dp, vertical = 8.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        IconButton(onClick = ::dismissSmooth) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                contentDescription = "Back",
                                tint = Color.White
                            )
                        }
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = activePerson.displayTitle,
                                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = Color.White,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            val datePart = currentPhoto?.fullDateLabel?.takeIf { it.isNotBlank() }
                            val metaLine = buildString {
                                append("${(pagerState.currentPage + 1).coerceAtMost(photos.size)} of ${photos.size}")
                                if (datePart != null) append(" · $datePart")
                            }
                            Text(
                                text = metaLine,
                                style = MaterialTheme.typography.labelSmall,
                                color = Color.White.copy(alpha = 0.78f),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
                }
            }

            // Bottom quick-switch strip when comparing 2+ people so you can flip between them in 1 tap!
            if (people.size >= 2) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .align(Alignment.BottomCenter)
                        .background(
                            Brush.verticalGradient(
                                listOf(Color.Transparent, Color.Black.copy(alpha = 0.78f))
                            )
                        )
                        .navigationBarsPadding()
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    contentAlignment = Alignment.Center
                ) {
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        itemsIndexed(people, key = { _, p -> "switch_${p.personId}" }) { idx, person ->
                            val isActive = idx == activePersonIndex
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = if (isActive) {
                                    activePersonBlue
                                } else {
                                    Color.White.copy(alpha = 0.14f)
                                },
                                modifier = Modifier
                                    .clip(RoundedCornerShape(50))
                                    .border(
                                        width = if (isActive) 1.5.dp else 0.7.dp,
                                        color = if (isActive) {
                                            Color.White.copy(alpha = 0.65f)
                                        } else {
                                            otherFaceGray.copy(alpha = 0.35f)
                                        },
                                        shape = RoundedCornerShape(50)
                                    )
                                    .clickable { activePersonIndex = idx }
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    modifier = Modifier.padding(start = 5.dp, end = 12.dp, top = 5.dp, bottom = 5.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = person.coverCropPath,
                                        contentDescription = person.displayTitle,
                                        size = 30.dp,
                                        isPet = person.isPet
                                    )
                                    Column {
                                        Text(
                                            text = person.displayTitle,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            color = if (isActive) Color.White else Color(0xFFD5DAE2),
                                            maxLines = 1
                                        )
                                        Text(
                                            text = if (person.photoCount == 1) "1 photo" else "${person.photoCount} photos",
                                            fontSize = 10.sp,
                                            color = if (isActive) {
                                                Color.White.copy(alpha = 0.84f)
                                            } else {
                                                Color.White.copy(alpha = 0.65f)
                                            },
                                            maxLines = 1
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun TeachAiQuickReviewBannerCard(
    items: List<TeachAiReviewItemUi>,
    onStartReview: () -> Unit,
    onDismiss: () -> Unit
) {
    val mergeCount = items.count { it is TeachAiReviewItemUi.MergePair }
    val matchCount = items.count { it is TeachAiReviewItemUi.PossibleMatch }
    val auditCount = items.count { it is TeachAiReviewItemUi.UncertainOutlier || it is TeachAiReviewItemUi.SuspiciousUnnamed }
    val subtitleText = buildList {
        if (mergeCount > 0) add("$mergeCount merge${if (mergeCount > 1) "s" else ""}")
        if (matchCount > 0) add("$matchCount match${if (matchCount > 1) "es" else ""}")
        if (auditCount > 0) add("$auditCount check${if (auditCount > 1) "s" else ""}")
    }.joinToString(" · ").ifBlank { "1-tap feedback sharpens recognition" }

    Surface(
        shape = RoundedCornerShape(22.dp),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.42f),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.24f)),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(22.dp))
            .clickable(onClick = onStartReview)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 14.dp, end = 6.dp, top = 12.dp, bottom = 12.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.AutoAwesome,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(20.dp)
                )
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "Teach AI · ${items.size} quick check${if (items.size > 1) "s" else ""}",
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = subtitleText,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = MaterialTheme.colorScheme.primary
            ) {
                Text(
                    text = "Review",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onPrimary,
                    modifier = Modifier.padding(horizontal = 13.dp, vertical = 7.dp)
                )
            }
            IconButton(
                onClick = onDismiss,
                modifier = Modifier.size(28.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Dismiss",
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(16.dp)
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun TeachAiReviewSheet(
    items: List<TeachAiReviewItemUi>,
    isCheckingFollowUp: Boolean = false,
    isUnmeteredWifi: Boolean,
    onInspectMergePerson: (PersonMergeSuggestionUi, Int) -> Unit = { _, _ -> },
    onPositive: (TeachAiReviewItemUi) -> Unit,
    onNegative: (TeachAiReviewItemUi) -> Unit,
    onDismiss: () -> Unit
) {
    val active = items.firstOrNull()
    if (active == null && !isCheckingFollowUp) {
        return
    }
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val haptic = LocalHapticFeedback.current
    val activeId = active?.id ?: "checking_library_followup"
    var showZoomInspector by remember(activeId) { mutableStateOf(false) }

    val firstItemIdHolder = remember { arrayOfNulls<String>(1) }
    val isInitialItem = remember(activeId) {
        if (active == null) {
            true
        } else if (firstItemIdHolder[0] == null) {
            firstItemIdHolder[0] = activeId
            true
        } else {
            firstItemIdHolder[0] == activeId
        }
    }
    val activeShownAtMs = remember(activeId) {
        if (isInitialItem) 0L else android.os.SystemClock.uptimeMillis()
    }
    var isTapReady by remember(activeId) { mutableStateOf(isInitialItem) }
    LaunchedEffect(activeId) {
        if (!isInitialItem) {
            kotlinx.coroutines.delay(REVIEW_CARD_TAP_GUARD_MS)
            isTapReady = true
        }
    }
    val actionRowAlpha by animateFloatAsState(
        targetValue = if (isTapReady) 1f else 0.58f,
        animationSpec = tween(durationMillis = 160),
        label = "LibraryReviewActionSettleAlpha"
    )
    var tappedId by remember(activeId) { mutableStateOf<String?>(null) }
    LaunchedEffect(tappedId) {
        if (tappedId != null) {
            kotlinx.coroutines.delay(900L)
            tappedId = null
        }
    }
    fun guardTap(action: () -> Unit) {
        if (active == null || tappedId == active.id) return
        if (activeShownAtMs > 0L && android.os.SystemClock.uptimeMillis() - activeShownAtMs < REVIEW_CARD_TAP_GUARD_MS) return
        tappedId = active.id
        action()
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        dragHandle = { LuminaSheetHandle() },
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
        containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            if (active == null) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Checking for more matches…",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "Updating AI with your feedback",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close")
                    }
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(170.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        CircularProgressIndicator(strokeWidth = 3.dp, modifier = Modifier.size(34.dp))
                        Text(
                            text = "Checking if new matches unlocked…",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
                Spacer(Modifier.height(8.dp))
            } else {
                val titleText = when (active) {
                    is TeachAiReviewItemUi.MergePair -> if (active.suggestion.target.isPet) "Same pet?" else "Same person?"
                    is TeachAiReviewItemUi.PossibleMatch -> "Is this ${active.targetPerson.displayTitle}?"
                    is TeachAiReviewItemUi.UncertainOutlier -> "Still ${active.ownerPerson.displayTitle}?"
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> "Is this a real person?"
                }
                val subText = when (active) {
                    is TeachAiReviewItemUi.MergePair -> {
                        val pct = ((active.suggestion.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                        "${items.size} left · Combine ${active.suggestion.target.photoCount} + ${active.suggestion.source.photoCount} photos ($pct%)"
                    }
                    is TeachAiReviewItemUi.PossibleMatch -> {
                        val pct = ((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                        "${items.size} left · $pct% match"
                    }
                    is TeachAiReviewItemUi.UncertainOutlier -> {
                        val pct = ((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                        "${items.size} left · low confidence ($pct%)"
                    }
                    is TeachAiReviewItemUi.SuspiciousUnnamed ->
                        "${items.size} left · low-clarity 1-photo detection"
                }
                val helperText = when (active) {
                    is TeachAiReviewItemUi.MergePair -> "Tap either circle to inspect full photos. Combining merges all photos into one group."
                    is TeachAiReviewItemUi.PossibleMatch -> "Confirming teaches this look & finds more photos. Rejecting trains the look-alike filter."
                    is TeachAiReviewItemUi.UncertainOutlier -> "Removing trains the AI to repel look-alikes. Keeping locks this photo permanently."
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> "Marking Not a face ignores similar posters/non-faces across your entire library (reversible in Settings)."
                }
                val positiveLabel = when (active) {
                    is TeachAiReviewItemUi.MergePair -> "Yes, combine"
                    is TeachAiReviewItemUi.PossibleMatch -> "Yes, it's ${active.targetPerson.displayTitle}"
                    is TeachAiReviewItemUi.UncertainOutlier -> "Keep"
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> "Keep person"
                }
                val negativeLabel = when (active) {
                    is TeachAiReviewItemUi.MergePair -> "Different"
                    is TeachAiReviewItemUi.PossibleMatch -> "Not ${active.targetPerson.displayTitle}"
                    is TeachAiReviewItemUi.UncertainOutlier -> "Not ${active.ownerPerson.displayTitle}"
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> "Not a face"
                }
                val headerAvatarCrop = when (active) {
                    is TeachAiReviewItemUi.MergePair -> active.suggestion.target.coverCropPath
                    is TeachAiReviewItemUi.PossibleMatch -> active.targetPerson.coverCropPath
                    is TeachAiReviewItemUi.UncertainOutlier -> active.ownerPerson.coverCropPath
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> active.person.coverCropPath
                }
                val headerIsPet = when (active) {
                    is TeachAiReviewItemUi.MergePair -> active.suggestion.target.isPet
                    is TeachAiReviewItemUi.PossibleMatch -> active.targetPerson.isPet
                    is TeachAiReviewItemUi.UncertainOutlier -> active.ownerPerson.isPet
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> active.person.isPet
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        PersonAvatar(
                            cropPath = headerAvatarCrop,
                            contentDescription = null,
                            size = 40.dp,
                            isPet = headerIsPet
                        )
                        Column {
                            Text(
                                text = titleText,
                                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Text(
                                text = subText,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close")
                    }
                }

                AnimatedContent(
                    targetState = active,
                    contentKey = { it.id },
                    transitionSpec = {
                        (fadeIn(tween(200, easing = FastOutSlowInEasing)) +
                            slideInHorizontally(tween(220, easing = FastOutSlowInEasing)) { (it * 0.12f).toInt() }) togetherWith
                            (fadeOut(tween(150)) + slideOutHorizontally(tween(170)) { -(it * 0.12f).toInt() })
                    },
                    label = "LibraryUnifiedReviewCard"
                ) { displayed ->
                    if (displayed is TeachAiReviewItemUi.MergePair) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 18.dp),
                            horizontalArrangement = Arrangement.spacedBy(24.dp, Alignment.CenterHorizontally),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(16.dp))
                                    .clickable { onInspectMergePerson(displayed.suggestion, 0) }
                                    .padding(6.dp)
                            ) {
                                PersonAvatar(
                                    cropPath = displayed.suggestion.target.coverCropPath,
                                    contentDescription = displayed.suggestion.target.displayTitle,
                                    size = 96.dp,
                                    isPet = displayed.suggestion.target.isPet,
                                    borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.6f)
                                )
                                Spacer(Modifier.height(6.dp))
                                Text(
                                    text = displayed.suggestion.target.displayTitle,
                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                    maxLines = 1
                                )
                                Text(
                                    text = "${displayed.suggestion.target.photoCount} photos",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Icon(
                                imageVector = Icons.Rounded.Merge,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(26.dp)
                            )
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(16.dp))
                                    .clickable { onInspectMergePerson(displayed.suggestion, 1) }
                                    .padding(6.dp)
                            ) {
                                PersonAvatar(
                                    cropPath = displayed.suggestion.source.coverCropPath,
                                    contentDescription = displayed.suggestion.source.displayTitle,
                                    size = 96.dp,
                                    isPet = displayed.suggestion.source.isPet,
                                    borderColor = MaterialTheme.colorScheme.secondary.copy(alpha = 0.6f)
                                )
                                Spacer(Modifier.height(6.dp))
                                Text(
                                    text = displayed.suggestion.source.displayTitle,
                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                    maxLines = 1
                                )
                                Text(
                                    text = "${displayed.suggestion.source.photoCount} photos",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    } else {
                        val previewItem: MediaItem
                        val targetFaceId: String
                        val cropPath: String?
                        val isPet: Boolean
                        val bL: Float
                        val bT: Float
                        val bR: Float
                        val bB: Float
                        when (displayed) {
                            is TeachAiReviewItemUi.PossibleMatch -> {
                                previewItem = displayed.item
                                targetFaceId = displayed.faceId
                                cropPath = displayed.cropPath
                                isPet = displayed.targetPerson.isPet
                                bL = displayed.bboxLeft; bT = displayed.bboxTop; bR = displayed.bboxRight; bB = displayed.bboxBottom
                            }
                            is TeachAiReviewItemUi.UncertainOutlier -> {
                                previewItem = displayed.item
                                targetFaceId = displayed.faceId
                                cropPath = displayed.cropPath
                                isPet = displayed.ownerPerson.isPet
                                bL = displayed.bboxLeft; bT = displayed.bboxTop; bR = displayed.bboxRight; bB = displayed.bboxBottom
                            }
                            is TeachAiReviewItemUi.SuspiciousUnnamed -> {
                                previewItem = displayed.item
                                targetFaceId = displayed.faceId
                                cropPath = displayed.cropPath
                                isPet = displayed.person.isPet
                                bL = displayed.bboxLeft; bT = displayed.bboxTop; bR = displayed.bboxRight; bB = displayed.bboxBottom
                            }
                            is TeachAiReviewItemUi.MergePair -> return@AnimatedContent
                        }
                        ReviewPhotoFacePreviewBox(
                            item = previewItem,
                            targetFaceId = targetFaceId,
                            targetLabel = if (isPet) "This pet" else "This face",
                            bboxLeft = bL,
                            bboxTop = bT,
                            bboxRight = bR,
                            bboxBottom = bB,
                            cropPath = cropPath,
                            isPet = isPet,
                            isUnmeteredWifi = isUnmeteredWifi,
                            accentColor = Color(0xFF3B8BFF),
                            onOpenZoom = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                showZoomInspector = true
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(275.dp)
                        )
                    }
                }

                Text(
                    text = helperText,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 10.dp)
                        .graphicsLayer { alpha = actionRowAlpha },
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Surface(
                        shape = RoundedCornerShape(18.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                            .oneUiClickable(pressedScale = 0.95f) { guardTap { onNegative(active) } }
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = if (active is TeachAiReviewItemUi.SuspiciousUnnamed) Icons.Rounded.Block else Icons.Rounded.Close,
                                contentDescription = null,
                                tint = if (active is TeachAiReviewItemUi.SuspiciousUnnamed) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = negativeLabel,
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                    Surface(
                        shape = RoundedCornerShape(18.dp),
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                            .oneUiClickable(pressedScale = 0.95f) { guardTap { onPositive(active) } }
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 10.dp),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.CheckCircle,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = positiveLabel,
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            }
        }
    }

    if (showZoomInspector && active != null && active !is TeachAiReviewItemUi.MergePair) {
        val zoomTitle = when (active) {
            is TeachAiReviewItemUi.PossibleMatch -> "Is this ${active.targetPerson.displayTitle}?"
            is TeachAiReviewItemUi.UncertainOutlier -> "Still ${active.ownerPerson.displayTitle}?"
            is TeachAiReviewItemUi.SuspiciousUnnamed -> "Is this a real person?"
            is TeachAiReviewItemUi.MergePair -> return
        }
        val zoomSub = when (active) {
            is TeachAiReviewItemUi.PossibleMatch -> "${((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)}% match"
            is TeachAiReviewItemUi.UncertainOutlier -> "${((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)}% confidence"
            is TeachAiReviewItemUi.SuspiciousUnnamed -> "Low-clarity 1-photo detection"
            is TeachAiReviewItemUi.MergePair -> return
        }
        val zoomNeg = when (active) {
            is TeachAiReviewItemUi.PossibleMatch -> "Not ${active.targetPerson.displayTitle}"
            is TeachAiReviewItemUi.UncertainOutlier -> "Not ${active.ownerPerson.displayTitle}"
            is TeachAiReviewItemUi.SuspiciousUnnamed -> "Not a face"
            is TeachAiReviewItemUi.MergePair -> return
        }
        val zoomPos = when (active) {
            is TeachAiReviewItemUi.PossibleMatch -> "Yes, it's ${active.targetPerson.displayTitle}"
            is TeachAiReviewItemUi.UncertainOutlier -> "Keep"
            is TeachAiReviewItemUi.SuspiciousUnnamed -> "Keep person"
            is TeachAiReviewItemUi.MergePair -> return
        }
        val zoomItem: MediaItem
        val zoomFaceId: String
        val zoomCrop: String?
        val zoomIsPet: Boolean
        val zbL: Float
        val zbT: Float
        val zbR: Float
        val zbB: Float
        when (active) {
            is TeachAiReviewItemUi.PossibleMatch -> {
                zoomItem = active.item
                zoomFaceId = active.faceId
                zoomCrop = active.cropPath
                zoomIsPet = active.targetPerson.isPet
                zbL = active.bboxLeft; zbT = active.bboxTop; zbR = active.bboxRight; zbB = active.bboxBottom
            }
            is TeachAiReviewItemUi.UncertainOutlier -> {
                zoomItem = active.item
                zoomFaceId = active.faceId
                zoomCrop = active.cropPath
                zoomIsPet = active.ownerPerson.isPet
                zbL = active.bboxLeft; zbT = active.bboxTop; zbR = active.bboxRight; zbB = active.bboxBottom
            }
            is TeachAiReviewItemUi.SuspiciousUnnamed -> {
                zoomItem = active.item
                zoomFaceId = active.faceId
                zoomCrop = active.cropPath
                zoomIsPet = active.person.isPet
                zbL = active.bboxLeft; zbT = active.bboxTop; zbR = active.bboxRight; zbB = active.bboxBottom
            }
            is TeachAiReviewItemUi.MergePair -> return
        }
        ReviewFaceZoomInspectorDialog(
            item = zoomItem,
            targetFaceId = zoomFaceId,
            title = zoomTitle,
            subtitle = zoomSub,
            targetLabel = if (zoomIsPet) "This pet" else "This face",
            bboxLeft = zbL,
            bboxTop = zbT,
            bboxRight = zbR,
            bboxBottom = zbB,
            cropPath = zoomCrop,
            isPet = zoomIsPet,
            isUnmeteredWifi = isUnmeteredWifi,
            accentColor = Color(0xFF3B8BFF),
            negativeLabel = zoomNeg,
            positiveLabel = zoomPos,
            onNegative = {
                showZoomInspector = false
                guardTap { onNegative(active) }
            },
            onPositive = {
                showZoomInspector = false
                guardTap { onPositive(active) }
            },
            onDismiss = { showZoomInspector = false }
        )
    }
}

@Composable
private fun CombineTargetPickerPanel(
    candidates: List<CombineCandidateUi>,
    filteredCandidates: List<CombineCandidateUi>,
    selectedTarget: CombineCandidateUi?,
    dropdownExpanded: Boolean,
    searchQuery: String,
    isPet: Boolean,
    onToggleExpanded: () -> Unit,
    onSearchQueryChange: (String) -> Unit,
    onSelectCandidate: (CombineCandidateUi) -> Unit,
    onInspectCandidate: (CombineCandidateUi) -> Unit
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        // Sleek selector header showing chosen avatar + name
        Surface(
            shape = RoundedCornerShape(18.dp),
            color = MaterialTheme.colorScheme.surfaceContainer,
            border = BorderStroke(
                width = if (dropdownExpanded) 1.2.dp else 0.75.dp,
                color = if (dropdownExpanded) MaterialTheme.colorScheme.primary.copy(alpha = 0.7f)
                else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f)
            ),
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(18.dp))
                .clickable(onClick = onToggleExpanded)
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                if (selectedTarget != null) {
                    PersonAvatar(
                        cropPath = selectedTarget.person.coverCropPath,
                        contentDescription = selectedTarget.person.displayTitle,
                        size = 34.dp,
                        isPet = selectedTarget.person.isPet
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = selectedTarget.person.displayTitle,
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = selectedTarget.subtitleHint,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                } else {
                    Text(
                        text = "Ranked highest to lowest match…",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.weight(1f)
                    )
                }
                Icon(
                    imageVector = if (dropdownExpanded) Icons.Rounded.KeyboardArrowUp else Icons.Rounded.KeyboardArrowDown,
                    contentDescription = if (dropdownExpanded) "Collapse list" else "Expand list",
                    tint = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        // Spring-animated expandable dropdown panel with search + AI-ranked avatar rows
        AnimatedVisibility(
            visible = dropdownExpanded,
            enter = expandVertically(OneUiMotion.fluidSpring()) + fadeIn(tween(200, easing = OneUiMotion.FluidEasing)),
            exit = shrinkVertically(OneUiMotion.fluidSpring()) + fadeOut(tween(150))
        ) {
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.surfaceContainerLow,
                border = BorderStroke(0.7.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (candidates.size >= 5) {
                        OutlinedTextField(
                            value = searchQuery,
                            onValueChange = onSearchQueryChange,
                            placeholder = { Text("Search name…") },
                            leadingIcon = {
                                Icon(
                                    Icons.Rounded.Search,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                            },
                            singleLine = true,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    if (filteredCandidates.isEmpty()) {
                        Text(
                            text = "No matching ${if (isPet) "pets" else "people"} found.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 12.dp)
                        )
                    } else {
                        val pickerListState = rememberLazyListState()
                        var hadCandidates by remember { mutableStateOf(candidates.isNotEmpty()) }
                        LaunchedEffect(candidates.isNotEmpty()) {
                            if (candidates.isNotEmpty() && !hadCandidates) {
                                hadCandidates = true
                                if (!pickerListState.isScrollInProgress) {
                                    pickerListState.scrollToItem(0, 0)
                                }
                            } else if (candidates.isEmpty()) {
                                hadCandidates = false
                            }
                        }
                        LaunchedEffect(searchQuery) {
                            if (!pickerListState.isScrollInProgress) {
                                pickerListState.scrollToItem(0, 0)
                            }
                        }
                        LazyColumn(
                            state = pickerListState,
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(max = 220.dp)
                        ) {
                            lazyItems(filteredCandidates, key = { "drop_${it.person.personId}" }) { cand ->
                                val candidate = cand.person
                                val isPicked = selectedTarget?.person?.personId == candidate.personId
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(14.dp))
                                        .background(
                                            if (isPicked) MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)
                                            else Color.Transparent
                                        )
                                        .oneUiClickable(pressedScale = 0.98f) {
                                            onSelectCandidate(cand)
                                        }
                                        .padding(horizontal = 8.dp, vertical = 6.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = candidate.coverCropPath,
                                        contentDescription = candidate.displayTitle,
                                        size = 42.dp,
                                        isSelected = isPicked,
                                        isFavorite = candidate.isFavorite,
                                        isPet = candidate.isPet,
                                        borderColor = if (cand.tier == FaceClusteringEngine.CombineMatchTier.STRONG) {
                                            MaterialTheme.colorScheme.primary
                                        } else null,
                                        modifier = Modifier
                                            .clip(CircleShape)
                                            .oneUiClickable(pressedScale = 0.90f) {
                                                onInspectCandidate(cand)
                                            }
                                    )
                                    Column(modifier = Modifier.weight(1f)) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                                        ) {
                                            Text(
                                                text = candidate.displayTitle,
                                                style = MaterialTheme.typography.bodyMedium.copy(
                                                    fontWeight = if (candidate.isNamed || isPicked || cand.isSuggested) FontWeight.SemiBold else FontWeight.Normal
                                                ),
                                                color = if (candidate.isNamed || isPicked || cand.isSuggested) {
                                                    MaterialTheme.colorScheme.onSurface
                                                } else {
                                                    MaterialTheme.colorScheme.onSurfaceVariant
                                                },
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                                modifier = Modifier.weight(1f, fill = false)
                                            )
                                            if (cand.tier == FaceClusteringEngine.CombineMatchTier.STRONG) {
                                                Surface(
                                                    shape = RoundedCornerShape(999.dp),
                                                    color = MaterialTheme.colorScheme.primary
                                                ) {
                                                    Text(
                                                        text = if (cand.similarityPercent >= 20) "${cand.similarityPercent}%" else "Best",
                                                        fontSize = 9.5.sp,
                                                        fontWeight = FontWeight.Bold,
                                                        color = MaterialTheme.colorScheme.onPrimary,
                                                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 1.dp)
                                                    )
                                                }
                                            } else if (cand.tier == FaceClusteringEngine.CombineMatchTier.LIKELY) {
                                                Surface(
                                                    shape = RoundedCornerShape(999.dp),
                                                    color = MaterialTheme.colorScheme.primaryContainer
                                                ) {
                                                    Text(
                                                        text = if (cand.similarityPercent >= 20) "${cand.similarityPercent}%" else "Likely",
                                                        fontSize = 9.5.sp,
                                                        fontWeight = FontWeight.SemiBold,
                                                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                                                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 1.dp)
                                                    )
                                                }
                                            } else if (!cand.sharesPhoto && cand.similarityPercent >= 18) {
                                                Text(
                                                    text = "${cand.similarityPercent}%",
                                                    fontSize = 10.sp,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                                )
                                            }
                                        }
                                        Text(
                                            text = cand.subtitleHint,
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    IconButton(
                                        onClick = { onInspectCandidate(cand) },
                                        modifier = Modifier.size(30.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Rounded.ZoomIn,
                                            contentDescription = "Inspect photos",
                                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                            modifier = Modifier.size(17.dp)
                                        )
                                    }
                                    if (isPicked) {
                                        Icon(
                                            imageVector = Icons.Rounded.Check,
                                            contentDescription = "Selected",
                                            tint = MaterialTheme.colorScheme.primary,
                                            modifier = Modifier.size(18.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
