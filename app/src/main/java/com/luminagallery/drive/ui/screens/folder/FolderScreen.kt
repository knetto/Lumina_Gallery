package com.luminagallery.drive.ui.screens.folder

import com.luminagallery.drive.ui.components.revealItemForReturnMorph
import android.app.Activity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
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
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyGridState
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.DriveFileMove
import androidx.compose.material.icons.automirrored.rounded.Sort
import androidx.compose.material.icons.outlined.FilterAlt
import androidx.compose.material.icons.rounded.CalendarMonth
import androidx.compose.material.icons.rounded.ChevronLeft
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DriveFileMove
import androidx.compose.material.icons.rounded.Folder
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.MoveUp
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.SelectAll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import coil3.request.allowRgb565
import coil3.request.crossfade
import coil3.size.Precision
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.repository.LocalFileOperationsManager
import com.luminagallery.drive.data.repository.LocalThumbnailRequest
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.AlbumMediaFilter
import com.luminagallery.drive.domain.model.AlbumMediaGroupBy
import com.luminagallery.drive.domain.model.AlbumMediaSort
import com.luminagallery.drive.domain.model.BreadcrumbItem
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.FolderViewMode
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.SidebarAlbumNode
import com.luminagallery.drive.domain.model.StoryCategory
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import com.luminagallery.drive.ui.components.AlbumOperationRequest
import com.luminagallery.drive.ui.components.AlbumOperationsHost
import com.luminagallery.drive.ui.components.AlbumCoverMorphInfo
import com.luminagallery.drive.ui.components.AlbumQuickActionsSheet
import com.luminagallery.drive.ui.components.LocalAlbumTransitionOrigin
import com.luminagallery.drive.ui.components.BiometricLockHelper
import com.luminagallery.drive.ui.components.CollageMorphMath
import com.luminagallery.drive.ui.components.CollagePdfBottomSheet
import com.luminagallery.drive.ui.components.CollectionCoverArtwork
import com.luminagallery.drive.ui.components.ExifMetadataBottomSheet
import com.luminagallery.drive.ui.components.FastScrollThumb
import com.luminagallery.drive.ui.components.FolderCard
import com.luminagallery.drive.ui.components.FolderCoverArtwork
import com.luminagallery.drive.ui.components.FormatUtils
import com.luminagallery.drive.ui.components.HyperOsTrashConfirmSheet
import com.luminagallery.drive.ui.components.LuminaSnackbarHost
import com.luminagallery.drive.ui.components.MediaGridItem
import com.luminagallery.drive.ui.components.MediaGridShimmer
import com.luminagallery.drive.ui.components.SYSTEM_EDGE_BACK_GUARD_DP
import com.luminagallery.drive.ui.components.isInSystemEdgeBackZone
import com.luminagallery.drive.ui.components.MoveCopyToAlbumSheet
import com.luminagallery.drive.ui.components.VisualMoveToCollectionSheet
import com.luminagallery.drive.ui.components.MultiSelectActionBar
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.local.HiddenLockedFolderManager
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.PinchZoomGridContainer
import com.luminagallery.drive.ui.components.SecureWindowEffect
import com.luminagallery.drive.ui.components.TrashConfirmMode
import com.luminagallery.drive.ui.components.luminaStaggeredReveal
import com.luminagallery.drive.ui.components.oneUiClickable
import com.luminagallery.drive.ui.components.rememberLuminaStaggerState
import com.luminagallery.drive.ui.components.photoGridDragSelect
import com.luminagallery.drive.ui.components.prefetchAlbumThumbnails
import com.luminagallery.drive.ui.screens.stories.StorySlideshowDialog
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private val SidebarEasing = OneUiMotion.FluidEasing

internal fun resolveFolderPhotoColumns(gridColumns: Int): Int = gridColumns.coerceIn(1, 6)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FolderScreen(
    viewModel: FolderViewModel,
    lastViewedItemId: String?,
    onConsumedLastViewedItemId: () -> Unit,
    onNavigateBack: () -> Unit,
    onNavigateHome: () -> Unit,
    onOpenSubfolder: (folderId: String, folderName: String) -> Unit,
    onOpenBreadcrumb: (folderId: String, folderName: String) -> Unit,
    onOpenViewer: (
        folderId: String,
        itemId: String,
        isFlattened: Boolean,
        filter: AlbumMediaFilter,
        sort: AlbumMediaSort
    ) -> Unit,
    onOpenSearch: () -> Unit,
    onOpenCompare: (List<String>) -> Unit = {}
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val appContainer = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val originTracker = LocalAlbumTransitionOrigin.current
    val openOrigin = remember(uiState.folderId) {
        originTracker.originFor(uiState.folderId)
    }
    val collageHeroSubfolderIds = remember(uiState.folderId) {
        val previews = (originTracker.albumCoverFor(uiState.folderId) as? AlbumCoverMorphInfo.Collage)
            ?.previews
            .orEmpty()
        val ids = previews.mapNotNull { it.sourceAlbumId }.take(4)
        if (previews.size in 2..4 && ids.size == previews.size && ids.toSet().size == ids.size) {
            ids.toSet()
        } else {
            emptySet()
        }
    }
    val usePerTileCollageOpen = remember(openOrigin, collageHeroSubfolderIds) {
        collageHeroSubfolderIds.isNotEmpty() &&
            CollageMorphMath.isPerTileCollageWithinReach(openOrigin.pivotFractionX, openOrigin.pivotFractionY)
    }
    val expandingHeroSubfolderIds = remember(usePerTileCollageOpen, collageHeroSubfolderIds) {
        if (usePerTileCollageOpen) collageHeroSubfolderIds else emptySet()
    }
    val useContainerOpenSubfolderStagger = !usePerTileCollageOpen && uiState.subfolders.isNotEmpty()
    val subfolderStaggerState = rememberLuminaStaggerState(uiState.folderId, windowMs = 560L)
    val leftoverSubfolderWaveById = remember(
        uiState.subfolders,
        expandingHeroSubfolderIds,
        useContainerOpenSubfolderStagger,
        uiState.albumGridColumns,
        openOrigin
    ) {
        if (uiState.subfolders.isEmpty()) {
            emptyMap()
        } else if (useContainerOpenSubfolderStagger) {
            val cols = uiState.albumGridColumns.coerceIn(2, 5)
            val allIndices = uiState.subfolders.indices.toList()
            val wavesByIdx = com.luminagallery.drive.domain.model.AlbumCoverGridMath.computeContainerOpenWaves(
                itemGridIndices = allIndices,
                columns = cols,
                originX = openOrigin.pivotFractionX,
                originY = openOrigin.pivotFractionY
            )
            buildMap(allIndices.size) {
                for (gridIdx in allIndices) {
                    val sub = uiState.subfolders[gridIdx]
                    val slide = com.luminagallery.drive.domain.model.AlbumCoverGridMath.computeContainerOpenSlideDp(
                        gridIndex = gridIdx,
                        columns = cols,
                        originX = openOrigin.pivotFractionX,
                        originY = openOrigin.pivotFractionY,
                        maxSlideDp = 16f
                    )
                    put(sub.id, (wavesByIdx[gridIdx] ?: 0) to slide)
                }
            }
        } else if (expandingHeroSubfolderIds.isEmpty()) {
            emptyMap()
        } else {
            val cols = uiState.albumGridColumns.coerceIn(2, 5)
            val leftoverIndices = uiState.subfolders.indices.filter { uiState.subfolders[it].id !in expandingHeroSubfolderIds }
            val wavesByIdx = com.luminagallery.drive.domain.model.AlbumCoverGridMath.computeOriginAwareLeftoverWaves(
                leftoverGridIndices = leftoverIndices,
                columns = cols,
                totalItems = uiState.subfolders.size,
                originX = openOrigin.pivotFractionX,
                originY = openOrigin.pivotFractionY
            )
            buildMap(leftoverIndices.size) {
                for (gridIdx in leftoverIndices) {
                    val sub = uiState.subfolders[gridIdx]
                    val slide = com.luminagallery.drive.domain.model.AlbumCoverGridMath.computeOriginAwareSlideDp(
                        gridIndex = gridIdx,
                        columns = cols,
                        totalItems = uiState.subfolders.size,
                        originX = openOrigin.pivotFractionX,
                        originY = openOrigin.pivotFractionY,
                        maxSlideDp = 6f
                    )
                    put(sub.id, (wavesByIdx[gridIdx] ?: 0) to slide)
                }
            }
        }
    }
    val gridStatesByFolder = remember { mutableMapOf<String, LazyGridState>() }
    val snackbarHostState = remember { SnackbarHostState() }

    val offlineIds by appContainer.offlineMediaManager.offlineItemIdsFlow
        .collectAsStateWithLifecycle(initialValue = emptySet())
    val customCovers by appContainer.galleryExtrasRepository.customAlbumCoversFlow
        .collectAsStateWithLifecycle(initialValue = emptyMap())
    val hiddenAlbumIds by appContainer.galleryExtrasRepository.hiddenAlbumIdsFlow
        .collectAsStateWithLifecycle(initialValue = appContainer.galleryExtrasRepository.latestHiddenAlbumIds)
    val allCollections by appContainer.albumOrganizationRepository.observeAllCollections()
        .collectAsStateWithLifecycle(initialValue = emptyList())

    var quickActionsTarget by remember { mutableStateOf<AlbumGridItem?>(null) }
    var activeAlbumOperation by remember { mutableStateOf<AlbumOperationRequest?>(null) }
    var pendingRenameCollection by remember { mutableStateOf<Pair<String, String>?>(null) }
    var pendingMoveToCollectionItem by remember { mutableStateOf<AlbumGridItem?>(null) }
    var pendingUnpinDriveFolder by remember { mutableStateOf<DriveFolder?>(null) }

    var showOverflowMenu by remember { mutableStateOf(false) }
    var showFilterDialog by remember { mutableStateOf(false) }
    var showGroupByDialog by remember { mutableStateOf(false) }
    var showSortDialog by remember { mutableStateOf(false) }
    var showSlideshow by remember { mutableStateOf(false) }
    var showMoveCopySheet by remember { mutableStateOf(false) }
    var moveSheetInitialMoveMode by remember { mutableStateOf(false) }
    var moveSheetOverrideItems by remember { mutableStateOf<List<MediaItem>?>(null) }
    var showCollagePdfSheet by remember { mutableStateOf(false) }
    var showTrashConfirmLocal by remember { mutableStateOf(false) }
    var showRenameAlbumDialog by remember { mutableStateOf(false) }
    var pendingAlbumRenameName by remember { mutableStateOf<String?>(null) }
    var showAllFilesAccessLockDialog by remember { mutableStateOf(false) }
    var pendingAllFilesAction by remember { mutableStateOf<String?>(null) }

    // State for dragging local photos/videos out to the parent folder ("moeder folder") or sidebar albums
    val density = LocalDensity.current
    var activePhotoDrag by remember { mutableStateOf<ActivePhotoDragState?>(null) }
    var pendingDragMove by remember { mutableStateOf<PendingPhotoMoveRequest?>(null) }
    var rootBoxOriginInRoot by remember { mutableStateOf(Offset.Zero) }
    var gridOriginInRoot by remember { mutableStateOf(Offset.Zero) }
    val topDropZoneRects = remember { mutableStateMapOf<String, Rect>() }
    val sidebarAlbumDropTargets = remember { mutableStateMapOf<String, SidebarDropTarget>() }
    val sidebarCollapsedGroupRects = remember { mutableStateMapOf<String, Rect>() }
    var hoveredPhotoDropTargetKey by remember { mutableStateOf<String?>(null) }
    var hoveredCollapsedGroupId by remember { mutableStateOf<String?>(null) }
    var springLoadedNavNonce by remember { mutableStateOf(0L) }
    var springLoadedNavEvent by remember { mutableStateOf<Pair<Long, String>?>(null) }

    fun executeLocalPhotoMoveNow(
        items: List<MediaItem>,
        targetName: String,
        useDcimParent: Boolean,
        targetRelPath: String?
    ) {
        scope.launch {
            appContainer.localFileOperationsManager.moveLocalItemsToAlbum(
                items = items,
                albumFolderName = targetName,
                useDcimParent = useDcimParent,
                targetRelativePath = targetRelPath
            ).onSuccess { count ->
                appContainer.localMediaRepository.notifyPermissionChanged()
                viewModel.clearSelection()
                viewModel.showMessage(
                    if (count == 1) "Moved 1 item to $targetName" else "Moved $count items to $targetName"
                )
            }.onFailure { err ->
                viewModel.showMessage(err.localizedMessage ?: "Failed to move item(s)")
            }
        }
    }

    val photoMovePermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        val pending = pendingDragMove
        pendingDragMove = null
        if (result.resultCode == Activity.RESULT_OK && pending != null) {
            executeLocalPhotoMoveNow(
                items = pending.items,
                targetName = pending.targetName,
                useDcimParent = pending.useDcimParent,
                targetRelPath = pending.targetRelativePath
            )
        } else {
            viewModel.showMessage("Move cancelled")
        }
    }

    fun startLocalPhotoMove(
        items: List<MediaItem>,
        targetName: String,
        useDcimParent: Boolean,
        targetRelPath: String?
    ) {
        val movable = items.filter { it.isLocal && !HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri) }
        if (movable.isEmpty()) {
            viewModel.showMessage("Unlock private album first to move items")
            return
        }
        val sender = appContainer.localFileOperationsManager.buildWritePermissionSender(movable)
        if (sender != null) {
            pendingDragMove = PendingPhotoMoveRequest(
                items = movable,
                targetName = targetName,
                useDcimParent = useDcimParent,
                targetRelativePath = targetRelPath
            )
            photoMovePermissionLauncher.launch(IntentSenderRequest.Builder(sender).build())
        } else {
            executeLocalPhotoMoveNow(movable, targetName, useDcimParent, targetRelPath)
        }
    }

    val allFilesAccessLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartActivityForResult()
    ) {
        val action = pendingAllFilesAction
        pendingAllFilesAction = null
        val granted = appContainer.hiddenLockedFolderManager.hasAllFilesAccess()
        when (action) {
            "lock" -> {
                if (granted) {
                    viewModel.lockCurrentAlbum(hideOnDisk = true, onLocked = onNavigateBack)
                } else {
                    viewModel.showMessage("All files access not granted — album was not hidden")
                }
            }
            "unlock" -> {
                if (granted) {
                    viewModel.unlockCurrentAlbum()
                } else {
                    viewModel.showMessage("Grant All files access to restore this hidden folder")
                }
            }
        }
    }

    SecureWindowEffect(enabled = uiState.isProtectedPrivateAlbum)

    fun executeAlbumRename(targetName: String) {
        val itemsToRename = uiState.unfilteredMediaItems.ifEmpty { uiState.mediaItems }
        scope.launch {
            appContainer.localFileOperationsManager.renameLocalAlbum(itemsToRename, targetName)
                .onSuccess { cleanName ->
                    appContainer.localMediaRepository.notifyPermissionChanged()
                    viewModel.onLocalAlbumRenamed(cleanName)
                }
                .onFailure { err ->
                    viewModel.showMessage(err.localizedMessage ?: "Unable to rename album")
                }
        }
    }

    val renameAlbumPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        val target = pendingAlbumRenameName
        pendingAlbumRenameName = null
        if (result.resultCode == Activity.RESULT_OK && !target.isNullOrBlank()) {
            executeAlbumRename(target)
        } else {
            viewModel.showMessage("Rename cancelled")
        }
    }

    BackHandler(enabled = uiState.isSelectionMode) {
        viewModel.clearSelection()
    }

    val trashLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        viewModel.onTrashCompleted(result.resultCode == Activity.RESULT_OK)
    }

    LaunchedEffect(uiState.pendingTrashIntentSender) {
        val sender = uiState.pendingTrashIntentSender ?: return@LaunchedEffect
        trashLauncher.launch(IntentSenderRequest.Builder(sender).build())
    }

    val returnMorphMarginPx = with(LocalDensity.current) { 12.dp.roundToPx() }
    LaunchedEffect(lastViewedItemId, uiState.gridEntries, uiState.folderId) {
        val targetId = lastViewedItemId ?: return@LaunchedEffect
        val activeGridState = gridStatesByFolder[uiState.folderId] ?: return@LaunchedEffect
        val targetIndex = uiState.gridEntries.indexOfFirst { entry ->
            entry is FolderGridEntry.MediaCell && entry.item.id == targetId
        }
        if (targetIndex >= 0) {
            // Content-aware return: preserve the scroll position unless the photo you ended on is
            // clipped / off-screen, then reveal it so the close morph lands right on its tile.
            activeGridState.revealItemForReturnMorph(targetIndex, returnMorphMarginPx)
            onConsumedLastViewedItemId()
        }
    }

    LaunchedEffect(uiState.pendingShareUris) {
        val uris = uiState.pendingShareUris ?: return@LaunchedEffect
        FormatUtils.launchShareSheet(context, uris)
        viewModel.consumePendingShare()
    }

    LaunchedEffect(uiState.snackbarMessage) {
        val msg = uiState.snackbarMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.clearSnackbar()
    }

    val mediaBreakdownSubtitle = remember(uiState.mediaItems, uiState.subfolders.size, uiState.viewMode) {
        FormatUtils.formatMediaBreakdown(
            items = uiState.mediaItems,
            subfolderCount = if (uiState.viewMode == FolderViewMode.HIERARCHY) uiState.subfolders.size else 0
        )
    }

    val hasSidebarContent = uiState.sidebarNodes.isNotEmpty()
    val sidebarAlbumOrder = remember(uiState.sidebarNodes) {
        flattenSidebarAlbumOrder(uiState.sidebarNodes)
    }
    // Just like Samsung Gallery: while browsing a folder-of-folders (nested container albums)
    // with no direct photos, show a full-width album grid without the left sidebar!
    val isFolderContainerOnly = uiState.viewMode == FolderViewMode.HIERARCHY &&
        uiState.subfolders.isNotEmpty() &&
        uiState.mediaItems.isEmpty()
    val canHaveSidebar = hasSidebarContent && !isFolderContainerOnly
    val effectiveShowSidebar = uiState.showSidebar && canHaveSidebar
    val effectiveColumns = resolveFolderPhotoColumns(uiState.gridColumns)

    val sidebarMaxWidthDp = 94.dp
    val sidebarMaxWidthPx = with(density) { sidebarMaxWidthDp.toPx() }
    val sidebarFraction = remember {
        Animatable(if (effectiveShowSidebar) 1f else 0f)
    }
    var sidebarAutoOpenedByDrag by remember { mutableStateOf(false) }
    var previousShowSidebarPref by remember { mutableStateOf(uiState.showSidebar) }

    LaunchedEffect(effectiveShowSidebar, uiState.showSidebar) {
        val target = if (effectiveShowSidebar) 1f else 0f
        if (uiState.showSidebar == previousShowSidebarPref) {
            // Initial load / container state settlement — snap cleanly so the sidebar never slides in on open!
            sidebarFraction.snapTo(target)
        } else {
            previousShowSidebarPref = uiState.showSidebar
            sidebarFraction.animateTo(
                targetValue = target,
                animationSpec = spring(
                    dampingRatio = Spring.DampingRatioNoBouncy,
                    stiffness = 430f
                )
            )
        }
    }

    // Spring-loaded folder drill-in / step-up when hovering dragged photo(s) over a sidebar folder or Back pill
    LaunchedEffect(hoveredCollapsedGroupId, activePhotoDrag != null) {
        val groupId = hoveredCollapsedGroupId
        if (groupId != null && activePhotoDrag != null) {
            delay(420L)
            springLoadedNavNonce += 1L
            springLoadedNavEvent = springLoadedNavNonce to groupId
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        }
    }

    // Resolve parent ("moeder") storage folder for local albums (e.g. DCIM/Vakantie/Dag1 -> DCIM/Vakantie)
    val parentLocalFolder = remember(uiState.isLocalAlbum, uiState.unfilteredMediaItems, uiState.mediaItems) {
        if (!uiState.isLocalAlbum) null
        else {
            val sample = uiState.unfilteredMediaItems.firstOrNull() ?: uiState.mediaItems.firstOrNull()
            LocalFileOperationsManager.resolveParentLocalFolder(sample?.storagePath)
        }
    }
    val canDragMovePhotos = uiState.isLocalAlbum && !uiState.isLockedAlbum && uiState.mediaItems.isNotEmpty()
    val latestFolderId by rememberUpdatedState(uiState.folderId)
    val latestCanHaveSidebar by rememberUpdatedState(canHaveSidebar)
    val latestEffectiveShowSidebar by rememberUpdatedState(effectiveShowSidebar)
    val latestIsPhotoDragActive by rememberUpdatedState(activePhotoDrag != null)
    val latestParentLocalFolder by rememberUpdatedState(parentLocalFolder)
    val latestSidebarWidthPx by rememberUpdatedState(sidebarMaxWidthPx)

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { LuminaSnackbarHost(snackbarHostState) },
        topBar = {
            Column {
                TopAppBar(
                    title = {
                        AnimatedContent(
                            targetState = uiState.folderId to uiState.folderName,
                            transitionSpec = {
                                val fromIdx = sidebarAlbumOrder.indexOf(initialState.first)
                                val toIdx = sidebarAlbumOrder.indexOf(targetState.first)
                                val dir = if (fromIdx >= 0 && toIdx >= 0 && toIdx < fromIdx) -1 else 1
                                (slideInVertically(tween(260, easing = OneUiMotion.FluidEasing)) { dir * 18 } +
                                    fadeIn(tween(200, easing = OneUiMotion.FluidEasing)))
                                    .togetherWith(
                                        slideOutVertically(tween(170, easing = OneUiMotion.FluidEasing)) { -dir * 14 } +
                                            fadeOut(tween(130))
                                    )
                            },
                            label = "folderTitleTransition"
                        ) { (_, titleText) ->
                            Column {
                                Text(
                                    text = titleText,
                                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = mediaBreakdownSubtitle,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    },
                    navigationIcon = {
                        Box(
                            modifier = Modifier
                                .padding(start = 8.dp)
                                .size(38.dp)
                                .oneUiClickable(pressedScale = 0.88f, hoveredScale = 1.06f, onClick = onNavigateBack)
                                .clip(CircleShape)
                                .background(MaterialTheme.colorScheme.onSurface.copy(alpha = 0.08f)),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                contentDescription = "Back",
                                modifier = Modifier.size(20.dp)
                            )
                        }
                    },
                    actions = {
                        if (uiState.isSelectionMode) {
                            IconButton(onClick = viewModel::selectAllVisible) {
                                Icon(
                                    imageVector = Icons.Rounded.SelectAll,
                                    contentDescription = "Select all"
                                )
                            }
                        } else {
                            IconButton(onClick = onOpenSearch) {
                                Icon(
                                    imageVector = Icons.Rounded.Search,
                                    contentDescription = "Search"
                                )
                            }
                            Box {
                                IconButton(onClick = { showOverflowMenu = true }) {
                                    Icon(
                                        imageVector = Icons.Rounded.MoreVert,
                                        contentDescription = "More options"
                                    )
                                }
                                DropdownMenu(
                                    expanded = showOverflowMenu,
                                    onDismissRequest = { showOverflowMenu = false },
                                    shape = RoundedCornerShape(22.dp),
                                    containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
                                ) {
                                    DropdownMenuItem(
                                        text = { Text("Select") },
                                        onClick = {
                                            showOverflowMenu = false
                                            viewModel.enterSelectionMode()
                                        }
                                    )
                                    DropdownMenuItem(
                                        text = {
                                            val suffix = if (uiState.mediaFilter != AlbumMediaFilter.ALL) {
                                                " (${uiState.mediaFilter.label})"
                                            } else ""
                                            Text("Filter$suffix")
                                        },
                                        onClick = {
                                            showOverflowMenu = false
                                            showFilterDialog = true
                                        }
                                    )
                                    DropdownMenuItem(
                                        text = { Text("Group by") },
                                        onClick = {
                                            showOverflowMenu = false
                                            showGroupByDialog = true
                                        }
                                    )
                                    DropdownMenuItem(
                                        text = { Text("Sort") },
                                        onClick = {
                                            showOverflowMenu = false
                                            showSortDialog = true
                                        }
                                    )
                                    if (uiState.mediaItems.isNotEmpty()) {
                                        DropdownMenuItem(
                                            text = { Text("Start slideshow") },
                                            onClick = {
                                                showOverflowMenu = false
                                                showSlideshow = true
                                            }
                                        )
                                    }
                                    if (hasSidebarContent && !isFolderContainerOnly) {
                                        DropdownMenuItem(
                                            text = {
                                                Text(if (uiState.showSidebar) "Hide album sidebar" else "Show album sidebar")
                                            },
                                            onClick = {
                                                showOverflowMenu = false
                                                viewModel.toggleSidebar()
                                            }
                                        )
                                    }
                                    if (!uiState.isLocalAlbum) {
                                        val isFlattened = uiState.viewMode == FolderViewMode.FLATTENED
                                        DropdownMenuItem(
                                            text = {
                                                Text(if (isFlattened) "Show folder tree" else "Flatten all nested media")
                                            },
                                            onClick = {
                                                showOverflowMenu = false
                                                viewModel.setViewMode(
                                                    if (isFlattened) FolderViewMode.HIERARCHY
                                                    else FolderViewMode.FLATTENED
                                                )
                                            }
                                        )
                                        if (uiState.mediaItems.isNotEmpty()) {
                                            val allOffline = uiState.mediaItems.all { it.id in offlineIds }
                                            DropdownMenuItem(
                                                text = {
                                                    Text(if (allOffline) "Remove offline copies" else "Keep album offline")
                                                },
                                                onClick = {
                                                    showOverflowMenu = false
                                                    val targetFolderId = uiState.folderId
                                                    val targetItems = uiState.mediaItems
                                                    scope.launch {
                                                        if (allOffline) {
                                                            appContainer.offlineMediaManager.unpinFolderOffline(targetFolderId)
                                                            viewModel.showMessage("Removed offline copies for ${uiState.folderName}")
                                                        } else {
                                                            viewModel.showMessage("Downloading ${targetItems.size} items for offline viewing…")
                                                            val res = appContainer.offlineMediaManager.pinFolderOffline(
                                                                folderId = targetFolderId,
                                                                items = targetItems
                                                            )
                                                            res.onSuccess { count ->
                                                                viewModel.showMessage("Pinned $count item${if (count == 1) "" else "s"} offline")
                                                            }.onFailure { err ->
                                                                viewModel.showMessage(err.localizedMessage ?: "Offline download failed")
                                                            }
                                                        }
                                                    }
                                                }
                                            )
                                        }
                                    }
                                    if (uiState.isLocalAlbum && !uiState.isLockedAlbum && uiState.mediaItems.isNotEmpty()) {
                                        DropdownMenuItem(
                                            text = { Text("Rename album") },
                                            onClick = {
                                                showOverflowMenu = false
                                                showRenameAlbumDialog = true
                                            }
                                        )
                                    }
                                    DropdownMenuItem(
                                        text = { Text(if (uiState.isLockedAlbum) "Unlock" else "Lock") },
                                        onClick = {
                                            showOverflowMenu = false
                                            val wantLock = !uiState.isLockedAlbum
                                            val albumTitle = uiState.folderName
                                            val isLocal = uiState.isLocalAlbum
                                            val folderId = uiState.folderId
                                            BiometricLockHelper.authenticate(
                                                context = context,
                                                title = if (wantLock) "Lock album" else "Unlock album",
                                                subtitle = if (wantLock) {
                                                    "Verify your identity to lock \"$albumTitle\""
                                                } else {
                                                    "Verify your identity to unlock \"$albumTitle\""
                                                },
                                                onSuccess = {
                                                    if (wantLock) {
                                                        if (!isLocal || appContainer.hiddenLockedFolderManager.hasAllFilesAccess()) {
                                                            viewModel.lockCurrentAlbum(
                                                                hideOnDisk = isLocal,
                                                                onLocked = onNavigateBack
                                                            )
                                                        } else {
                                                            showAllFilesAccessLockDialog = true
                                                        }
                                                    } else {
                                                        scope.launch {
                                                            val entity = appContainer.galleryExtrasRepository.getLockedAlbum(folderId)
                                                            if (entity?.isHiddenOnDisk == true &&
                                                                !appContainer.hiddenLockedFolderManager.hasAllFilesAccess()
                                                            ) {
                                                                pendingAllFilesAction = "unlock"
                                                                allFilesAccessLauncher.launch(
                                                                    appContainer.hiddenLockedFolderManager.buildAllFilesAccessIntent()
                                                                )
                                                            } else {
                                                                viewModel.unlockCurrentAlbum()
                                                            }
                                                        }
                                                    }
                                                },
                                                onFailure = { err -> viewModel.showMessage(err) }
                                            )
                                        }
                                    )
                                    if (uiState.folderId in customCovers) {
                                        DropdownMenuItem(
                                            text = { Text("Reset album cover") },
                                            onClick = {
                                                showOverflowMenu = false
                                                val targetFolderId = uiState.folderId
                                                scope.launch {
                                                    appContainer.galleryExtrasRepository.clearCustomAlbumCover(targetFolderId)
                                                    viewModel.showMessage("Album cover reset to default")
                                                }
                                            }
                                        )
                                    }
                                }
                            }
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.background
                    )
                )

                if (!uiState.isLocalAlbum && uiState.breadcrumbs.size > 1) {
                    BreadcrumbBar(
                        breadcrumbs = uiState.breadcrumbs,
                        onHomeClick = onNavigateHome,
                        onBreadcrumbClick = { crumb ->
                            if (crumb.id != uiState.folderId) {
                                onOpenBreadcrumb(crumb.id, crumb.name)
                            }
                        }
                    )
                }
            }
        }
    ) { innerPadding ->
        val edgeRevealThresholdPx = with(density) { 54.dp.toPx() }
        val topDropZoneOtherKey = "__photo_drop_other__"
        val topDropZoneParentKey = "__photo_drop_parent__"

        fun updatePhotoDragHover(localGridOffset: Offset) {
            val pointerInRoot = gridOriginInRoot + localGridOffset
            val pointerInBox = pointerInRoot - rootBoxOriginInRoot
            activePhotoDrag = activePhotoDrag?.copy(pointerInBox = pointerInBox)

            // Auto-reveal sidebar if hidden and dragging near the left edge
            if (canHaveSidebar && !effectiveShowSidebar && pointerInBox.x <= edgeRevealThresholdPx && !sidebarAutoOpenedByDrag) {
                sidebarAutoOpenedByDrag = true
                scope.launch {
                    sidebarFraction.animateTo(
                        1f,
                        spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 430f)
                    )
                }
            }

            // 1. Check top parent/other drop zones first
            val hitTopKey = topDropZoneRects.entries.firstOrNull { (_, rect) ->
                rect.contains(pointerInRoot)
            }?.key
            if (hitTopKey != null) {
                hoveredCollapsedGroupId = null
                if (hoveredPhotoDropTargetKey != hitTopKey) {
                    hoveredPhotoDropTargetKey = hitTopKey
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                return
            }

            // 2. Check local album targets in the sidebar rail (only when sidebar is visible)
            val sidebarVisibleForDrop = sidebarFraction.value > 0.35f
            val hitSidebarKey = if (sidebarVisibleForDrop) {
                sidebarAlbumDropTargets.entries.firstOrNull { (id, target) ->
                    id != latestFolderId && target.boundsInRoot.contains(pointerInRoot)
                }?.key
            } else {
                null
            }
            if (hitSidebarKey != null) {
                hoveredCollapsedGroupId = null
                if (hoveredPhotoDropTargetKey != hitSidebarKey) {
                    hoveredPhotoDropTargetKey = hitSidebarKey
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                return
            }

            // 3. Check collapsed sidebar groups for spring-loaded auto-expand
            hoveredPhotoDropTargetKey = null
            val hitGroupId = if (sidebarVisibleForDrop) {
                sidebarCollapsedGroupRects.entries.firstOrNull { (_, rect) ->
                    rect.contains(pointerInRoot)
                }?.key
            } else {
                null
            }
            hoveredCollapsedGroupId = hitGroupId
        }

        fun finishPhotoDrag(cancelled: Boolean) {
            val drag = activePhotoDrag
            val targetKey = hoveredPhotoDropTargetKey
            val wasAutoOpened = sidebarAutoOpenedByDrag

            activePhotoDrag = null
            hoveredPhotoDropTargetKey = null
            hoveredCollapsedGroupId = null
            springLoadedNavEvent = null
            sidebarAutoOpenedByDrag = false

            if (wasAutoOpened && !effectiveShowSidebar) {
                scope.launch {
                    sidebarFraction.animateTo(
                        0f,
                        spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 430f)
                    )
                }
            }

            if (cancelled || drag == null || targetKey == null) return
            val itemsToMove = uiState.mediaItems.filter { it.id in drag.draggedIds }
            if (itemsToMove.isEmpty()) return

            when (targetKey) {
                topDropZoneParentKey -> {
                    val parent = latestParentLocalFolder
                    if (parent != null) {
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        startLocalPhotoMove(
                            items = itemsToMove,
                            targetName = parent.displayName,
                            useDcimParent = parent.useDcimParent,
                            targetRelPath = parent.relativePath
                        )
                    }
                }
                topDropZoneOtherKey -> {
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    moveSheetOverrideItems = itemsToMove
                    moveSheetInitialMoveMode = true
                    showMoveCopySheet = true
                }
                else -> {
                    val dest = sidebarAlbumDropTargets[targetKey]?.folder ?: return
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    val inDcim = dest.relativePath?.startsWith("DCIM", ignoreCase = true) == true
                    val exactPath = dest.relativePath?.takeIf { it.isNotBlank() }
                    startLocalPhotoMove(
                        items = itemsToMove,
                        targetName = dest.name,
                        useDcimParent = inDcim,
                        targetRelPath = exactPath
                    )
                }
            }
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .onGloballyPositioned { coords ->
                    rootBoxOriginInRoot = coords.positionInRoot()
                }
                // Samsung One UI horizontal swipe left/right anywhere in an album to hide/show the album sidebar!
                .pointerInput(Unit) {
                    val touchSlop = viewConfiguration.touchSlop
                    val edgeGuardPx = SYSTEM_EDGE_BACK_GUARD_DP.dp.toPx()
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Main)
                        if (!latestCanHaveSidebar || latestIsPhotoDragActive) return@awaitEachGesture
                        // Never steal Android's side-edge `<` back arrow swipe!
                        if (isInSystemEdgeBackZone(down.position.x, size.width.toFloat(), edgeGuardPx)) {
                            return@awaitEachGesture
                        }
                        val startFraction = sidebarFraction.value
                        var totalDx = 0f
                        var totalDy = 0f
                        var horizontalLocked = false
                        var aborted = false
                        val velocityTracker = VelocityTracker()
                        velocityTracker.addPosition(down.uptimeMillis, down.position)

                        do {
                            val event = awaitPointerEvent(pass = PointerEventPass.Main)
                            val pressedCount = event.changes.count { it.pressed }
                            if (pressedCount >= 2 || latestIsPhotoDragActive) {
                                aborted = true
                                break
                            }
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) break
                            if (change.isConsumed) {
                                // A child gesture (e.g., drag-select, move-drag, or horizontal chip row) claimed this drag
                                aborted = true
                                break
                            }
                            val delta = change.position - change.previousPosition
                            totalDx += delta.x
                            totalDy += delta.y
                            velocityTracker.addPosition(change.uptimeMillis, change.position)

                            if (!horizontalLocked) {
                                val absX = abs(totalDx)
                                val absY = abs(totalDy)
                                if (absY > touchSlop * 1.15f && absY > absX) {
                                    // Vertical scroll won — step aside cleanly
                                    aborted = true
                                    break
                                }
                                if (absX > touchSlop * 1.3f && absX > absY * 1.45f) {
                                    // Lock only when swiping in a valid reveal/hide direction
                                    val swipingToHide = startFraction > 0.5f && totalDx < 0f
                                    val swipingToShow = startFraction <= 0.5f && totalDx > 0f
                                    if (swipingToHide || swipingToShow) {
                                        horizontalLocked = true
                                    } else {
                                        aborted = true
                                        break
                                    }
                                }
                            }
                            if (horizontalLocked) {
                                change.consume()
                                val targetFrac = (startFraction + totalDx / latestSidebarWidthPx.coerceAtLeast(1f))
                                    .coerceIn(0f, 1f)
                                scope.launch { sidebarFraction.snapTo(targetFrac) }
                            }
                        } while (true)

                        if (horizontalLocked) {
                            val vx = runCatching { velocityTracker.calculateVelocity().x }.getOrDefault(0f)
                            val curFrac = sidebarFraction.value
                            val shouldOpen = when {
                                vx > 340f -> true
                                vx < -340f -> false
                                else -> curFrac > 0.44f
                            }
                            if (shouldOpen != latestEffectiveShowSidebar) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                viewModel.setSidebarVisible(shouldOpen)
                            }
                            scope.launch {
                                sidebarFraction.animateTo(
                                    targetValue = if (shouldOpen) 1f else 0f,
                                    animationSpec = spring(
                                        dampingRatio = Spring.DampingRatioNoBouncy,
                                        stiffness = 430f
                                    )
                                )
                            }
                        } else if (aborted && abs(sidebarFraction.value - (if (latestEffectiveShowSidebar) 1f else 0f)) > 0.01f) {
                            scope.launch {
                                sidebarFraction.animateTo(
                                    targetValue = if (latestEffectiveShowSidebar) 1f else 0f,
                                    animationSpec = spring(
                                        dampingRatio = Spring.DampingRatioNoBouncy,
                                        stiffness = 430f
                                    )
                                )
                            }
                        }
                    }
                }
        ) {
            Row(modifier = Modifier.fillMaxSize()) {
                // Redesigned, clean, swipeable Samsung One UI Left Album & Group Quick-Switch Rail
                val curSidebarFrac = sidebarFraction.value.coerceIn(0f, 1f)
                if (canHaveSidebar && curSidebarFrac > 0.005f) {
                    Box(
                        modifier = Modifier
                            .width(sidebarMaxWidthDp * curSidebarFrac)
                            .fillMaxHeight()
                            .clipToBounds()
                    ) {
                        Box(
                            modifier = Modifier
                                .width(sidebarMaxWidthDp)
                                .fillMaxHeight()
                                .graphicsLayer {
                                    alpha = curSidebarFrac
                                    translationX = -(1f - curSidebarFrac) * (sidebarMaxWidthPx * 0.25f)
                                }
                        ) {
                            SamsungAlbumSidebarRail(
                                nodes = uiState.sidebarNodes,
                                activeFolderId = uiState.folderId,
                                openOrigin = openOrigin,
                                isUnmeteredWifi = uiState.isUnmeteredWifi,
                                isPhotoDragActive = activePhotoDrag != null,
                                hoveredDropFolderId = hoveredPhotoDropTargetKey,
                                hoveredGroupId = hoveredCollapsedGroupId,
                                externalNavEvent = springLoadedNavEvent,
                                onRegisterAlbumDropTarget = { folder, rect ->
                                    if (folder.isLocal && !folder.isLocked) {
                                        sidebarAlbumDropTargets[folder.id] = SidebarDropTarget(folder, rect)
                                    }
                                },
                                onClearAlbumDropTarget = { folderId ->
                                    sidebarAlbumDropTargets.remove(folderId)
                                },
                                onRegisterCollapsedGroup = { groupId, rect ->
                                    sidebarCollapsedGroupRects[groupId] = rect
                                },
                                onClearCollapsedGroup = { groupId ->
                                    sidebarCollapsedGroupRects.remove(groupId)
                                },
                                onCollapseSidebar = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    viewModel.setSidebarVisible(false)
                                },
                                onLongClickAlbum = { folder ->
                                    quickActionsTarget = AlbumGridItem.AlbumEntry(folder, sortOrder = 0)
                                },
                                onLongClickGroup = { node ->
                                    quickActionsTarget = node.gridItem
                                },
                                onSelectAlbum = { id, name ->
                                    val performSwitch: () -> Unit = {
                                        if (id != uiState.folderId) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        }
                                        val cached = if (LocalMediaRepository.isLocalFolderId(id)) {
                                            appContainer.localMediaRepository.getCachedAlbumMedia(id)
                                        } else {
                                            appContainer.galleryRepository.getCachedFolderMedia(id).orEmpty()
                                        }
                                        if (cached.isNotEmpty()) {
                                            prefetchAlbumThumbnails(
                                                context = context.applicationContext,
                                                imageLoader = imageLoader,
                                                items = cached,
                                                isUnmeteredWifi = uiState.isUnmeteredWifi
                                            )
                                        }
                                        viewModel.switchToAlbum(id, name)
                                    }
                                    if (id != uiState.folderId && id in uiState.lockedAlbumIds) {
                                        BiometricLockHelper.authenticate(
                                            context = context,
                                            title = "Unlock \"$name\"",
                                            subtitle = "Verify your identity to open locked album",
                                            onSuccess = performSwitch,
                                            onFailure = { err -> viewModel.showMessage(err) }
                                        )
                                    } else {
                                        performSwitch()
                                    }
                                }
                            )
                        }
                    }
                }

                // Right Side: Active Album Filter Pill + Media Grid
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                ) {
                    // Sleek Samsung One UI active Filter / Group / Sort capsule strip
                    val activeOptionCount =
                        (if (uiState.mediaFilter != AlbumMediaFilter.ALL) 1 else 0) +
                        (if (uiState.mediaGroupBy != AlbumMediaGroupBy.NONE) 1 else 0) +
                        (if (uiState.mediaSort != AlbumMediaSort.DATE_DESC) 1 else 0)

                    AnimatedVisibility(
                        visible = activeOptionCount > 0,
                        enter = expandVertically(tween(220, easing = SidebarEasing)) + fadeIn(tween(180)),
                        exit = shrinkVertically(tween(180, easing = SidebarEasing)) + fadeOut(tween(120))
                    ) {
                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            if (uiState.mediaFilter != AlbumMediaFilter.ALL) {
                                item(key = "chip_filter") {
                                    ActiveOptionChip(
                                        icon = Icons.Outlined.FilterAlt,
                                        label = uiState.mediaFilter.label,
                                        onClick = { showFilterDialog = true },
                                        onClear = { viewModel.setMediaFilter(AlbumMediaFilter.ALL) }
                                    )
                                }
                            }
                            if (uiState.mediaGroupBy != AlbumMediaGroupBy.NONE) {
                                item(key = "chip_group") {
                                    ActiveOptionChip(
                                        icon = Icons.Rounded.CalendarMonth,
                                        label = uiState.mediaGroupBy.chipLabel,
                                        onClick = { showGroupByDialog = true },
                                        onClear = { viewModel.setMediaGroupBy(AlbumMediaGroupBy.NONE) }
                                    )
                                }
                            }
                            if (uiState.mediaSort != AlbumMediaSort.DATE_DESC) {
                                item(key = "chip_sort") {
                                    ActiveOptionChip(
                                        icon = Icons.AutoMirrored.Rounded.Sort,
                                        label = uiState.mediaSort.chipLabel,
                                        onClick = { showSortDialog = true },
                                        onClear = { viewModel.setMediaSort(AlbumMediaSort.DATE_DESC) }
                                    )
                                }
                            }
                            if (activeOptionCount >= 2) {
                                item(key = "chip_reset_all") {
                                    Text(
                                        text = "Reset",
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(50))
                                            .clickable {
                                                viewModel.setMediaFilter(AlbumMediaFilter.ALL)
                                                viewModel.setMediaGroupBy(AlbumMediaGroupBy.NONE)
                                                viewModel.setMediaSort(AlbumMediaSort.DATE_DESC)
                                            }
                                            .padding(horizontal = 8.dp, vertical = 6.dp)
                                    )
                                }
                            }
                        }
                    }

                    PullToRefreshBox(
                        isRefreshing = uiState.isRefreshing,
                        onRefresh = { viewModel.refreshFolder(silent = false) },
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                    ) {
                        AnimatedContent(
                            targetState = uiState.folderId,
                            transitionSpec = {
                                val fromIdx = sidebarAlbumOrder.indexOf(initialState)
                                val toIdx = sidebarAlbumOrder.indexOf(targetState)
                                val dir = if (fromIdx >= 0 && toIdx >= 0 && toIdx < fromIdx) -1 else 1
                                // Apple iPadOS / Xiaomi HyperOS directional fluid glide + subtle depth bloom
                                (slideInVertically(
                                    animationSpec = tween(290, easing = OneUiMotion.FluidEasing)
                                ) { h -> dir * (h / 14).coerceIn(28, 72) } +
                                    scaleIn(
                                        animationSpec = tween(290, easing = OneUiMotion.FluidEasing),
                                        initialScale = 0.965f
                                    ) +
                                    fadeIn(tween(220, easing = OneUiMotion.FluidEasing)))
                                    .togetherWith(
                                        slideOutVertically(
                                            animationSpec = tween(210, easing = OneUiMotion.FluidEasing)
                                        ) { h -> -dir * (h / 22).coerceIn(16, 44) } +
                                            scaleOut(
                                                animationSpec = tween(210, easing = OneUiMotion.FluidEasing),
                                                targetScale = 0.975f
                                            ) +
                                            fadeOut(tween(150))
                                    )
                            },
                            label = "albumSwitchTransition"
                        ) { targetFolderId ->
                            // Each AnimatedContent slot gets its own LazyGridState so simultaneous
                            // enter/exit frames never attach two LazyVerticalGrids to one state!
                            val branchGridState = remember(targetFolderId) {
                                gridStatesByFolder.getOrPut(targetFolderId) { LazyGridState() }
                            }
                            when {
                                !uiState.hasCompletedInitialLoad && uiState.gridEntries.isEmpty() -> {
                                    MediaGridShimmer(columns = effectiveColumns)
                                }

                                uiState.isEmpty -> {
                                    EmptyFolderState(
                                        isLocal = uiState.isLocalAlbum,
                                        isFlattened = uiState.viewMode == FolderViewMode.FLATTENED,
                                        activeFilter = uiState.mediaFilter,
                                        onClearFilter = { viewModel.setMediaFilter(AlbumMediaFilter.ALL) }
                                    )
                                }

                                else -> {
                                    val pinchCurrentCols = if (isFolderContainerOnly) {
                                        uiState.albumGridColumns
                                    } else {
                                        effectiveColumns
                                    }
                                    val pinchMinCols = if (isFolderContainerOnly) 2 else 1
                                    val pinchMaxCols = if (isFolderContainerOnly) 5 else 6
                                    PinchZoomGridContainer(
                                        currentColumns = pinchCurrentCols,
                                        onColumnsChange = { newCols ->
                                            if (isFolderContainerOnly) {
                                                viewModel.setAlbumGridColumns(newCols)
                                            } else {
                                                viewModel.setGridColumns(resolveFolderPhotoColumns(newCols))
                                            }
                                        },
                                        minColumns = pinchMinCols,
                                        maxColumns = pinchMaxCols,
                                        columnLabel = { cols ->
                                            if (isFolderContainerOnly) "$cols albums / row"
                                            else if (cols == 1) "1 column" else "$cols columns"
                                        },
                                        modifier = Modifier.fillMaxSize()
                                    ) {
                                        val orderedFolderMediaIds = remember(uiState.mediaItems) {
                                            uiState.mediaItems.map { it.id }
                                        }
                                        LazyVerticalGrid(
                                            columns = GridCells.Fixed(effectiveColumns),
                                            state = branchGridState,
                                            contentPadding = PaddingValues(
                                                start = if (effectiveShowSidebar) 4.dp else 8.dp,
                                                end = 8.dp,
                                                top = 2.dp,
                                                bottom = if (uiState.isSelectionMode) 112.dp else 28.dp
                                            ),
                                            horizontalArrangement = Arrangement.spacedBy(1.5.dp),
                                            verticalArrangement = Arrangement.spacedBy(1.5.dp),
                                            modifier = Modifier
                                                .fillMaxSize()
                                                .onGloballyPositioned { coords ->
                                                    gridOriginInRoot = coords.positionInRoot()
                                                }
                                                .photoGridDragSelect(
                                                    gridState = branchGridState,
                                                    orderedItemIds = orderedFolderMediaIds,
                                                    keyToItemId = { key ->
                                                        (key as? String)?.takeIf { it.startsWith("cell_") }?.removePrefix("cell_")
                                                    },
                                                    selectedIds = uiState.selectedIds,
                                                    onSetItemSelected = viewModel::setItemSelected,
                                                    onSetRangeSelected = viewModel::setItemsSelectedRange,
                                                    moveDragEnabled = canDragMovePhotos,
                                                    onMoveDragStart = { draggedIds, anchorItemId, localOffset ->
                                                        val anchor = uiState.mediaItems.firstOrNull { it.id == anchorItemId }
                                                            ?: uiState.mediaItems.firstOrNull { it.id in draggedIds }
                                                        if (anchor != null) {
                                                            val pointerInBox = (gridOriginInRoot + localOffset) - rootBoxOriginInRoot
                                                            activePhotoDrag = ActivePhotoDragState(
                                                                draggedIds = draggedIds,
                                                                leadItem = anchor,
                                                                pointerInBox = pointerInBox
                                                            )
                                                            updatePhotoDragHover(localOffset)
                                                        }
                                                    },
                                                    onMoveDragMove = { localOffset ->
                                                        updatePhotoDragHover(localOffset)
                                                    },
                                                    onMoveDragEnd = { cancelled ->
                                                        finishPhotoDrag(cancelled)
                                                    }
                                                )
                                        ) {
                                            items(
                                                items = uiState.gridEntries,
                                                key = { it.stableKey },
                                                span = { entry ->
                                                    when (entry) {
                                                        is FolderGridEntry.MediaCell -> GridItemSpan(1)
                                                        else -> GridItemSpan(maxLineSpan)
                                                    }
                                                },
                                                contentType = { entry ->
                                                    when (entry) {
                                                        is FolderGridEntry.SubfoldersHeading -> "subfolders_heading"
                                                        is FolderGridEntry.SubfolderRow -> "subfolder_row"
                                                        is FolderGridEntry.SectionHeader -> "section_header"
                                                        is FolderGridEntry.MediaCell -> "media_cell"
                                                    }
                                                }
                                            ) { entry ->
                                                when (entry) {
                                                    is FolderGridEntry.SubfoldersHeading -> {
                                                        Row(
                                                            modifier = Modifier
                                                                .fillMaxWidth()
                                                                .padding(horizontal = 6.dp, vertical = 10.dp),
                                                            verticalAlignment = Alignment.CenterVertically,
                                                            horizontalArrangement = Arrangement.SpaceBetween
                                                        ) {
                                                            Text(
                                                                text = "Folders",
                                                                style = MaterialTheme.typography.titleSmall.copy(
                                                                    fontWeight = FontWeight.SemiBold
                                                                ),
                                                                color = MaterialTheme.colorScheme.onSurfaceVariant
                                                            )
                                                            Text(
                                                                text = "${entry.count}",
                                                                style = MaterialTheme.typography.labelMedium,
                                                                color = MaterialTheme.colorScheme.onSurfaceVariant
                                                            )
                                                        }
                                                    }

                                                    is FolderGridEntry.SubfolderRow -> {
                                                        val compactRow = entry.rowColumns >= 4
                                                        val rowGap = if (compactRow) 8.dp else 10.dp
                                                        Row(
                                                            modifier = Modifier
                                                                .fillMaxWidth()
                                                                .padding(horizontal = 4.dp, vertical = 6.dp),
                                                            horizontalArrangement = Arrangement.spacedBy(rowGap)
                                                        ) {
                                                            for (col in 0 until entry.rowColumns) {
                                                                val folder = entry.folders.getOrNull(col)
                                                                if (folder != null) {
                                                                    val leftoverInfo = leftoverSubfolderWaveById[folder.id]
                                                                    val subStaggerMod = if ((expandingHeroSubfolderIds.isNotEmpty() || useContainerOpenSubfolderStagger) && leftoverInfo != null) {
                                                                        val (leftoverWave, slide) = leftoverInfo
                                                                        Modifier.luminaStaggeredReveal(
                                                                            key = "sub_leftover_${folder.id}",
                                                                            index = leftoverWave,
                                                                            state = subfolderStaggerState,
                                                                            initialDelayMs = if (useContainerOpenSubfolderStagger) 36L else 45L,
                                                                            stepMs = if (useContainerOpenSubfolderStagger) 26L else 20L,
                                                                            maxSteps = if (useContainerOpenSubfolderStagger) 7 else 6,
                                                                            maxAnimatedIndex = 13,
                                                                            slideX = slide.xDp.dp,
                                                                            slideY = slide.yDp.dp,
                                                                            startScale = if (useContainerOpenSubfolderStagger) 0.91f else 0.96f,
                                                                            durationMs = if (useContainerOpenSubfolderStagger) 285 else 240,
                                                                            easing = if (useContainerOpenSubfolderStagger) OneUiMotion.WaterfallEasing else OneUiMotion.MorphOpenEasing,
                                                                            fadeFraction = if (useContainerOpenSubfolderStagger) 0.62f else 1f
                                                                        )
                                                                    } else {
                                                                        Modifier
                                                                    }
                                                                    FolderCard(
                                                                        folder = folder,
                                                                        isUnmeteredWifi = uiState.isUnmeteredWifi,
                                                                        showDriveBadge = uiState.showCloudBadges && !folder.isLocal,
                                                                        compact = compactRow,
                                                                        onClick = { onOpenSubfolder(folder.id, folder.name) },
                                                                        onLongClick = {
                                                                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                                                            quickActionsTarget = AlbumGridItem.AlbumEntry(folder, sortOrder = 0)
                                                                        },
                                                                        modifier = Modifier
                                                                            .weight(1f)
                                                                            .then(subStaggerMod)
                                                                    )
                                                                } else {
                                                                    Spacer(Modifier.weight(1f))
                                                                }
                                                            }
                                                        }
                                                    }

                                                    is FolderGridEntry.SectionHeader -> {
                                                        Row(
                                                            modifier = Modifier
                                                                .fillMaxWidth()
                                                                .padding(
                                                                    start = 10.dp,
                                                                    end = 10.dp,
                                                                    top = 14.dp,
                                                                    bottom = 6.dp
                                                                ),
                                                            verticalAlignment = Alignment.CenterVertically,
                                                            horizontalArrangement = Arrangement.SpaceBetween
                                                        ) {
                                                            Text(
                                                                text = entry.title,
                                                                style = MaterialTheme.typography.labelLarge.copy(
                                                                    fontWeight = FontWeight.SemiBold
                                                                ),
                                                                color = MaterialTheme.colorScheme.onSurface
                                                            )
                                                            if (!entry.subtitle.isNullOrBlank()) {
                                                                Text(
                                                                    text = entry.subtitle,
                                                                    style = MaterialTheme.typography.labelSmall,
                                                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                                                )
                                                            }
                                                        }
                                                    }

                                                    is FolderGridEntry.MediaCell -> {
                                                        val isSelected = entry.item.id in uiState.selectedIds
                                                        MediaGridItem(
                                                            item = entry.item,
                                                            isUnmeteredWifi = uiState.isUnmeteredWifi,
                                                            isSelectionMode = uiState.isSelectionMode,
                                                            isSelected = isSelected,
                                                            isFavorite = entry.item.id in uiState.favoriteItemIds,
                                                            isOfflinePinned = entry.item.id in offlineIds,
                                                            showCloudBadge = uiState.showCloudBadges,
                                                            onClick = {
                                                                if (uiState.isSelectionMode) {
                                                                    viewModel.toggleSelection(entry.item.id)
                                                                } else {
                                                                    onOpenViewer(
                                                                        uiState.folderId,
                                                                        entry.item.id,
                                                                        uiState.viewMode == FolderViewMode.FLATTENED,
                                                                        uiState.mediaFilter,
                                                                        uiState.mediaSort
                                                                    )
                                                                }
                                                            },
                                                            onLongClick = null,
                                                            modifier = Modifier.animateItem(
                                                                fadeInSpec = tween(180, easing = OneUiMotion.FluidEasing),
                                                                fadeOutSpec = tween(140),
                                                                placementSpec = OneUiMotion.smoothPlacementSpring()
                                                            )
                                                        )
                                                    }
                                                }
                                            }
                                        }

                                        FastScrollThumb(
                                            gridState = branchGridState,
                                            totalItemCount = uiState.gridEntries.size,
                                            labelForIndex = { idx ->
                                                uiState.gridEntries.getOrNull(idx)?.scrollDateLabel
                                            },
                                            modifier = Modifier.align(Alignment.CenterEnd)
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Subtle left-edge handle pill when sidebar is hidden (swipe right OR tap to reveal)
            AnimatedVisibility(
                visible = canHaveSidebar && !effectiveShowSidebar && sidebarFraction.value < 0.05f && activePhotoDrag == null,
                enter = fadeIn(tween(180)),
                exit = fadeOut(tween(120)),
                modifier = Modifier
                    .align(Alignment.CenterStart)
            ) {
                Box(
                    modifier = Modifier
                        .width(18.dp)
                        .height(64.dp)
                        .clickable {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            viewModel.setSidebarVisible(true)
                        },
                    contentAlignment = Alignment.CenterStart
                ) {
                    Box(
                        modifier = Modifier
                            .padding(start = 3.dp)
                            .width(3.5.dp)
                            .height(34.dp)
                            .clip(RoundedCornerShape(50))
                            .background(MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.34f))
                    )
                }
            }

            // Floating Top Parent-Folder ("Moeder Folder") Drop Bar when dragging photo(s) out!
            AnimatedVisibility(
                visible = activePhotoDrag != null,
                enter = slideInVertically { -it } + fadeIn(tween(160)),
                exit = slideOutVertically { -it } + fadeOut(tween(120)),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val parent = parentLocalFolder
                    if (parent != null) {
                        PhotoMoveDropPill(
                            icon = Icons.Rounded.MoveUp,
                            label = "Move to ${parent.displayName}",
                            isHovered = hoveredPhotoDropTargetKey == topDropZoneParentKey,
                            onBoundsChanged = { topDropZoneRects[topDropZoneParentKey] = it },
                            onDisposeBounds = { topDropZoneRects.remove(topDropZoneParentKey) },
                            modifier = Modifier.weight(1.2f)
                        )
                    }
                    PhotoMoveDropPill(
                        icon = Icons.Rounded.DriveFileMove,
                        label = if (parent != null) "Other album…" else "Drop to choose album…",
                        isHovered = hoveredPhotoDropTargetKey == topDropZoneOtherKey,
                        onBoundsChanged = { topDropZoneRects[topDropZoneOtherKey] = it },
                        onDisposeBounds = { topDropZoneRects.remove(topDropZoneOtherKey) },
                        modifier = Modifier.weight(1f)
                    )
                }
            }

            // Floating 120Hz Dragged Photo Stack Overlay under the user's finger
            val currentDrag = activePhotoDrag
            if (currentDrag != null) {
                val dragCount = currentDrag.draggedIds.size.coerceAtLeast(1)
                val isOverTarget = hoveredPhotoDropTargetKey != null
                val stackScale by animateFloatAsState(
                    targetValue = if (isOverTarget) 0.84f else 1.04f,
                    animationSpec = spring(
                        dampingRatio = Spring.DampingRatioNoBouncy,
                        stiffness = Spring.StiffnessMedium
                    ),
                    label = "photoDragStackScale"
                )
                val halfSizePx = with(density) { 34.dp.toPx() }
                FloatingPhotoDragStack(
                    leadItem = currentDrag.leadItem,
                    count = dragCount,
                    isUnmeteredWifi = uiState.isUnmeteredWifi,
                    modifier = Modifier
                        .offset {
                            IntOffset(
                                x = (currentDrag.pointerInBox.x - halfSizePx).roundToInt(),
                                y = (currentDrag.pointerInBox.y - halfSizePx * 1.45f).roundToInt()
                            )
                        }
                        .graphicsLayer {
                            scaleX = stackScale
                            scaleY = stackScale
                            alpha = 0.94f
                        }
                )
            }

            val selectedMediaItems = remember(uiState.mediaItems, uiState.selectedIds) {
                uiState.mediaItems.filter { it.id in uiState.selectedIds }
            }
            val comparableIds = remember(selectedMediaItems) {
                selectedMediaItems.filter { !it.isVideo }.map { it.id }
            }

            MultiSelectActionBar(
                visible = uiState.isSelectionMode && activePhotoDrag == null,
                selectedCount = uiState.selectedIds.size,
                isExporting = uiState.isExporting,
                exportProgressText = uiState.exportProgressText,
                onShare = viewModel::shareSelected,
                onSaveToDevice = if (uiState.isLocalAlbum) null else viewModel::saveSelectedToDevice,
                onDeleteLocal = if (uiState.isLocalAlbum && selectedMediaItems.isNotEmpty()) {
                    { showTrashConfirmLocal = true }
                } else null,
                onCompare = if (comparableIds.size in 2..4) {
                    {
                        viewModel.clearSelection()
                        onOpenCompare(comparableIds)
                    }
                } else null,
                onMoveCopyLocal = if (uiState.isLocalAlbum && selectedMediaItems.isNotEmpty()) {
                    {
                        moveSheetOverrideItems = null
                        moveSheetInitialMoveMode = false
                        showMoveCopySheet = true
                    }
                } else null,
                onCreateCollagePdf = if (comparableIds.isNotEmpty()) {
                    { showCollagePdfSheet = true }
                } else null,
                onInfo = viewModel::openSelectedInfo,
                onClearSelection = viewModel::clearSelection,
                modifier = Modifier.align(Alignment.BottomCenter)
            )
        }
    }

    if (showMoveCopySheet && uiState.isLocalAlbum) {
        val selectedForMove = moveSheetOverrideItems ?: remember(uiState.mediaItems, uiState.selectedIds) {
            uiState.mediaItems.filter { it.id in uiState.selectedIds }
        }
        if (selectedForMove.isNotEmpty()) {
            MoveCopyToAlbumSheet(
                items = selectedForMove,
                initialMoveMode = moveSheetInitialMoveMode,
                onDismiss = {
                    showMoveCopySheet = false
                    moveSheetOverrideItems = null
                    moveSheetInitialMoveMode = false
                },
                onCompleted = { msg ->
                    showMoveCopySheet = false
                    moveSheetOverrideItems = null
                    moveSheetInitialMoveMode = false
                    viewModel.clearSelection()
                    viewModel.showMessage(msg)
                }
            )
        }
    }

    if (showTrashConfirmLocal && uiState.isLocalAlbum) {
        val itemsToTrash = remember(uiState.mediaItems, uiState.selectedIds) {
            uiState.mediaItems.filter { it.id in uiState.selectedIds }
        }
        if (itemsToTrash.isNotEmpty()) {
            val hasHiddenLockedFiles = itemsToTrash.any {
                HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri)
            }
            HyperOsTrashConfirmSheet(
                items = itemsToTrash,
                mode = if (hasHiddenLockedFiles) TrashConfirmMode.DELETE_PERMANENTLY else TrashConfirmMode.MOVE_TO_TRASH,
                canSkipSystemPrompt = hasHiddenLockedFiles || appContainer.localMediaRepository.canManageMediaDirectly(),
                supportsSkipPromptSetting = !hasHiddenLockedFiles && appContainer.localMediaRepository.supportsManageMediaPermission(),
                onOpenManageMediaSettings = {
                    appContainer.localMediaRepository.buildManageMediaSettingsIntent()?.let { intent ->
                        runCatching { context.startActivity(intent) }
                    }
                },
                onConfirm = {
                    showTrashConfirmLocal = false
                    viewModel.requestTrashSelectedLocal()
                },
                onDismiss = { showTrashConfirmLocal = false }
            )
        }
    }

    if (showAllFilesAccessLockDialog) {
        AlertDialog(
            onDismissRequest = { showAllFilesAccessLockDialog = false },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Hide folder from File Explorer?") },
            text = {
                Text(
                    text = "Grant All files access once so Lumina can hide \"${uiState.folderName}\" as a hidden .folder with .nomedia — making it invisible in File Explorer, other gallery apps, and photo pickers while keeping your files safe across reinstalls.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showAllFilesAccessLockDialog = false
                        pendingAllFilesAction = "lock"
                        allFilesAccessLauncher.launch(
                            appContainer.hiddenLockedFolderManager.buildAllFilesAccessIntent()
                        )
                    }
                ) {
                    Text("Grant access")
                }
            },
            dismissButton = {
                TextButton(
                    onClick = {
                        showAllFilesAccessLockDialog = false
                        viewModel.lockCurrentAlbum(hideOnDisk = false, onLocked = onNavigateBack)
                    }
                ) {
                    Text("In-app lock only")
                }
            }
        )
    }

    if (showCollagePdfSheet) {
        val photosForCreation = remember(uiState.mediaItems, uiState.selectedIds) {
            uiState.mediaItems.filter { it.id in uiState.selectedIds && !it.isVideo }
        }
        if (photosForCreation.isNotEmpty()) {
            CollagePdfBottomSheet(
                items = photosForCreation,
                onDismiss = { showCollagePdfSheet = false },
                onCompleted = { msg ->
                    showCollagePdfSheet = false
                    viewModel.clearSelection()
                    viewModel.showMessage(msg)
                }
            )
        }
    }

    if (showRenameAlbumDialog && uiState.isLocalAlbum) {
        var newAlbumName by remember(uiState.folderName) { mutableStateOf(uiState.folderName) }
        val allAlbumItems = uiState.unfilteredMediaItems.ifEmpty { uiState.mediaItems }
        AlertDialog(
            onDismissRequest = { showRenameAlbumDialog = false },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Rename local album") },
            text = {
                OutlinedTextField(
                    value = newAlbumName,
                    onValueChange = { newAlbumName = it },
                    label = { Text("Folder name") },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(
                    enabled = newAlbumName.isNotBlank() && newAlbumName.trim() != uiState.folderName,
                    onClick = {
                        val trimmed = newAlbumName.trim()
                        showRenameAlbumDialog = false
                        val sender = appContainer.localFileOperationsManager
                            .buildWritePermissionSender(allAlbumItems)
                        if (sender != null) {
                            pendingAlbumRenameName = trimmed
                            renameAlbumPermissionLauncher.launch(
                                IntentSenderRequest.Builder(sender).build()
                            )
                        } else {
                            executeAlbumRename(trimmed)
                        }
                    }
                ) { Text("Rename", fontWeight = FontWeight.SemiBold) }
            },
            dismissButton = {
                TextButton(onClick = { showRenameAlbumDialog = false }) { Text("Cancel") }
            }
        )
    }

    // Filter Dialog
    if (showFilterDialog) {
        SamsungRadioChoiceDialog(
            title = "Filter",
            options = AlbumMediaFilter.entries,
            selected = uiState.mediaFilter,
            labelOf = { it.label },
            onSelect = {
                viewModel.setMediaFilter(it)
                showFilterDialog = false
            },
            onDismiss = { showFilterDialog = false }
        )
    }

    // Group By Dialog
    if (showGroupByDialog) {
        SamsungRadioChoiceDialog(
            title = "Group by",
            options = AlbumMediaGroupBy.entries,
            selected = uiState.mediaGroupBy,
            labelOf = { it.label },
            onSelect = {
                viewModel.setMediaGroupBy(it)
                showGroupByDialog = false
            },
            onDismiss = { showGroupByDialog = false }
        )
    }

    // Sort Dialog
    if (showSortDialog) {
        SamsungRadioChoiceDialog(
            title = "Sort by",
            options = AlbumMediaSort.entries,
            selected = uiState.mediaSort,
            labelOf = { it.label },
            onSelect = {
                viewModel.setMediaSort(it)
                showSortDialog = false
            },
            onDismiss = { showSortDialog = false }
        )
    }

    // Full-screen Ken Burns Slideshow
    if (showSlideshow && uiState.mediaItems.isNotEmpty()) {
        val photosForSlideshow = remember(uiState.mediaItems) {
            val photos = uiState.mediaItems.filter { !it.isVideo }
            if (photos.isNotEmpty()) photos else uiState.mediaItems
        }
        val albumStory = remember(uiState.folderId, photosForSlideshow) {
            GalleryStory(
                id = "slideshow_${uiState.folderId}",
                title = uiState.folderName,
                subtitle = mediaBreakdownSubtitle,
                dateRangeLabel = mediaBreakdownSubtitle,
                daySpanLabel = null,
                category = StoryCategory.OTHER,
                coverItem = photosForSlideshow.first(),
                items = photosForSlideshow
            )
        }
        StorySlideshowDialog(
            story = albumStory,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            onToggleFavorite = null,
            onDismiss = { showSlideshow = false }
        )
    }

    uiState.infoItem?.let { item ->
        ExifMetadataBottomSheet(
            item = item,
            driveFolderPath = uiState.infoFolderPath,
            onDismiss = viewModel::closeInfoSheet,
            onCopiedMessage = viewModel::showMessage
        )
    }

    quickActionsTarget?.let { target ->
        val albumEntry = target as? AlbumGridItem.AlbumEntry
        val targetFolder = albumEntry?.folder
        val isTargetHidden = targetFolder != null && targetFolder.id in hiddenAlbumIds
        val isTargetLocked = targetFolder != null && (targetFolder.isLocked || targetFolder.id in uiState.lockedAlbumIds)
        val cachedDriveItems = remember(targetFolder?.id, uiState.folderId, uiState.mediaItems) {
            if (targetFolder == null || targetFolder.isLocal) {
                emptyList()
            } else {
                val cached = appContainer.galleryRepository.getCachedFolderMedia(targetFolder.id).orEmpty()
                if (cached.isNotEmpty()) cached
                else if (targetFolder.id == uiState.folderId) uiState.mediaItems
                else emptyList()
            }
        }
        val canToggleOffline = cachedDriveItems.isNotEmpty()
        val isDriveOfflinePinned = canToggleOffline && cachedDriveItems.all { it.id in offlineIds }

        AlbumQuickActionsSheet(
            target = target,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            isHidden = isTargetHidden,
            isLocked = isTargetLocked,
            allCollections = allCollections,
            isDriveOfflinePinned = isDriveOfflinePinned,
            canToggleOffline = canToggleOffline,
            onDismiss = { quickActionsTarget = null },
            onMoveMedia = { folder ->
                activeAlbumOperation = AlbumOperationRequest.MoveOrCopy(
                    albums = listOf(folder),
                    initialMoveMode = true
                )
            },
            onCopyMedia = { folder ->
                activeAlbumOperation = AlbumOperationRequest.MoveOrCopy(
                    albums = listOf(folder),
                    initialMoveMode = false
                )
            },
            onRename = { item ->
                when (item) {
                    is AlbumGridItem.AlbumEntry -> {
                        activeAlbumOperation = AlbumOperationRequest.RenameLocal(item.folder)
                    }
                    is AlbumGridItem.CollectionEntry -> {
                        pendingRenameCollection = item.id to item.name
                    }
                }
            },
            onDeleteLocal = { folder ->
                activeAlbumOperation = AlbumOperationRequest.DeleteLocal(listOf(folder))
            },
            onShareLocal = { folder ->
                activeAlbumOperation = AlbumOperationRequest.ShareLocal(listOf(folder))
            },
            onToggleHide = { folder ->
                val currentlyHidden = folder.id in hiddenAlbumIds
                scope.launch {
                    appContainer.galleryExtrasRepository.toggleHiddenAlbum(folder.id, currentlyHidden)
                    viewModel.showMessage(
                        if (currentlyHidden) "Unhid \"${folder.name}\"" else "Hid \"${folder.name}\""
                    )
                    if (!currentlyHidden && folder.id == uiState.folderId) {
                        onNavigateBack()
                    }
                }
            },
            onToggleLock = { folder ->
                val currentlyLocked = folder.isLocked || folder.id in uiState.lockedAlbumIds
                activeAlbumOperation = AlbumOperationRequest.LockOrUnlock(
                    album = folder,
                    currentlyLocked = currentlyLocked
                )
            },
            onMoveToCollection = { item ->
                pendingMoveToCollectionItem = item
            },
            onUngroupCollection = { col ->
                scope.launch {
                    appContainer.albumOrganizationRepository.ungroupCollection(col.id)
                    viewModel.showMessage("Ungrouped \"${col.name}\"")
                }
            },
            onToggleOfflineDrive = { folder ->
                scope.launch {
                    if (isDriveOfflinePinned) {
                        appContainer.offlineMediaManager.unpinFolderOffline(folder.id)
                        viewModel.showMessage("Removed offline copies for ${folder.name}")
                    } else {
                        viewModel.showMessage("Downloading ${cachedDriveItems.size} items for offline viewing…")
                        appContainer.offlineMediaManager.pinFolderOffline(
                            folderId = folder.id,
                            items = cachedDriveItems
                        ).onSuccess { count ->
                            viewModel.showMessage("Pinned $count item${if (count == 1) "" else "s"} offline")
                        }.onFailure { err ->
                            viewModel.showMessage(err.localizedMessage ?: "Offline download failed")
                        }
                    }
                }
            },
            onUnpinDrive = { folder ->
                pendingUnpinDriveFolder = folder
            }
        )
    }

    pendingMoveToCollectionItem?.let { item ->
        val itemParentId = remember(item) {
            (item as? AlbumGridItem.CollectionEntry)?.parentCollectionId
                ?: com.luminagallery.drive.ui.components.VisualAlbumPickerMath.findParentCollectionId(
                    appContainer.albumOrganizationRepository.currentSidebarTree(),
                    item.itemId
                )
        }
        VisualMoveToCollectionSheet(
            title = "Move \"${item.displayName}\"",
            movingItemIds = setOf(item.itemId),
            currentParentCollectionId = itemParentId,
            initialCollectionId = itemParentId,
            allowMoveToRoot = itemParentId != null,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            showCloudBadges = uiState.showCloudBadges,
            onDismiss = { pendingMoveToCollectionItem = null },
            onConfirmMove = { destId, destName ->
                scope.launch {
                    val moved = appContainer.albumOrganizationRepository
                        .moveItemIntoCollection(item, destId)
                    viewModel.showMessage(
                        if (moved) "Moved \"${item.displayName}\" to $destName"
                        else "Cannot move a collection inside itself"
                    )
                }
                pendingMoveToCollectionItem = null
            }
        )
    }

    pendingRenameCollection?.let { (colId, currentName) ->
        var edited by remember(colId) { mutableStateOf(currentName) }
        AlertDialog(
            onDismissRequest = { pendingRenameCollection = null },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Rename collection") },
            text = {
                OutlinedTextField(
                    value = edited,
                    onValueChange = { edited = it },
                    label = { Text("Name") },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(
                    enabled = edited.isNotBlank(),
                    onClick = {
                        val trimmed = edited.trim()
                        pendingRenameCollection = null
                        scope.launch {
                            appContainer.albumOrganizationRepository.renameCollection(colId, trimmed)
                            viewModel.showMessage("Renamed to \"$trimmed\"")
                        }
                    }
                ) { Text("Save") }
            },
            dismissButton = {
                TextButton(onClick = { pendingRenameCollection = null }) { Text("Cancel") }
            }
        )
    }

    pendingUnpinDriveFolder?.let { target ->
        AlertDialog(
            onDismissRequest = { pendingUnpinDriveFolder = null },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Remove Drive album?") },
            text = {
                Text(
                    "Unpin \"${target.name}\" from your gallery? " +
                        "Your files in Google Drive stay completely untouched."
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        pendingUnpinDriveFolder = null
                        scope.launch {
                            appContainer.manageRootsUseCase.unpin(target.id)
                            viewModel.showMessage("Removed \"${target.name}\" from gallery")
                            if (target.id == uiState.folderId) {
                                onNavigateBack()
                            }
                        }
                    }
                ) { Text("Remove") }
            },
            dismissButton = {
                TextButton(onClick = { pendingUnpinDriveFolder = null }) { Text("Cancel") }
            }
        )
    }

    AlbumOperationsHost(
        request = activeAlbumOperation,
        onDismissRequest = { activeAlbumOperation = null },
        onOperationCompleted = { msg, completed, renamedTo ->
            activeAlbumOperation = null
            when {
                completed is AlbumOperationRequest.RenameLocal &&
                    completed.album.id == uiState.folderId &&
                    !renamedTo.isNullOrBlank() -> {
                    viewModel.onLocalAlbumRenamed(renamedTo)
                }
                completed is AlbumOperationRequest.DeleteLocal &&
                    completed.albums.any { it.id == uiState.folderId } -> {
                    viewModel.showMessage(msg)
                    onNavigateBack()
                }
                completed is AlbumOperationRequest.LockOrUnlock &&
                    !completed.currentlyLocked &&
                    completed.album.id == uiState.folderId -> {
                    viewModel.showMessage(msg)
                    onNavigateBack()
                }
                else -> {
                    viewModel.showMessage(msg)
                }
            }
        },
        onMessage = viewModel::showMessage
    )
}

private data class ActivePhotoDragState(
    val draggedIds: Set<String>,
    val leadItem: MediaItem,
    val pointerInBox: Offset
)

private data class SidebarDropTarget(
    val folder: DriveFolder,
    val boundsInRoot: Rect
)

private data class PendingPhotoMoveRequest(
    val items: List<MediaItem>,
    val targetName: String,
    val useDcimParent: Boolean,
    val targetRelativePath: String?
)

@Composable
private fun PhotoMoveDropPill(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    isHovered: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    onDisposeBounds: () -> Unit,
    modifier: Modifier = Modifier
) {
    DisposableEffect(Unit) {
        onDispose { onDisposeBounds() }
    }
    val bgColor by animateColorAsState(
        targetValue = if (isHovered) {
            MaterialTheme.colorScheme.primaryContainer
        } else {
            MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.96f)
        },
        label = "photoDropBg"
    )
    val scale by animateFloatAsState(
        targetValue = if (isHovered) 1.03f else 1f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioNoBouncy,
            stiffness = Spring.StiffnessMedium
        ),
        label = "photoDropScale"
    )
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = bgColor,
        shadowElevation = if (isHovered) 10.dp else 4.dp,
        modifier = modifier
            .height(48.dp)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
            }
            .onGloballyPositioned { coords ->
                onBoundsChanged(coords.boundsInRoot())
            }
            .border(
                width = if (isHovered) 2.dp else 1.dp,
                color = if (isHovered) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.primary.copy(alpha = 0.35f)
                },
                shape = RoundedCornerShape(18.dp)
            )
    ) {
        Row(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(7.dp, Alignment.CenterHorizontally)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (isHovered) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.size(17.dp)
            )
            Text(
                text = label,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.SemiBold,
                color = if (isHovered) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun FloatingPhotoDragStack(
    leadItem: MediaItem,
    count: Int,
    isUnmeteredWifi: Boolean,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val request = remember(leadItem, isUnmeteredWifi) {
        if (leadItem.isLocal && !leadItem.localContentUri.isNullOrBlank()) {
            ImageRequest.Builder(context)
                .data(LocalThumbnailRequest(leadItem.localContentUri, leadItem.isVideo))
                .size(256)
                .precision(Precision.INEXACT)
                .allowRgb565(true)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(leadItem.id))
                .crossfade(false)
                .build()
        } else {
            ImageRequest.Builder(context)
                .data(
                    com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                        fileId = leadItem.id,
                        thumbnailLink = leadItem.thumbnailLink,
                        isUnmeteredWifi = isUnmeteredWifi,
                        isVideo = leadItem.isVideo,
                        sizeBytes = leadItem.sizeBytes,
                        requestedMaxPx = 256
                    )
                )
                .size(256)
                .precision(Precision.INEXACT)
                .allowRgb565(true)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(leadItem.id))
                .diskCacheKey(DriveConstants.stableThumbDiskKey(leadItem.id))
                .crossfade(false)
                .build()
        }
    }

    Box(modifier = modifier.size(72.dp)) {
        if (count > 1) {
            Box(
                modifier = Modifier
                    .align(Alignment.Center)
                    .size(62.dp)
                    .graphicsLayer {
                        rotationZ = -7f
                        translationX = -4f
                        translationY = 4f
                    }
                    .clip(RoundedCornerShape(15.dp))
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                    .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(15.dp))
            )
        }
        Box(
            modifier = Modifier
                .align(Alignment.Center)
                .size(64.dp)
                .shadow(16.dp, RoundedCornerShape(16.dp))
                .clip(RoundedCornerShape(16.dp))
                .background(MaterialTheme.colorScheme.surfaceContainer)
                .border(1.5.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(16.dp))
        ) {
            if (request != null) {
                AsyncImage(
                    model = request,
                    imageLoader = imageLoader,
                    contentDescription = leadItem.name,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize()
                )
            }
        }
        if (count > 1) {
            Surface(
                shape = CircleShape,
                color = MaterialTheme.colorScheme.primary,
                shadowElevation = 4.dp,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .size(24.dp)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        text = if (count > 99) "99+" else count.toString(),
                        fontSize = 10.5.sp,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onPrimary,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

/**
 * Pure-Kotlin navigation & hierarchy math for Lumina's Samsung One UI–style single-level
 * drill-down album sidebar (100% deterministic & JVM unit-testable).
 */
internal object SidebarNavigationMath {
    const val SPRING_LOAD_STEP_UP_KEY = "__sidebar_step_up__"

    data class ResolvedSidebarLevel(
        val pathNodes: List<SidebarAlbumNode>,
        val items: List<SidebarAlbumNode>,
        val parentSelfAlbum: AlbumGridItem.AlbumEntry? = null,
        val parentSelfDirectCount: Int = 0
    ) {
        val parentNode: SidebarAlbumNode? get() = pathNodes.lastOrNull()
        val depth: Int get() = pathNodes.size
    }

    fun totalMediaCountOf(node: SidebarAlbumNode): Int = when (val g = node.gridItem) {
        is AlbumGridItem.CollectionEntry -> g.totalMediaCount
        is AlbumGridItem.AlbumEntry -> g.folder.mediaCount
    }

    fun directMediaCountOf(node: SidebarAlbumNode): Int {
        val entry = node.gridItem as? AlbumGridItem.AlbumEntry ?: return 0
        if (node.children.isEmpty()) return entry.folder.mediaCount.coerceAtLeast(0)
        val childrenTotal = node.children.sumOf { totalMediaCountOf(it) }
        return (entry.folder.mediaCount - childrenTotal).coerceAtLeast(0)
    }

    fun isPureWrapperFolder(node: SidebarAlbumNode): Boolean =
        node.children.size == 1 &&
            node.children[0].children.isNotEmpty() &&
            directMediaCountOf(node) == 0

    fun nodeContainsAlbum(node: SidebarAlbumNode, folderId: String): Boolean {
        if (node.gridItem.itemId == folderId) return true
        return node.children.any { nodeContainsAlbum(it, folderId) }
    }

    /**
     * Returns the exact ordered drill-down path of container IDs from root to the level
     * displaying [activeFolderId]. If [activeFolderId] itself is a mixed Drive folder
     * containing both direct photos and subfolders, includes it so the user sees its
     * direct photos tile alongside its subfolders.
     */
    fun findBrowsePathForAlbum(
        nodes: List<SidebarAlbumNode>,
        activeFolderId: String
    ): List<String> {
        if (activeFolderId.isBlank()) return emptyList()
        val path = ArrayList<String>()

        fun dfs(list: List<SidebarAlbumNode>): Boolean {
            for (node in list) {
                val id = node.gridItem.itemId
                if (id == activeFolderId) {
                    if (node.children.isNotEmpty() && node.gridItem is AlbumGridItem.AlbumEntry) {
                        path.add(id)
                    }
                    return true
                }
                if (node.children.isNotEmpty()) {
                    path.add(id)
                    if (dfs(node.children)) return true
                    path.removeAt(path.lastIndex)
                }
            }
            return false
        }

        return if (dfs(nodes)) path else emptyList()
    }

    fun resolveLevel(
        nodes: List<SidebarAlbumNode>,
        browsePathIds: List<String>,
        activeFolderId: String
    ): ResolvedSidebarLevel {
        val resolvedPath = ArrayList<SidebarAlbumNode>(browsePathIds.size)
        var currentItems = nodes
        for (id in browsePathIds) {
            val match = currentItems.firstOrNull { it.gridItem.itemId == id && it.children.isNotEmpty() }
                ?: break
            resolvedPath.add(match)
            currentItems = match.children
        }
        val parent = resolvedPath.lastOrNull()
        val parentEntry = parent?.gridItem as? AlbumGridItem.AlbumEntry
        val directCount = if (parent != null) directMediaCountOf(parent) else 0
        val showSelfAlbum = parentEntry != null && (directCount > 0 || parentEntry.folder.id == activeFolderId)
        return ResolvedSidebarLevel(
            pathNodes = resolvedPath,
            items = currentItems,
            parentSelfAlbum = if (showSelfAlbum) parentEntry else null,
            parentSelfDirectCount = directCount
        )
    }

    internal fun initialScrollIndexForActiveAlbum(
        levelData: ResolvedSidebarLevel,
        activeFolderId: String
    ): Int {
        val selfOffset = if (levelData.parentSelfAlbum != null) 1 else 0
        val targetIdx = when {
            levelData.parentSelfAlbum?.folder?.id == activeFolderId -> 0
            else -> {
                val childIdx = levelData.items.indexOfFirst {
                    nodeContainsAlbum(it, activeFolderId)
                }
                if (childIdx >= 0) childIdx + selfOffset else -1
            }
        }
        return if (targetIdx > 1) (targetIdx - 1).coerceAtLeast(0) else 0
    }

    /**
     * Drills into [tappedGroupId], cleanly auto-unwrapping pure single-child wrapper chains
     * (e.g. `XT5 -> fotos xt5 -> [Day 1, Day 2]`) so 1 tap lands directly on meaningful folders.
     */
    fun drillIntoPath(
        nodes: List<SidebarAlbumNode>,
        currentPathIds: List<String>,
        tappedGroupId: String
    ): List<String> {
        val currentLevel = resolveLevel(nodes, currentPathIds, activeFolderId = "")
        val directMatch = currentLevel.items.firstOrNull {
            it.gridItem.itemId == tappedGroupId && it.children.isNotEmpty()
        }
        val basePath = if (directMatch != null) {
            currentLevel.pathNodes.map { it.gridItem.itemId } + tappedGroupId
        } else {
            findPathToContainer(nodes, tappedGroupId) ?: return currentPathIds
        }

        val expanded = ArrayList(basePath)
        var tail = resolveLevel(nodes, expanded, activeFolderId = "").parentNode
        var guard = 0
        while (tail != null && isPureWrapperFolder(tail) && guard++ < 16) {
            val onlyChild = tail.children[0]
            expanded.add(onlyChild.gridItem.itemId)
            tail = onlyChild
        }
        return expanded
    }

    /**
     * Steps up one level from [currentPathIds], skipping back over pure single-child wrapper
     * folders that were auto-unwrapped on drill-in so navigation never bounces on a 1-item shell.
     */
    fun stepUpPath(
        nodes: List<SidebarAlbumNode>,
        currentPathIds: List<String>
    ): List<String> {
        if (currentPathIds.isEmpty()) return emptyList()
        val next = ArrayList(currentPathIds)
        var poppedId = next.removeAt(next.lastIndex)
        var guard = 0
        while (next.isNotEmpty() && guard++ < 16) {
            val parent = resolveLevel(nodes, next, activeFolderId = "").parentNode ?: break
            if (isPureWrapperFolder(parent) && parent.children[0].gridItem.itemId == poppedId) {
                poppedId = next.removeAt(next.lastIndex)
            } else {
                break
            }
        }
        return next
    }

    private fun findPathToContainer(
        nodes: List<SidebarAlbumNode>,
        targetId: String
    ): List<String>? {
        val path = ArrayList<String>()
        fun dfs(list: List<SidebarAlbumNode>): Boolean {
            for (node in list) {
                val id = node.gridItem.itemId
                if (node.children.isEmpty()) continue
                path.add(id)
                if (id == targetId) return true
                if (dfs(node.children)) return true
                path.removeAt(path.lastIndex)
            }
            return false
        }
        return if (dfs(nodes)) path else null
    }
}

private val SidebarCoverSlotSize = 68.dp
private val SidebarCoverBaseSize = 62.dp
private val SidebarCoverActiveSize = 58.dp
private val SidebarTabularStyle = TextStyle(fontFeatureSettings = "tnum")

/**
 * Samsung One UI Gallery–faithful left Album & Group Quick-Switch Sidebar Rail:
 *  - Calm unified OLED/surface canvas with a razor-thin vertical edge divider.
 *  - Single-level drill-down navigation for nested folders/groups (ZERO boxes-inside-boxes or
 *    shrinking thumbnails, even 4+ folders deep!) with directional horizontal slide transitions
 *    and a sticky `‹ Parent` back pill at the top.
 *  - Unmistakable, clutter-free active album focus ring (concentric accent ring + breathing gap
 *    around the cover + bold accent label — zero tinted card box or colliding gutter bar).
 *  - Subtle stacked-folder cap on group/subfolder tiles + soft ancestor highlight when browsing
 *    above the active album's level.
 *  - Full live drag-and-drop support with spring-loaded folder drill-in and `‹ Back` step-up.
 */
internal object SidebarStaggerMath {
    const val STEP_MS = 28L
    const val DURATION_MS = 320
    const val HEADER_DURATION_MS = 280
    const val HEADER_SLIDE_Y_DP = -10f
    const val ITEM_SLIDE_Y_DP = -14f
    const val FADE_FRACTION = 0.68f

    fun initialDelayMs(originX: Float): Long =
        (35f + originX.coerceIn(0f, 1f) * 25f).roundToLong()

    fun visibleWaveIndex(
        visibleSlot: Int,
        @Suppress("UNUSED_PARAMETER") estimatedVisibleSlots: Int = 6,
        @Suppress("UNUSED_PARAMETER") originY: Float = 0f
    ): Int = visibleSlot.coerceIn(0, 7)

    fun slideYDp(
        @Suppress("UNUSED_PARAMETER") visibleSlot: Int,
        @Suppress("UNUSED_PARAMETER") estimatedVisibleSlots: Int = 6,
        @Suppress("UNUSED_PARAMETER") originY: Float = 0f,
        maxSlideDp: Float = ITEM_SLIDE_Y_DP.let { kotlin.math.abs(it) }
    ): Float = -maxSlideDp.coerceAtLeast(0f)
}

@Composable
private fun SamsungAlbumSidebarRail(
    nodes: List<SidebarAlbumNode>,
    activeFolderId: String,
    openOrigin: TransformOrigin = TransformOrigin.Center,
    isUnmeteredWifi: Boolean,
    isPhotoDragActive: Boolean,
    hoveredDropFolderId: String?,
    hoveredGroupId: String?,
    externalNavEvent: Pair<Long, String>?,
    onRegisterAlbumDropTarget: (DriveFolder, Rect) -> Unit,
    onClearAlbumDropTarget: (String) -> Unit,
    onRegisterCollapsedGroup: (String, Rect) -> Unit,
    onClearCollapsedGroup: (String) -> Unit,
    onCollapseSidebar: () -> Unit,
    onLongClickAlbum: (DriveFolder) -> Unit,
    onLongClickGroup: (SidebarAlbumNode) -> Unit,
    onSelectAlbum: (folderId: String, folderName: String) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    var browsePathIds by remember {
        mutableStateOf(SidebarNavigationMath.findBrowsePathForAlbum(nodes, activeFolderId))
    }

    // Sync sidebar level automatically when the active album changes (keeps rail steady if
    // already viewing the active album's level so sibling switches never jump!)
    LaunchedEffect(activeFolderId, nodes) {
        val targetPath = SidebarNavigationMath.findBrowsePathForAlbum(nodes, activeFolderId)
        val resolvedCurrent = SidebarNavigationMath.resolveLevel(nodes, browsePathIds, activeFolderId)
        val alreadyShowingActive = resolvedCurrent.parentSelfAlbum?.folder?.id == activeFolderId ||
            resolvedCurrent.items.any { it.gridItem.itemId == activeFolderId && it.children.isEmpty() }
        if (!alreadyShowingActive) {
            browsePathIds = targetPath
        } else {
            // Trim any stale IDs if tree changed underneath while keeping current valid path
            browsePathIds = resolvedCurrent.pathNodes.map { it.gridItem.itemId }
        }
    }

    // Spring-loaded drill-in / step-up while hovering dragged photo(s) over a folder or Back pill
    LaunchedEffect(externalNavEvent) {
        val (_, targetId) = externalNavEvent ?: return@LaunchedEffect
        browsePathIds = if (targetId == SidebarNavigationMath.SPRING_LOAD_STEP_UP_KEY) {
            SidebarNavigationMath.stepUpPath(nodes, browsePathIds)
        } else {
            SidebarNavigationMath.drillIntoPath(nodes, browsePathIds, targetId)
        }
    }

    val resolvedLevel = remember(nodes, browsePathIds, activeFolderId) {
        SidebarNavigationMath.resolveLevel(nodes, browsePathIds, activeFolderId)
    }
    val pathKey = remember(resolvedLevel.pathNodes) {
        resolvedLevel.pathNodes.map { it.gridItem.itemId }
    }
    val initialPathKey = remember { pathKey }
    val sidebarDelayMs = remember(openOrigin) {
        SidebarStaggerMath.initialDelayMs(openOrigin.pivotFractionX)
    }
    val railHeaderStagger = rememberLuminaStaggerState("sidebar_header_$initialPathKey")

    Row(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.surfaceContainerLow.copy(alpha = 0.34f))
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
        ) {
            // Adaptive Samsung-style rail header: clean "Albums" at root, or sticky "‹ Parent" back pill inside groups
            AnimatedContent(
                targetState = resolvedLevel.pathNodes.map { it.gridItem.itemId to it.gridItem.displayName },
                transitionSpec = {
                    val deeper = targetState.size > initialState.size
                    val dir = if (deeper) 1 else -1
                    (fadeIn(tween(180, easing = OneUiMotion.FluidEasing)) +
                        slideInHorizontally(tween(220, easing = OneUiMotion.FluidEasing)) { (it * 0.18f * dir).roundToInt() })
                        .togetherWith(
                            fadeOut(tween(120)) +
                                slideOutHorizontally(tween(180, easing = OneUiMotion.FluidEasing)) { -(it * 0.14f * dir).roundToInt() }
                        )
                },
                label = "sidebarHeaderTransition",
                modifier = Modifier.fillMaxWidth()
            ) { headerChain ->
                if (headerChain.isEmpty()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .luminaStaggeredReveal(
                                key = "sidebar_header_albums",
                                index = SidebarStaggerMath.visibleWaveIndex(visibleSlot = 0),
                                state = railHeaderStagger,
                                initialDelayMs = sidebarDelayMs,
                                stepMs = SidebarStaggerMath.STEP_MS,
                                maxSteps = 7,
                                maxAnimatedIndex = 7,
                                slideY = SidebarStaggerMath.HEADER_SLIDE_Y_DP.dp,
                                startScale = 0.96f,
                                durationMs = SidebarStaggerMath.HEADER_DURATION_MS,
                                easing = OneUiMotion.WaterfallEasing,
                                fadeFraction = SidebarStaggerMath.FADE_FRACTION
                            )
                            .padding(start = 10.dp, end = 6.dp, top = 6.dp, bottom = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Albums",
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            letterSpacing = 0.15.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1
                        )
                        Box(
                            modifier = Modifier
                                .size(24.dp)
                                .clip(CircleShape)
                                .background(MaterialTheme.colorScheme.onSurface.copy(alpha = 0.06f))
                                .oneUiClickable(pressedScale = 0.88f, onClick = onCollapseSidebar),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.ChevronLeft,
                                contentDescription = "Hide album sidebar",
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(15.dp)
                            )
                        }
                    }
                } else {
                    val currentParentTitle = headerChain.last().second
                    val isStepUpDragHovered = isPhotoDragActive &&
                        hoveredGroupId == SidebarNavigationMath.SPRING_LOAD_STEP_UP_KEY

                    DisposableEffect(headerChain) {
                        onDispose {
                            onClearCollapsedGroup(SidebarNavigationMath.SPRING_LOAD_STEP_UP_KEY)
                        }
                    }

                    val nestedHeaderStaggerMod = if (headerChain.map { it.first } == initialPathKey) {
                        Modifier.luminaStaggeredReveal(
                            key = "sidebar_header_nested_${headerChain.last().first}",
                            index = SidebarStaggerMath.visibleWaveIndex(visibleSlot = 0),
                            state = railHeaderStagger,
                            initialDelayMs = sidebarDelayMs,
                            stepMs = SidebarStaggerMath.STEP_MS,
                            maxSteps = 7,
                            maxAnimatedIndex = 7,
                            slideY = SidebarStaggerMath.HEADER_SLIDE_Y_DP.dp,
                            startScale = 0.96f,
                            durationMs = SidebarStaggerMath.HEADER_DURATION_MS,
                            easing = OneUiMotion.WaterfallEasing,
                            fadeFraction = SidebarStaggerMath.FADE_FRACTION
                        )
                    } else {
                        Modifier
                    }

                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .then(nestedHeaderStaggerMod)
                            .padding(start = 6.dp, end = 6.dp, top = 4.dp, bottom = 6.dp),
                        verticalArrangement = Arrangement.spacedBy(5.dp)
                    ) {
                        // When stepping up still lands inside another parent folder, offer a 1-tap "All" root shortcut
                        val stepUpTarget = remember(nodes, headerChain) {
                            SidebarNavigationMath.stepUpPath(nodes, headerChain.map { it.first })
                        }
                        if (stepUpTarget.isNotEmpty()) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 2.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "All",
                                    fontSize = 10.5.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = MaterialTheme.colorScheme.primary,
                                    maxLines = 1,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(8.dp))
                                        .oneUiClickable(pressedScale = 0.92f) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            browsePathIds = emptyList()
                                        }
                                        .padding(horizontal = 5.dp, vertical = 2.dp)
                                )
                                Box(
                                    modifier = Modifier
                                        .size(21.dp)
                                        .clip(CircleShape)
                                        .background(MaterialTheme.colorScheme.onSurface.copy(alpha = 0.06f))
                                        .oneUiClickable(pressedScale = 0.88f, onClick = onCollapseSidebar),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.ChevronLeft,
                                        contentDescription = "Hide album sidebar",
                                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                        modifier = Modifier.size(14.dp)
                                    )
                                }
                            }
                        }

                        // Sticky Samsung-style `‹ Parent` back pill (also spring-loaded step-up target on photo drag)
                        val backBg by animateColorAsState(
                            targetValue = if (isStepUpDragHovered) {
                                MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.82f)
                            } else {
                                MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.78f)
                            },
                            label = "sidebarBackPillBg"
                        )
                        val backBorder by animateColorAsState(
                            targetValue = if (isStepUpDragHovered) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.36f)
                            },
                            label = "sidebarBackPillBorder"
                        )
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .onGloballyPositioned { coords ->
                                    if (isPhotoDragActive) {
                                        onRegisterCollapsedGroup(
                                            SidebarNavigationMath.SPRING_LOAD_STEP_UP_KEY,
                                            coords.boundsInRoot()
                                        )
                                    }
                                }
                                .clip(RoundedCornerShape(13.dp))
                                .background(backBg)
                                .border(
                                    width = if (isStepUpDragHovered) 1.5.dp else 0.6.dp,
                                    color = backBorder,
                                    shape = RoundedCornerShape(13.dp)
                                )
                                .oneUiClickable(pressedScale = 0.94f) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    browsePathIds = SidebarNavigationMath.stepUpPath(nodes, browsePathIds)
                                }
                                .padding(start = 4.dp, end = 7.dp, top = 7.dp, bottom = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(2.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.ChevronLeft,
                                contentDescription = "Back to parent folder",
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(16.dp)
                            )
                            Text(
                                text = currentParentTitle,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
            }

            // Subtle hairline separating sticky header from scrolling album level
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 10.dp)
                    .height(0.5.dp)
                    .background(MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.24f))
            )

            // Single-level album rail with smooth directional horizontal slide between nested folders
            AnimatedContent(
                targetState = pathKey,
                transitionSpec = {
                    val deeper = targetState.size > initialState.size
                    val dir = if (deeper) 1 else -1
                    (slideInHorizontally(tween(240, easing = OneUiMotion.FluidEasing)) { (it * 0.28f * dir).roundToInt() } +
                        fadeIn(tween(190, easing = OneUiMotion.FluidEasing)))
                        .togetherWith(
                            slideOutHorizontally(tween(200, easing = OneUiMotion.FluidEasing)) { -(it * 0.20f * dir).roundToInt() } +
                                fadeOut(tween(130))
                        )
                },
                label = "sidebarLevelTransition",
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            ) { animatedPath ->
                val levelData = remember(nodes, animatedPath, activeFolderId) {
                    SidebarNavigationMath.resolveLevel(nodes, animatedPath, activeFolderId)
                }
                val initialScrollIdx = remember(animatedPath) {
                    SidebarNavigationMath.initialScrollIndexForActiveAlbum(levelData, activeFolderId)
                }
                val scrollAnchorIdx = remember(animatedPath, levelData.items.size) {
                    SidebarNavigationMath.initialScrollIndexForActiveAlbum(levelData, activeFolderId)
                }
                val levelListState = rememberLazyListState(initialFirstVisibleItemIndex = initialScrollIdx)
                val levelStagger = rememberLuminaStaggerState(animatedPath, windowMs = 520L)
                val staggerInitialDelayMs = if (animatedPath == initialPathKey) sidebarDelayMs else 0L
                var hasSettledInitialScroll by remember(animatedPath) { mutableStateOf(false) }
                var lastSyncedActiveId by remember(animatedPath) { mutableStateOf(activeFolderId) }

                // Position silently on initial open so the rail NEVER visibly scrolls when a folder opens;
                // animate smoothly only when the user actively switches albums inside the open folder.
                LaunchedEffect(activeFolderId, animatedPath, levelData.items.size) {
                    val scrollTarget = SidebarNavigationMath.initialScrollIndexForActiveAlbum(levelData, activeFolderId)
                    if (!hasSettledInitialScroll) {
                        if (scrollTarget > 0) {
                            levelListState.scrollToItem(scrollTarget)
                        }
                        hasSettledInitialScroll = true
                        lastSyncedActiveId = activeFolderId
                    } else if (activeFolderId != lastSyncedActiveId) {
                        lastSyncedActiveId = activeFolderId
                        val selfOffset = if (levelData.parentSelfAlbum != null) 1 else 0
                        val targetIdx = when {
                            levelData.parentSelfAlbum?.folder?.id == activeFolderId -> 0
                            else -> {
                                val childIdx = levelData.items.indexOfFirst {
                                    SidebarNavigationMath.nodeContainsAlbum(it, activeFolderId)
                                }
                                if (childIdx >= 0) childIdx + selfOffset else -1
                            }
                        }
                        if (targetIdx >= 0) {
                            val visible = levelListState.layoutInfo.visibleItemsInfo.map { it.index }
                            if (targetIdx !in visible) {
                                levelListState.animateScrollToItem((targetIdx - 1).coerceAtLeast(0))
                            }
                        }
                    }
                }

                LazyColumn(
                    state = levelListState,
                    contentPadding = PaddingValues(start = 6.dp, end = 6.dp, top = 8.dp, bottom = 28.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier.fillMaxSize()
                ) {
                    // Mixed Drive parent folder with direct photos: cleanly shown as first selectable album
                    val selfOffset = if (levelData.parentSelfAlbum != null) 1 else 0
                    levelData.parentSelfAlbum?.let { selfEntry ->
                        item(key = "self_${selfEntry.folder.id}") {
                            SidebarAlbumTile(
                                folder = selfEntry.folder,
                                displayCount = levelData.parentSelfDirectCount.takeIf { it > 0 }
                                    ?: selfEntry.folder.mediaCount,
                                isActive = selfEntry.folder.id == activeFolderId,
                                isUnmeteredWifi = isUnmeteredWifi,
                                isPhotoDragActive = isPhotoDragActive,
                                isDropHovered = isPhotoDragActive &&
                                    selfEntry.folder.isLocal &&
                                    !selfEntry.folder.isLocked &&
                                    selfEntry.folder.id != activeFolderId &&
                                    hoveredDropFolderId == selfEntry.folder.id,
                                onRegisterAlbumDropTarget = onRegisterAlbumDropTarget,
                                onClearAlbumDropTarget = onClearAlbumDropTarget,
                                onClick = { onSelectAlbum(selfEntry.folder.id, selfEntry.folder.name) },
                                onLongClick = if (isPhotoDragActive) null else {
                                    {
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        onLongClickAlbum(selfEntry.folder)
                                    }
                                },
                                modifier = Modifier.luminaStaggeredReveal(
                                    key = "self_${selfEntry.folder.id}",
                                    index = SidebarStaggerMath.visibleWaveIndex(
                                        visibleSlot = (0 - scrollAnchorIdx).coerceAtLeast(0) + 1
                                    ),
                                    state = levelStagger,
                                    initialDelayMs = staggerInitialDelayMs,
                                    stepMs = SidebarStaggerMath.STEP_MS,
                                    maxSteps = 7,
                                    maxAnimatedIndex = 10,
                                    slideY = SidebarStaggerMath.slideYDp(
                                        visibleSlot = (0 - scrollAnchorIdx).coerceAtLeast(0)
                                    ).dp,
                                    startScale = 0.95f,
                                    durationMs = SidebarStaggerMath.DURATION_MS,
                                    easing = OneUiMotion.WaterfallEasing,
                                    fadeFraction = SidebarStaggerMath.FADE_FRACTION
                                )
                            )
                        }
                    }

                    itemsIndexed(
                        items = levelData.items,
                        key = { _, it -> it.gridItem.itemId }
                    ) { idx, node ->
                        val visibleSlot = (idx + selfOffset - scrollAnchorIdx).coerceAtLeast(0)
                        val staggerMod = Modifier.luminaStaggeredReveal(
                            key = node.gridItem.itemId,
                            index = SidebarStaggerMath.visibleWaveIndex(
                                visibleSlot = visibleSlot + 1
                            ),
                            state = levelStagger,
                            initialDelayMs = staggerInitialDelayMs,
                            stepMs = SidebarStaggerMath.STEP_MS,
                            maxSteps = 7,
                            maxAnimatedIndex = 10,
                            slideY = SidebarStaggerMath.slideYDp(
                                visibleSlot = visibleSlot
                            ).dp,
                            startScale = 0.95f,
                            durationMs = SidebarStaggerMath.DURATION_MS,
                            easing = OneUiMotion.WaterfallEasing,
                            fadeFraction = SidebarStaggerMath.FADE_FRACTION
                        )
                        if (node.children.isEmpty()) {
                            val entry = node.gridItem as? AlbumGridItem.AlbumEntry ?: return@itemsIndexed
                            val isActive = entry.folder.id == activeFolderId
                            val isDropEligible = isPhotoDragActive &&
                                entry.folder.isLocal &&
                                !entry.folder.isLocked &&
                                !isActive
                            SidebarAlbumTile(
                                folder = entry.folder,
                                displayCount = entry.folder.mediaCount,
                                isActive = isActive,
                                isUnmeteredWifi = isUnmeteredWifi,
                                isPhotoDragActive = isPhotoDragActive,
                                isDropHovered = isDropEligible && hoveredDropFolderId == entry.folder.id,
                                onRegisterAlbumDropTarget = onRegisterAlbumDropTarget,
                                onClearAlbumDropTarget = onClearAlbumDropTarget,
                                onClick = { onSelectAlbum(entry.folder.id, entry.folder.name) },
                                onLongClick = if (isPhotoDragActive) null else {
                                    {
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        onLongClickAlbum(entry.folder)
                                    }
                                },
                                modifier = staggerMod
                            )
                        } else {
                            val nodeId = node.gridItem.itemId
                            val containsActive = remember(node, activeFolderId) {
                                SidebarNavigationMath.nodeContainsAlbum(node, activeFolderId)
                            }
                            SidebarGroupTile(
                                node = node,
                                containsActive = containsActive,
                                isUnmeteredWifi = isUnmeteredWifi,
                                isDragHovered = isPhotoDragActive && hoveredGroupId == nodeId,
                                onRegisterGroupRect = { rect -> onRegisterCollapsedGroup(nodeId, rect) },
                                onClearGroupRect = { onClearCollapsedGroup(nodeId) },
                                onClick = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    browsePathIds = SidebarNavigationMath.drillIntoPath(
                                        nodes = nodes,
                                        currentPathIds = browsePathIds,
                                        tappedGroupId = nodeId
                                    )
                                },
                                onLongClick = if (isPhotoDragActive) null else {
                                    {
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        onLongClickGroup(node)
                                    }
                                },
                                modifier = staggerMod
                            )
                        }
                    }
                }
            }
        }

        // Crisp hairline divider cleanly separating the album rail from the photo grid
        Box(
            modifier = Modifier
                .width(0.5.dp)
                .fillMaxHeight()
                .background(MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.30f))
        )
    }
}

/**
 * Clean Samsung One UI single-album tile in the sidebar rail:
 *  - Fixed symmetrical `68.dp` cover frame so active/inactive switches never jitter neighbors.
 *  - Active album gets a crisp concentric `2.25.dp` accent ring with a breathing gap around the
 *    thumbnail + bold accent label (zero muddy box background, zero colliding side pill).
 */
@Composable
private fun SidebarAlbumTile(
    folder: DriveFolder,
    displayCount: Int,
    isActive: Boolean,
    isUnmeteredWifi: Boolean,
    isPhotoDragActive: Boolean,
    isDropHovered: Boolean,
    onRegisterAlbumDropTarget: (DriveFolder, Rect) -> Unit,
    onClearAlbumDropTarget: (String) -> Unit,
    onClick: () -> Unit,
    onLongClick: (() -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    val isDropEligible = isPhotoDragActive && folder.isLocal && !folder.isLocked && !isActive

    DisposableEffect(folder.id) {
        onDispose { onClearAlbumDropTarget(folder.id) }
    }

    val tileScale by animateFloatAsState(
        targetValue = if (isDropHovered) 1.07f else 1.0f,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "sidebarAlbumScale"
    )
    val coverSize by animateDpAsState(
        targetValue = if (isActive || isDropHovered) SidebarCoverActiveSize else SidebarCoverBaseSize,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "sidebarAlbumCoverSize"
    )
    val coverCorner by animateDpAsState(
        targetValue = if (isActive || isDropHovered) 14.dp else 16.dp,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "sidebarAlbumCoverCorner"
    )
    val ringColor by animateColorAsState(
        targetValue = when {
            isDropHovered -> MaterialTheme.colorScheme.primary
            isActive -> MaterialTheme.colorScheme.primary
            isDropEligible -> MaterialTheme.colorScheme.primary.copy(alpha = 0.34f)
            else -> Color.Transparent
        },
        label = "sidebarAlbumRingColor"
    )
    val labelColor by animateColorAsState(
        targetValue = when {
            isActive || isDropHovered -> MaterialTheme.colorScheme.primary
            else -> MaterialTheme.colorScheme.onSurface.copy(alpha = 0.88f)
        },
        label = "sidebarAlbumLabelColor"
    )

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = modifier
            .fillMaxWidth()
            .onGloballyPositioned { coords ->
                onRegisterAlbumDropTarget(folder, coords.boundsInRoot())
            }
            .graphicsLayer {
                scaleX = tileScale
                scaleY = tileScale
            }
            .clip(RoundedCornerShape(16.dp))
            .oneUiClickable(
                pressedScale = 0.93f,
                hoveredScale = 1.02f,
                onLongClick = onLongClick,
                onClick = onClick
            )
            .padding(vertical = 2.dp, horizontal = 2.dp)
    ) {
        // Fixed 68.dp symmetrical frame: active ring sits cleanly outside with a breathing gap
        Box(
            modifier = Modifier
                .size(SidebarCoverSlotSize)
                .then(
                    if (ringColor.alpha > 0.01f) {
                        Modifier.border(
                            width = if (isActive || isDropHovered) 2.25.dp else 1.dp,
                            color = ringColor,
                            shape = RoundedCornerShape(19.dp)
                        )
                    } else {
                        Modifier
                    }
                ),
            contentAlignment = Alignment.Center
        ) {
            val safeCoverSize = coverSize.coerceAtLeast(48.dp)
            val safeCorner = coverCorner.coerceAtLeast(8.dp)
            Box(
                modifier = Modifier
                    .size(safeCoverSize)
                    .clip(RoundedCornerShape(safeCorner))
                    .border(
                        width = 0.5.dp,
                        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.28f),
                        shape = RoundedCornerShape(safeCorner)
                    )
            ) {
                FolderCoverArtwork(
                    folder = folder,
                    isUnmeteredWifi = isUnmeteredWifi,
                    showDriveBadge = !folder.isLocal,
                    modifier = Modifier.fillMaxSize()
                )
                if (isDropHovered) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.22f))
                    )
                }
            }
        }

        Spacer(Modifier.height(4.dp))

        Text(
            text = folder.name,
            fontSize = 11.sp,
            lineHeight = 13.sp,
            fontWeight = if (isActive || isDropHovered) FontWeight.Bold else FontWeight.Medium,
            color = labelColor,
            textAlign = TextAlign.Center,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 2.dp)
        )
        Text(
            text = displayCount.toString(),
            style = SidebarTabularStyle,
            fontSize = 10.sp,
            lineHeight = 12.sp,
            color = if (isActive) {
                MaterialTheme.colorScheme.onSurface.copy(alpha = 0.78f)
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.78f)
            },
            textAlign = TextAlign.Center,
            maxLines = 1,
            modifier = Modifier.padding(top = 1.dp)
        )
    }
}

/**
 * Clean Samsung One UI folder-of-folders tile (Album Group / nested Google Drive folder):
 *  - Identical `62.dp` cover geometry to single albums — never draws cramped nested boxes!
 *  - Subtle stacked-folder cap behind the top edge + crisp inline subfolder count & chevron below.
 *  - Shows a soft concentric ancestor ring + indicator dot whenever the currently open album
 *    lives inside this group while browsing a parent level.
 */
@Composable
private fun SidebarGroupTile(
    node: SidebarAlbumNode,
    containsActive: Boolean,
    isUnmeteredWifi: Boolean,
    isDragHovered: Boolean,
    onRegisterGroupRect: (Rect) -> Unit,
    onClearGroupRect: () -> Unit,
    onClick: () -> Unit,
    onLongClick: (() -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    val nodeId = node.gridItem.itemId
    val groupTitle = node.gridItem.displayName

    DisposableEffect(nodeId) {
        onDispose { onClearGroupRect() }
    }

    val tileScale by animateFloatAsState(
        targetValue = if (isDragHovered) 1.06f else 1.0f,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "sidebarGroupScale"
    )
    val coverSize by animateDpAsState(
        targetValue = if (containsActive || isDragHovered) SidebarCoverActiveSize else SidebarCoverBaseSize,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "sidebarGroupCoverSize"
    )
    val coverCorner by animateDpAsState(
        targetValue = if (containsActive || isDragHovered) 14.dp else 16.dp,
        animationSpec = OneUiMotion.fluidSpring(),
        label = "sidebarGroupCoverCorner"
    )
    val ringColor by animateColorAsState(
        targetValue = when {
            isDragHovered -> MaterialTheme.colorScheme.primary
            containsActive -> MaterialTheme.colorScheme.primary.copy(alpha = 0.56f)
            else -> Color.Transparent
        },
        label = "sidebarGroupRingColor"
    )
    val tabColor by animateColorAsState(
        targetValue = when {
            isDragHovered -> MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)
            containsActive -> MaterialTheme.colorScheme.primary.copy(alpha = 0.34f)
            else -> MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.85f)
        },
        label = "sidebarGroupTabColor"
    )

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = modifier
            .fillMaxWidth()
            .onGloballyPositioned { coords ->
                onRegisterGroupRect(coords.boundsInRoot())
            }
            .graphicsLayer {
                scaleX = tileScale
                scaleY = tileScale
            }
            .clip(RoundedCornerShape(16.dp))
            .oneUiClickable(
                pressedScale = 0.93f,
                hoveredScale = 1.02f,
                onLongClick = onLongClick,
                onClick = onClick
            )
            .padding(vertical = 2.dp, horizontal = 2.dp)
    ) {
        // Subtle Samsung stacked-folder cap sitting snugly above the cover edge (or outer ancestor ring)
        val tabDropOffset by animateDpAsState(
            targetValue = if (containsActive || isDragHovered) 0.dp else 2.5.dp,
            animationSpec = OneUiMotion.fluidSpring(),
            label = "sidebarGroupTabOffset"
        )
        Box(
            modifier = Modifier
                .offset(y = tabDropOffset)
                .width(42.dp)
                .height(3.5.dp)
                .clip(RoundedCornerShape(topStart = 7.dp, topEnd = 7.dp))
                .background(tabColor)
        )
        Spacer(Modifier.height(1.dp))

        Box(
            modifier = Modifier
                .size(SidebarCoverSlotSize)
                .then(
                    if (ringColor.alpha > 0.01f) {
                        Modifier.border(
                            width = if (isDragHovered) 2.25.dp else 1.5.dp,
                            color = ringColor,
                            shape = RoundedCornerShape(19.dp)
                        )
                    } else {
                        Modifier
                    }
                ),
            contentAlignment = Alignment.Center
        ) {
            val safeCoverSize = coverSize.coerceAtLeast(48.dp)
            val safeCorner = coverCorner.coerceAtLeast(8.dp)
            Box(
                modifier = Modifier
                    .size(safeCoverSize)
                    .clip(RoundedCornerShape(safeCorner))
                    .border(
                        width = 0.5.dp,
                        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.32f),
                        shape = RoundedCornerShape(safeCorner)
                    )
            ) {
                when (val g = node.gridItem) {
                    is AlbumGridItem.CollectionEntry -> {
                        CollectionCoverArtwork(
                            previewCovers = g.previewCovers,
                            hasDriveChild = g.hasDriveChild,
                            isUnmeteredWifi = isUnmeteredWifi,
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                    is AlbumGridItem.AlbumEntry -> {
                        FolderCoverArtwork(
                            folder = g.folder,
                            isUnmeteredWifi = isUnmeteredWifi,
                            showDriveBadge = !g.folder.isLocal,
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                }
                if (isDragHovered) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.22f))
                    )
                }
            }
        }

        Spacer(Modifier.height(4.dp))

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 2.dp)
        ) {
            if (containsActive) {
                Box(
                    modifier = Modifier
                        .padding(end = 3.dp)
                        .size(4.5.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary)
                )
            }
            Text(
                text = groupTitle,
                fontSize = 11.sp,
                lineHeight = 13.sp,
                fontWeight = if (containsActive || isDragHovered) FontWeight.SemiBold else FontWeight.Medium,
                color = if (containsActive || isDragHovered) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.onSurface.copy(alpha = 0.88f)
                },
                textAlign = TextAlign.Center,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center,
            modifier = Modifier.padding(top = 1.dp)
        ) {
            val metaTint = if (containsActive || isDragHovered) {
                MaterialTheme.colorScheme.primary.copy(alpha = 0.82f)
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.78f)
            }
            Icon(
                imageVector = Icons.Rounded.Folder,
                contentDescription = null,
                tint = metaTint,
                modifier = Modifier.size(10.dp)
            )
            Spacer(Modifier.width(2.5.dp))
            Text(
                text = node.children.size.toString(),
                style = SidebarTabularStyle,
                fontSize = 10.sp,
                lineHeight = 12.sp,
                color = metaTint,
                maxLines = 1
            )
            Icon(
                imageVector = Icons.Rounded.ChevronRight,
                contentDescription = null,
                tint = metaTint,
                modifier = Modifier.size(11.dp)
            )
        }
    }
}

private fun flattenSidebarAlbumOrder(nodes: List<SidebarAlbumNode>): List<String> {
    val result = ArrayList<String>(nodes.size * 2)
    fun visit(list: List<SidebarAlbumNode>) {
        for (node in list) {
            if (node.children.isEmpty()) {
                result.add(node.gridItem.itemId)
            } else {
                if (node.gridItem is AlbumGridItem.AlbumEntry && SidebarNavigationMath.directMediaCountOf(node) > 0) {
                    result.add(node.gridItem.itemId)
                }
                visit(node.children)
            }
        }
    }
    visit(nodes)
    return result
}

@Composable
private fun ActiveOptionChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    onClick: () -> Unit,
    onClear: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(50),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .border(
                width = 0.8.dp,
                color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f),
                shape = RoundedCornerShape(50)
            )
            .clip(RoundedCornerShape(50))
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(start = 10.dp, end = 6.dp, top = 5.dp, bottom = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.86f),
                modifier = Modifier.size(14.dp)
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1
            )
            Box(
                modifier = Modifier
                    .size(17.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.onSurface.copy(alpha = 0.12f))
                    .clickable(onClick = onClear),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Reset",
                    tint = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.size(11.dp)
                )
            }
        }
    }
}

@Composable
private fun <T> SamsungRadioChoiceDialog(
    title: String,
    options: List<T>,
    selected: T,
    labelOf: (T) -> String,
    onSelect: (T) -> Unit,
    onDismiss: () -> Unit
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
        shape = RoundedCornerShape(26.dp),
        title = { Text(title) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                options.forEach { option ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .clickable { onSelect(option) }
                            .padding(vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(
                            selected = option == selected,
                            onClick = { onSelect(option) }
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = labelOf(option),
                            style = MaterialTheme.typography.bodyLarge
                        )
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("Done") }
        }
    )
}

@Composable
private fun BreadcrumbBar(
    breadcrumbs: List<BreadcrumbItem>,
    onHomeClick: () -> Unit,
    onBreadcrumbClick: (BreadcrumbItem) -> Unit
) {
    val rowState = rememberLazyListState(initialFirstVisibleItemIndex = breadcrumbs.size.coerceAtLeast(0))
    var hasSnappedInitial by remember { mutableStateOf(false) }
    LaunchedEffect(breadcrumbs.size) {
        if (breadcrumbs.isNotEmpty()) {
            if (!hasSnappedInitial) {
                rowState.scrollToItem(breadcrumbs.size)
                hasSnappedInitial = true
            } else {
                rowState.animateScrollToItem(breadcrumbs.size)
            }
        }
    }

    LazyRow(
        state = rowState,
        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier.fillMaxWidth()
    ) {
        item(key = "crumb_home") {
            Text(
                text = "Drive",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .clickable(onClick = onHomeClick)
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            )
        }

        itemsIndexed(
            items = breadcrumbs,
            key = { _, item -> "crumb_${item.id}" }
        ) { index, crumb ->
            val isLast = index == breadcrumbs.lastIndex
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Rounded.ChevronRight,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.6f),
                    modifier = Modifier.size(16.dp)
                )
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = if (isLast) {
                        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
                    } else {
                        MaterialTheme.colorScheme.surface
                    },
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(enabled = !isLast) { onBreadcrumbClick(crumb) }
                ) {
                    Text(
                        text = crumb.name,
                        style = MaterialTheme.typography.labelMedium,
                        color = if (isLast) {
                            MaterialTheme.colorScheme.primary
                        } else {
                            MaterialTheme.colorScheme.onSurfaceVariant
                        },
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun EmptyFolderState(
    isLocal: Boolean,
    isFlattened: Boolean,
    activeFilter: AlbumMediaFilter,
    onClearFilter: () -> Unit
) {
    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.padding(32.dp)
        ) {
            Icon(
                imageVector = Icons.Rounded.FolderOpen,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                modifier = Modifier.size(48.dp)
            )
            Text(
                text = when {
                    activeFilter != AlbumMediaFilter.ALL -> "No ${activeFilter.label.lowercase()} in this album"
                    isLocal -> "No media in this album"
                    isFlattened -> "No media in this folder tree"
                    else -> "This folder is empty"
                },
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            if (activeFilter != AlbumMediaFilter.ALL) {
                TextButton(onClick = onClearFilter) {
                    Text("Show all media")
                }
            }
        }
    }
}
